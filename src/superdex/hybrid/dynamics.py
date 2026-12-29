"""Object-conditioned shared servo and rigid-body residuals. No skill or phase input."""

import torch
from supermimic.utils.helpers import quat_integrate
from torch import nn
from torch.nn import functional as F

from superdex.tasks import rotation_6d

from .skills import increment


def features(env, s, c):
    return torch.cat(
        [
            s[:, :3] * 5,
            rotation_6d(s[:, 3:7]),
            s[:, 7:23],
            s[:, 23:26] * 2,
            s[:, 26:29] / 10,
            s[:, 29:45] / 8,
            s[:, 45:48] * 8,
            s[:, 48:49],
            s[:, 49:52],
            s[:, 52:] / 10,
            env.relative(s).flatten(1) * 10,
            c,
            env.context.expand(len(s), -1),
        ],
        -1,
    )


class Dynamics(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(110, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 57),
        )
        nn.init.normal_(self.net[-1].weight, std=0.001)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("gravity", torch.tensor([0.0, 0.0, -9.81]))
        self.register_buffer(
            "scale",
            torch.tensor([0.25] * 3 + [5.0] * 3 + [4.0] * 16 + [1.0] * 3 + [10.0]),
        )
        self.register_buffer(
            "command_scale", torch.tensor([10.0] * 16 + [30.0] * 3 + [4.0])
        )

    def forward(self, env, s, c, a):
        q = torch.cat([s[:, 7:23], s[:, 45:49]], -1)
        error = a - q
        out = self.net(torch.cat([features(env, s, c), error * self.command_scale], -1))
        end, mean, logits = out.split([26, 26, 5], -1)
        free = (1 - c).prod(-1, keepdim=True)

        def velocity(raw, endpoint):
            v = s[:, 23:26] * (0.5 + 0.5 * free) + free * self.gravity * (
                0.02 if endpoint else 0.011
            )
            w = s[:, 26:29] * (0.8 + 0.2 * free)
            finger = error[:, :16] * (23 if endpoint else 34) + s[:, 29:45] * (
                0.04 if endpoint else 0.24
            )
            wrist = error[:, 16:] * 35 + s[:, 49:] * 0.15
            result = torch.cat([v, w, finger, wrist], -1) + raw * self.scale
            return result[:, :22], result[:, 22:] * float(env.mobile)

        vel, wr = velocity(end, True)
        avg, wr_avg = velocity(mean, False)
        new = torch.cat(
            [
                s[:, :3] + avg[:, :3] * 0.02,
                quat_integrate(s[:, 3:7], avg[:, 3:6], 0.02),
                s[:, 7:23] + avg[:, 6:] * 0.02,
                vel,
                s[:, 45:49] + wr_avg * 0.02,
                wr,
            ],
            -1,
        )
        return new, logits


def fit(model, optimizer, env, batch):
    model.requires_grad_(True).train()
    s, c = batch["s"], batch["c"]
    losses = []
    for a, y, label in zip(
        *(batch[k].unbind(1) for k in ("target_a", "target_s", "target_c")), strict=True
    ):
        s, logits = model(env, s, c, a)
        c = logits.sigmoid()
        d = s - y
        terms = [
            d[:, :3] / 0.005,
            increment(s, y) / 0.1,
            d[:, 7:23] / 0.06,
            d[:, 23:26] / 0.3,
            d[:, 26:29] / 5,
            d[:, 29:45] / 4,
            d[:, 45:48] / 0.01,
            d[:, 48:49] / 0.1,
            d[:, 49:52],
            d[:, 52:] / 10,
        ]
        loss = torch.stack(
            [
                F.smooth_l1_loss(t, torch.zeros_like(t), reduction="none").mean(-1)
                for t in terms
            ],
            -1,
        )
        bce = F.binary_cross_entropy_with_logits(logits, label, reduction="none").mean(
            -1
        )
        losses.append(torch.cat([loss, bce[:, None]], -1))
    mask = batch["target_valid"].float()
    parts = (torch.stack(losses, 1) * mask[..., None]).sum(
        (0, 1)
    ) / mask.sum().clamp_min(1.0)
    optimizer.zero_grad(set_to_none=True)
    parts.sum().backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(
        wm_loss=parts.sum().detach(),
        wm_grad=norm,
        contact_loss=parts[-1].detach(),
        angular_loss=parts[4].detach(),
    )
