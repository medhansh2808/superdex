"""Whole collections per task. First reference block stays resident."""

import torch
from tensordict import TensorDict


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.blocks = []
        self.cursor = 1
        self.weights = []

    def add(self, ep):
        if not ep["valid"].any():
            raise RuntimeError(
                "All resets invalid, refusing to fit an empty collection"
            )
        edge = (ep["c"][:, 1:] != ep["c"][:, :-1]).any(-1)
        weight = ep["valid"].float() * (
            1
            + 3 * edge.float()
            + 6 * ep["done"].float()
            + 2 * ep["success"][:, None].float()
        )
        cdf = weight.flatten().cumsum(0)
        if len(self.blocks) < self.capacity:
            self.blocks.append(ep)
            self.weights.append(cdf)
        else:
            self.blocks[self.cursor] = ep
            self.weights[self.cursor] = cdf
            self.cursor = 1 + self.cursor % (self.capacity - 1)

    def draw(self, index, b, h, actor=False):
        ep, cdf = self.blocks[index], self.weights[index]
        T = ep["a"].shape[1]
        k = torch.searchsorted(
            cdf, torch.rand(b, device=cdf.device) * cdf[-1], right=True
        ).clamp_max(len(cdf) - 1)
        i, j = k // T, k % T
        # Keep short episodes. Model losses mask padding beyond the first terminal.
        t = (j - torch.randint(h, (b,), device=i.device)).clamp(0, T - h)
        if actor:
            t = j.clamp_max(T - h)
        a = ep["a"]

        def prev(n):
            return torch.where(
                (t >= n)[:, None], a[i, (t - n).clamp_min(0)], ep["base"][i]
            )

        start = TensorDict(
            dict(
                s=ep["s"][i, t],
                c=ep["c"][i, t],
                x=ep["s"][i, 0],
                prev=prev(1),
                older=prev(2),
                base=ep["base"][i],
                t=t,
                total=ep["progress_start"][i, t],
            ),
            batch_size=[b],
            device=i.device,
        )
        if actor:
            return start
        seq = t[:, None] + torch.arange(h, device=i.device)
        for key, offset in [("a", 0), ("s", 1), ("c", 1), ("valid", 0)]:
            start["target_" + key] = ep[key][i[:, None], seq + offset]
        return start
