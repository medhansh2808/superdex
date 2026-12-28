"""Reference-relative control. Model inputs are always the *executed* commands."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from superdex.learn import (
    ActorCriticPolicyLearnerCfg,
    Config,
    InstrumentedLearner,
    MultiEncoderAE,
    TaskSpec,
    WorldModelLearner,
    build_actor_obs_td,
    build_mlp,
    make_dynamics,
    make_representation,
    world_learner_cfg,
)
from superdex.manipulation import ACTION_SCALE, heading_step, orientation_error
from superdex.tasks import quat_conj, quat_mul, rotation_6d

from .scene import STEPS, Tips, target


@dataclass
class Settings:
    device: str = "cpu"
    seed: int = 42
    task: str = "plus30"
    direction: int = 1
    source: str | None = None
    variant: str = "E"
    num_envs: int = 8
    eval_envs: int = 32
    model_batch: int = 256
    actor_batch: int = 256
    width: int = 512
    replay_rounds: int = 4
    horizon: int = 4
    model_horizon: int = 8
    pretrain: int = 500
    critic_warmup: int = 0
    wm_updates: int = 80
    actor_updates: int = 8
    epochs: int = 100
    eval_every: int = 5
    residual_scale: float = 0.08
    smoothness: float = 0.2
    learning_rate: float = 0.0002
    smoke: bool = False
    eager: bool = False
    world_init: str | None = None
    freeze_world: bool = False
    video: bool = True


class Control:
    max_step_reward = 0.24

    def __init__(self, env, cfg, ref):
        self.cfg, self.env = cfg, env
        env.default_pose = env.action_offset.cpu().numpy()
        env.cfg = SimpleNamespace(decimation=10, action_scale=ACTION_SCALE)
        base = Config(device=cfg.device)
        base.world.hidden = (cfg.width,) * 3
        base.world.batch, base.world.horizon = cfg.model_batch, cfg.model_horizon
        self.representation = rep = make_representation(env, base).to(cfg.device)
        self.dynamics = make_dynamics(base, env, rep)
        self.tips = Tips(env.model, cfg.device, fast=cfg.variant != "D")
        self.commands = ref["direct" if cfg.variant == "B" else "action"].to(cfg.device)
        self.desired = ref["q"].to(cfg.device)
        self.residual = cfg.variant in ("D", "E")
        self.actor = MultiEncoderAE(
            obs_dim=rep.rep_state_dim + 16 + 12,
            action_dim=16,
            task_specs=[TaskSpec("turn", 9 + (48 if self.residual else 0), self.goal)],
            slot_mix={"turn": 1.0},
            latent_dim=32,
            hidden_dims=(cfg.width, 256, 128),
            latent_bc_weight=0.0,
            history_length=1,
        ).to(cfg.device)
        with torch.no_grad():
            self.actor.decoder[-1].weight.zero_()
            self.actor.decoder[-1].bias.zero_()
        self.critic = build_mlp(
            rep.rep_state_dim + 28 + 9 + (48 if self.residual else 0), (256, 128), 1
        ).to(cfg.device)
        self.world = WorldModelLearner(
            self.dynamics, rep, world_learner_cfg(base.world, 1), device=cfg.device
        )
        self.policy = InstrumentedLearner(
            self.actor,
            self.critic,
            self,
            ActorCriticPolicyLearnerCfg(
                lr=cfg.learning_rate,
                batch_size=cfg.actor_batch,
                horizon=cfg.horizon,
                gamma=0.97,
                lam=0.95,
                survival_masking=True,
            ),
            device=cfg.device,
        )
        self.optimizers = (
            self.world.optimizers
            + self.policy.actor_optimizers
            + self.policy.critic_optimizers
        )
        self._configure_updates()

    def _configure_updates(self):
        # Hybrid BPTT backward can synchronize a CUDA stream. Keep the official
        # update math and module freezing, but never capture the policy step
        # (including any nested graph from the compiled rollout actor).
        self.policy._captured_update = self.policy._update_from
        self.policy._rollout_actor = self.actor
        if self.cfg.eager or self.cfg.variant != "E" or self.cfg.device == "cpu":
            self.world._captured_update = self.world._update_from

    def index(self, t):
        return (
            t.remainder(50) if self.cfg.task == "continuous" else t.clamp(0, STEPS - 1)
        )

    def compose(self, raw, t):
        if self.cfg.variant == "A":
            return self.env.bound_action(raw.tanh())
        ref = self.commands[self.index(t)]
        return (
            self.env.bound_action(ref + self.cfg.residual_scale * raw.tanh())
            if self.residual
            else ref
        )

    def goal(self, s, t, d, yaw):
        q, _angle = target(self.env, self.cfg.task, d)
        delta = rotation_6d(quat_mul(q, quat_conj(s[:, 3:7])))
        parts = [delta, torch.stack((d, t / STEPS, yaw / 6.283185), -1)]
        if self.residual:
            i = self.index(t)
            parts.extend(
                [
                    self.commands[i],
                    self.commands[self.index(t + 5)],
                    self.desired[i] - s[:, 7:23],
                ]
            )
        return torch.cat(parts, -1)

    def observe(self, s, prev, t, d, yaw):
        sensor = torch.cat(
            [self.representation.represent(s), prev, self.tips.relative(s).flatten(1)],
            -1,
        )
        goal = self.goal(s, t, d, yaw)
        return build_actor_obs_td(
            {"turn": goal}, sensor[:, None], torch.cat([sensor, goal], -1)
        )

    def reward(self, s, n, a, prev, t, d, imagined):
        q, _ = target(self.env, self.cfg.task, d)
        err = orientation_error(n[:, 3:7], q)
        gap = self.env.drop_error(n)
        loss = torch.sigmoid((gap - 1) * 30) if imagined else (gap > 1).float()
        # Two nearby tips suffice. Proxy is computed identically on predicted and real poses.
        dist = self.tips.relative(n).abs().amax(-1).topk(2, largest=False).values
        support = torch.sigmoid((0.044 - dist) * 250).prod(-1)
        drift = (n[:, :3] - self.env.origin[:3]).norm(dim=-1)
        if self.cfg.task == "continuous":
            rate = heading_step(s, n) * d / self.env.dt
            value = 2 * (rate / 2).tanh() - 0.05 * n[:, 26:28].square().sum(1)
        else:
            progress = orientation_error(s[:, 3:7], q) - err
            near = torch.exp(-(err / 0.14).square())
            quiet = torch.exp(
                -n[:, 23:26].square().sum(1) / 0.0001
                - n[:, 26:29].square().sum(1) / 0.0225
            )
            value = (
                2 * (progress / 0.04).tanh()
                + 2 * torch.exp(-(err / 0.38).square())
                + near * (1 + 2 * quiet)
            )
        utility = (
            support * (1 + value)
            - 20 * drift
            - self.cfg.smoothness * (a - prev).square().mean(-1)
        )
        if self.residual:
            utility = utility - 8 * (a - self.commands[self.index(t)]).square().mean(1)
        reward = self.env.dt * (utility * (1 - loss) - 10 * loss)
        return reward, torch.where(t + 1 >= STEPS, 1.0, loss)

    def predict(self, s, a):
        rep = self.representation
        aux, rs = self.dynamics(
            rep.represent(s), a, rep.extract_aux_state(s), s.new_empty(len(s), 0)
        )
        return rep.reconstruct_full_state(aux, rs)

    def reset(self, start):
        self.current = tuple(
            start[k] for k in ("state", "prev", "phase", "direction", "yaw")
        )
        return self.observe(*self.current)

    def step(self, raw):
        s, prev, t, d, yaw = self.current
        a = self.compose(raw, t)
        n = self.predict(s, a)
        r, p = self.reward(s, n, a, prev, t, d, True)
        self.current = (n, a, t + 1, d, yaw + heading_step(s, n))
        return self.observe(*self.current), r, p


class Episodes:
    """The first batch is protected. Each additional slot stores one complete rollout."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.data = []
        self.cursor = 1

    def add(self, episode):
        if len(self.data) < self.cfg.replay_rounds:
            self.data.append(episode)
        else:
            self.data[self.cursor] = episode
            self.cursor = 1 + self.cursor % (self.cfg.replay_rounds - 1)
        self.pools = {}

    def draw(self, h, b, actor=False):
        parts = []
        for i, ep in enumerate(self.data):
            key = (i, h)
            if key not in self.pools:
                # Validity is a prefix. A drop at t+h-1 is a valid measured successor.
                valid = ep["valid"][:, h - 1 :]
                all_ids = valid.nonzero()
                if not len(all_ids):
                    raise RuntimeError("No complete stable windows in collection")
                event = (ep["tips"][:, h:] != ep["tips"][:, :-h]) | ep["drop"][
                    :, h - 1 :
                ]
                pools = [
                    all_ids,
                    (valid & ep["success"][:, None]).nonzero(),
                    (valid & event).nonzero(),
                ]
                self.pools[key] = [x if len(x) else all_ids for x in pools]
            size = b // len(self.data) + (i < b % len(self.data))
            if not size:
                continue
            m = size // 4
            ids = torch.cat(
                [
                    pool[torch.randint(len(pool), (k,), device=pool.device)]
                    for k, pool in zip(
                        (size - 2 * m, m, m), self.pools[key], strict=True
                    )
                ]
            )
            row, t = ids.unbind(-1)
            if actor:
                prev = ep["action"][row, (t - 1).clamp_min(0)] * (t > 0)[:, None]
                part = {
                    "state": ep["state"][row, t],
                    "prev": prev,
                    "phase": t,
                    "direction": ep["direction"][row],
                    "yaw": ep["yaw"][row, t],
                }
                parts.append(TensorDict(part, batch_size=[size]))
            else:
                time = t[:, None] + torch.arange(h + 1, device=t.device)
                a = ep["action"][row[:, None], time[:, :-1]]
                parts.append(
                    TensorDict(
                        {
                            "state": ep["state"][row[:, None], time],
                            "action": torch.nn.functional.pad(a, (0, 0, 0, 1)),
                            "sim_ctx": a.new_empty((size, h + 1, 0)),
                        },
                        batch_size=[size, h + 1],
                    )
                )
        return torch.cat(parts)
