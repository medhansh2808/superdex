"""Shared SuperMimic decoder and individual task encoders and critics."""

import torch
from torch import nn

from superdex.learn import (
    ActorCriticPolicyLearnerCfg,
    InstrumentedLearner,
    MultiEncoderAE,
    TaskSpec,
    build_actor_obs_td,
    build_mlp,
)
from superdex.tasks import quat_conj, quat_mul, rotation_6d

from .dynamics import features
from .skills import GOAL, reward


def make_actor(tasks, cfg):
    actor = MultiEncoderAE(
        obs_dim=130,
        action_dim=20,
        task_specs=[TaskSpec(t, 68, GOAL.get) for t in tasks],
        slot_mix={tasks[0]: 1.0},
        latent_dim=32,
        hidden_dims=(128, 64),
        latent_bc_weight=0.0,
        history_length=1,
    ).to(cfg.device)
    nn.init.zeros_(actor.decoder[-1].weight)
    nn.init.zeros_(actor.decoder[-1].bias)
    return actor


class Policy:
    max_step_reward = 0.08

    def __init__(self, task, env, cfg, actor, dynamics, ref, shared=None):
        self.task, self.env, self.cfg, self.actor, self.dynamics = (
            task,
            env,
            cfg,
            actor,
            dynamics,
        )
        self.representation = nn.Identity()
        self.representation.dt = 0.02
        self.delta = ref["delta"]
        self.desired = ref["state"]
        self.scale = env.tensor([cfg.residual] * 16 + [0.01, 0.01, 0.01, 0.09])
        self.critic = build_mlp(198, (128, 64), 1).to(cfg.device)
        self.level = (
            0.25 if task in ("pen_spin", "coin_roll", "screwdriver_turn") else 1.0
        )
        self.learner = learner = InstrumentedLearner(
            actor,
            self.critic,
            self,
            ActorCriticPolicyLearnerCfg(
                lr=cfg.lr,
                batch_size=cfg.batch,
                horizon=cfg.horizon,
                gamma=0.97,
                lam=0.95,
            ),
            device=cfg.device,
        )
        learner._captured_update = learner._update_from
        learner._rollout_actor = actor
        if shared is not None:
            learner.actor_optimizers = shared

    def activate(self):
        self.actor.set_slot_mix({self.task: 1.0})

    def combine(self, raw, base, prev, older, t):
        ref = base + self.delta[t.clamp_max(self.cfg.steps - 1)]
        return self.env.bound(ref + raw.tanh() * self.scale, prev, older)

    def obs(self, s, c, base, prev, older, t, x, total, level):
        i = t.clamp_max(self.cfg.steps - 1)
        goal = torch.cat(
            [
                self.delta[i],
                self.delta[(i + 5).clamp_max(self.cfg.steps - 1)],
                self.desired[i, 7:23] - s[:, 7:23],
                (x[:, :3] - s[:, :3]) * 10,
                rotation_6d(quat_mul(x[:, 3:7], quat_conj(s[:, 3:7]))),
                torch.stack(
                    [
                        t / self.cfg.steps,
                        total / GOAL[self.task],
                        torch.full_like(total, level),
                    ],
                    -1,
                ),
            ],
            -1,
        )
        sensor = torch.cat([features(self.env, s, c), prev, (prev - older) * 5], -1)
        return build_actor_obs_td(
            {self.task: goal}, sensor[:, None], torch.cat([sensor, goal], -1)
        )

    def reset(self, start):
        self.activate()
        self.s, self.c, self.base, self.prev, self.older, self.t, self.x, self.total = (
            start[k] for k in ("s", "c", "base", "prev", "older", "t", "x", "total")
        )
        return self.observe()

    def observe(self):
        return self.obs(
            self.s,
            self.c,
            self.base,
            self.prev,
            self.older,
            self.t,
            self.x,
            self.total,
            self.level,
        )

    def step(self, raw):
        a = self.combine(raw, self.base, self.prev, self.older, self.t)
        n, logits = self.dynamics(self.env, self.s, self.c, a)
        c = logits.sigmoid()
        r, done, dp = reward(
            self.task,
            self.s,
            n,
            self.x,
            c,
            a,
            self.prev,
            self.t / self.cfg.steps,
            self.total,
            GOAL[self.task] * self.level,
            True,
        )
        r = r - 0.002 * raw.tanh().square().mean(-1)
        self.s, self.c, self.prev, self.older, self.t, self.total = (
            n,
            c,
            a,
            self.prev,
            self.t + 1,
            self.total + dp,
        )
        done = torch.where(self.t >= self.cfg.steps, 1.0, done)
        return self.observe(), r, done
