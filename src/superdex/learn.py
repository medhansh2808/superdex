"""SuperMimic training for LEAP in-hand manipulation.

The world model, its supervised multi-step learner, the multi-encoder actor and
the actor-critic BPTT learner use the pinned SuperMimic implementation.
This module supplies the LEAP-specific pieces: replay schema, the imagined
environment adapter, exploration during collection, evaluation and logging.

Usage:
  python -m superdex.learn --out runs/x [--preset NAME] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from supermimic.learners.policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from tensordict import TensorDict

import superdex.compat  # noqa: F401  (CPU Muon speed patch)
from superdex.checkpoint import atomic_save, restore, snapshot
from superdex.hand import NUM_JOINTS, STATE_DIM, HandCfg, HandCube, WarpHandCube
from superdex.tasks import HandCubeRepresentation, YawCfg, YawTask, check_reward


# ------------------------------------------------------------------- config
@dataclass
class WorldCfg:
    hidden: tuple[int, ...] = (2048, 2048, 2048)  # SuperMimic default
    lr: float = 2e-4
    batch: int = 2048
    horizon: int = 8
    updates_per_iter: int = 10
    nominal_pos: float = 0.001  # task-scaled Bryson nominals (upstream: 0.01 m, 0.02 rad), E2
    nominal_ori: float = 0.005
    nominal_joint_pos: float = 0.1
    nominal_joint_vel: float = 3.14
    nominal_cube_vel: float = 0.02  # m/s, only with displacement prediction
    nominal_cube_avel: float = 0.5  # rad/s, only with displacement prediction
    servo_prior: bool = True
    angular_scale: float = 0.25
    angular_persistence: float = .5
    displacement: bool = True  # predict average-velocity residuals for the pose update


@dataclass
class ActorCfg:
    hidden: tuple[int, ...] = (2048, 1024, 512, 256)  # SuperMimic default
    critic_hidden: tuple[int, ...] = (256, 128)
    latent_dim: int = 32
    lr: float = 5e-4  # upstream 2e-4 assumes ~1e5 updates; E3/E5
    batch: int = 4096
    horizon: int = 32
    updates_per_iter: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    grad_clip_value: float = 0.1
    init_scale: float = 0.05  # final decoder layer scale: start near the cupped pose
    resample_goals: bool = True  # pair replay starts with fresh goals (dynamics are goal-free)


@dataclass
class Config:
    seed: int = 0
    device: str = "cpu"
    num_envs: int = 256
    iterations: int = 300
    collect_steps: int = 8  # control steps per env per iteration
    warmup_steps: int = 125  # random-policy steps before learning
    noise_std: float = 0.3  # OU exploration noise (action units) during collection
    noise_rho: float = 0.9
    warmup_noise_std: float = 0.6
    buffer_size: int = 2000  # per env
    eval_every: int = 25
    eval_envs: int = 64
    train_actor: bool = True
    world_init: str = ""  # load dynamics weights (and normalizers) from a checkpoint
    pretrain_world: int = 0  # WM updates on warmup data before the actor starts
    hand: HandCfg = field(default_factory=HandCfg)
    task: YawCfg = field(default_factory=YawCfg)
    world: WorldCfg = field(default_factory=WorldCfg)
    actor: ActorCfg = field(default_factory=ActorCfg)


PRESETS = {
    # Small networks for CPU diagnostics; same algorithm.
    "cpu": {"world.hidden": (512, 512, 512), "world.batch": 256, "actor.hidden": (512, 256, 128),
            "actor.batch": 256, "actor.horizon": 16, "num_envs": 128, "eval_envs": 32,
            "world.updates_per_iter": 4},
    "gpu": {"device": "cuda:0", "num_envs": 512, "collect_steps": 16, "iterations": 1000,
            "world.hidden": (512, 512, 512), "actor.hidden": (512, 256, 128),
            "world.batch": 512, "actor.batch": 512, "actor.horizon": 8, "eval_envs": 64,
            "actor.gamma": .94, "world.updates_per_iter": 6, "actor.updates_per_iter": 2,
            "pretrain_world": 1200, "eval_every": 50},
    "smoke": {"num_envs": 8, "eval_envs": 4, "iterations": 4, "collect_steps": 4,
              "warmup_steps": 24, "buffer_size": 32, "hand.reset_bank": 16,
              "hand.episode_seconds": 0.4, "world.batch": 16, "world.horizon": 4,
              "world.hidden": (64, 64), "world.updates_per_iter": 2,
              "actor.hidden": (64, 64), "actor.batch": 16, "actor.horizon": 4,
              "actor.updates_per_iter": 1, "pretrain_world": 4, "eval_every": 1},
}


def apply_overrides(cfg: Config, items: dict) -> Config:
    for key, value in items.items():
        *path, leaf = key.split(".")
        obj = cfg
        for p in path:
            obj = getattr(obj, p)
        current = getattr(obj, leaf)
        if isinstance(value, str):
            if isinstance(current, bool):
                value = value.lower() in ("1", "true", "yes")
            elif isinstance(current, tuple):
                value = tuple(int(v) for v in value.split(",") if v)
            elif current is not None:
                value = type(current)(value)
        setattr(obj, leaf, value)
    return cfg


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Logger:
    def __init__(self, out: Path | None) -> None:
        self.path = out / "metrics.jsonl" if out else None

    def __call__(self, kind: str, **data) -> None:
        line = json.dumps({"kind": kind, **data}, default=float, allow_nan=False)
        print(line, flush=True)
        if self.path:
            with self.path.open("a") as f:
                f.write(line + "\n")


# --------------------------------------------------------------- components
def make_task(cfg: Config, env: HandCube) -> YawTask:
    return YawTask(cfg.task, env)


def make_representation(env: HandCube, cfg: Config | None = None) -> HandCubeRepresentation:
    return HandCubeRepresentation(torch.as_tensor(env.default_pose, dtype=torch.float32),
                                  env.dt, env.cfg.decimation,
                                  displacement=True if cfg is None else cfg.world.displacement)


def world_learner_cfg(w: WorldCfg, num_batches: int) -> WorldModelLearnerCfg:
    return WorldModelLearnerCfg(
        lr=w.lr, num_batches=num_batches, batch_size=w.batch, horizon=w.horizon,
        nominal_error_root_pose_pos=w.nominal_pos, nominal_error_root_pose_ori=w.nominal_ori,
        nominal_error_joint_pos=w.nominal_joint_pos, nominal_error_joint_vel=w.nominal_joint_vel,
        nominal_error_body_vel=w.nominal_cube_vel, nominal_error_body_avel=w.nominal_cube_avel)


class ServoDynamics(Dynamics):
    """SuperMimic MLP with a local servo prior and scaled contact residuals.

    Predict endpoint and control-interval mean velocities separately. Convert
    back to the delta and integration residual expected by the representation.
    """
    def forward(self, rep_state, action, aux_state, sim_ctx):
        target = self.proc(action)
        x = torch.cat((self.state_normalizer(rep_state), self.action_normalizer(target), sim_ctx), -1)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            output = self.mlp(x).float()
        v, w, q, dq = rep_state[..., 4:7], rep_state[..., 7:10], rep_state[..., 10:26], rep_state[..., 26:42]
        error = target - q
        end, mean = output.chunk(2, dim=-1)
        def velocity(residual, servo):
            return torch.cat((.5*v + .03*residual[..., :3], self.angular_persistence*w + self.angular_scale*residual[..., 3:6],
                              servo + residual[..., 6:]), -1)
        initial = torch.cat((v, w, dq), -1)
        delta = velocity(end, 23.*error + .04*dq) - initial
        correction = velocity(mean, 34.*error + .24*dq) - initial - .55*delta
        return self._apply_prediction(aux_state, rep_state, torch.cat((delta, correction), -1), self.dt)


def make_dynamics(cfg: Config, env: HandCube, rep) -> Dynamics:
    pose = torch.as_tensor(env.default_pose, dtype=torch.float32)
    cls = ServoDynamics if cfg.world.servo_prior and getattr(rep, "displacement", False) and env.cfg.decimation == 10 else Dynamics
    model = cls(rep, NUM_JOINTS, 0, torch.full_like(pose, env.cfg.action_scale), pose,
                    cfg.world.hidden).to(cfg.device)
    model.angular_scale = cfg.world.angular_scale
    model.angular_persistence = cfg.world.angular_persistence
    return model


def make_actor(cfg: Config, rep, task) -> MultiEncoderAE:
    def live_goals(*_):
        raise RuntimeError("goals come from the LEAP task")

    actor = MultiEncoderAE(
        obs_dim=rep.rep_state_dim + NUM_JOINTS, action_dim=NUM_JOINTS,
        task_specs=[TaskSpec(task.name, task.goal_dim, live_goals)], slot_mix={task.name: 1.0},
        latent_dim=cfg.actor.latent_dim, hidden_dims=cfg.actor.hidden, latent_bc_weight=0.0,
        history_length=1,
    ).to(cfg.device)
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(cfg.actor.init_scale)
        actor.decoder[-1].bias.zero_()
    return actor


def make_critic(cfg: Config, rep, task) -> torch.nn.Module:
    return build_mlp(rep.rep_state_dim + NUM_JOINTS + task.goal_dim, cfg.actor.critic_hidden, 1).to(cfg.device)


def observe(rep, task, rep_state, prev_action, goal) -> TensorDict:
    sensor = torch.cat((rep_state, prev_action), -1)
    return build_actor_obs_td({task.name: goal}, sensor.unsqueeze(1), torch.cat((sensor, goal), -1))


class Imagination:
    """World-model environment with the interface the SuperMimic BPTT learner expects."""

    def __init__(self, dynamics: Dynamics, rep, task, resample_goals: bool) -> None:
        self.dynamics = dynamics
        self.representation = rep
        self.task = task
        self.resample_goals = resample_goals
        self.max_step_reward = task.max_step_reward

    def reset(self, start: TensorDict) -> TensorDict:
        self.state = start["state"]
        self.aux = self.representation.extract_aux_state(self.state)
        self.rep_state = self.representation.represent(self.state)
        self.prev_action = start["prev_action"]
        goal = start["goal"]
        if self.resample_goals:  # device-side sampling (capture-safe)
            goal = (torch.full_like(goal, float(self.task.cfg.direction)) if self.task.cfg.direction
                    else torch.where(torch.rand_like(goal) < 0.5, -1.0, 1.0))
        self.goal = goal
        self.ctx = self.state.new_zeros((len(self.state), 0))
        return observe(self.representation, self.task, self.rep_state, self.prev_action, self.goal)

    def step(self, action: torch.Tensor):
        action = self.task.command(action, self.prev_action)
        self.aux, self.rep_state = self.dynamics(self.rep_state, action, self.aux, self.ctx)
        next_state = self.representation.reconstruct_full_state(self.aux, self.rep_state)
        reward, done = self.task.reward(self.state, next_state, action, self.prev_action, self.goal,
                                        imagined=True)
        self.state, self.prev_action = next_state, action
        return observe(self.representation, self.task, self.rep_state, action, self.goal), reward, done


def replay_schema() -> dict[str, FieldSpec]:
    return {
        "state": FieldSpec(STATE_DIM), "next_state": FieldSpec(STATE_DIM),
        "action": FieldSpec(NUM_JOINTS), "prev_action": FieldSpec(NUM_JOINTS), "goal": FieldSpec(1),
        "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool),
    }


def world_batches(replay: ReplayBuffer, horizon: int, batch: int, count: int, device: str):
    """H measured transitions per window, including a terminal successor at the end."""
    n, capacity = replay.num_transitions, replay.buffer_size
    base = replay._step if n == capacity else 0
    if n < horizon:
        raise RuntimeError(f"Need at least {horizon} ticks for a dynamics window")
    slots = (base + torch.arange(n, device=replay.device)) % capacity
    store = replay._storage
    ended = store["terminated"][:, slots] | store["truncated"][:, slots]
    prefix = torch.nn.functional.pad(ended.cumsum(1, dtype=torch.int32), (1, 0))
    eligible = (prefix[:, horizon - 1:n] == prefix[:, :n - horizon + 1]).nonzero()
    if not len(eligible):
        raise RuntimeError("Replay contains no contiguous dynamics windows")
    offsets = torch.arange(horizon, device=replay.device)
    for _ in range(count):
        world, start = eligible[torch.randint(len(eligible), (batch,), device=replay.device)].unbind(1)
        positions = (base + start[:, None] + offsets) % capacity
        w = store[world[:, None], positions]
        states = torch.cat((w["state"][:, :1], w["next_state"]), 1)
        actions = torch.cat((w["action"], w["action"][:, -1:]), 1)
        yield TensorDict({"state": states, "action": actions,
                          "sim_ctx": states.new_empty((*states.shape[:2], 0))},
                         batch_size=states.shape[:2]).to(device)


class Collector:
    """Steps the simulator with actor + OU exploration noise and fills the replay."""

    def __init__(self, env: HandCube, task, rep, cfg: Config, generator: torch.Generator) -> None:
        self.env, self.task, self.rep, self.cfg = env, task, rep, cfg
        self.gen = generator
        self.state = env.reset()
        self.goal = task.sample_goals(env.num_envs, generator)
        self.prev_action = self.state.new_zeros(env.num_envs, NUM_JOINTS)
        self.noise = torch.zeros_like(self.prev_action)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.episodes = torch.zeros(2, dtype=torch.long, device=env.device)
        self.exploration_scale = torch.linspace(.5, 1.5, env.num_envs, device=env.device)[:, None]


    @torch.no_grad()
    def collect(self, steps: int, replay: ReplayBuffer, actor=None, noise_std: float = 0.0):
        cfg, env, dev = self.cfg, self.env, self.cfg.device
        rho = cfg.noise_rho
        obs_log, states, actions, rewards = [], [], [], []
        if actor is not None:
            actor.eval()
        for _ in range(steps):
            eps = torch.randn(env.num_envs, NUM_JOINTS, generator=self.gen, device=env.device)
            self.noise = rho * self.noise + math.sqrt(1 - rho**2) * noise_std * self.exploration_scale * eps
            if actor is None:
                mean = torch.zeros_like(self.noise)
            else:
                obs = observe(self.rep, self.task, self.rep.represent(self.state.to(dev)),
                              self.prev_action.to(dev), self.goal.to(dev))
                obs_log.append(obs)
                mean = actor(obs).float().to(env.device)
                if self.task.cfg.max_action_change > 0:
                    mean = self.task.command(mean, self.prev_action)
            action = self.task.bound_action(mean + self.noise)
            next_state = env.step(action)
            r, done = self.task.reward(self.state, next_state, action, self.prev_action, self.goal,
                                       imagined=False)
            self.age += 1
            terminated = done.bool()
            truncated = (self.age >= env.episode_steps) & ~terminated
            replay.insert(TensorDict({
                "state": self.state, "next_state": next_state, "action": action,
                "prev_action": self.prev_action, "goal": self.goal,
                "terminated": terminated, "truncated": truncated,
            }, batch_size=[env.num_envs]).to(replay.device))
            states.append(self.state)
            actions.append(action)
            rewards.append(r)
            self.state, self.prev_action = next_state, action
            ended = (terminated | truncated).nonzero().flatten()
            self.episodes += torch.stack((terminated.sum(), truncated.sum()))
            if len(ended):
                self.state = env.reset(ended if ended.is_cuda else ended.numpy())
                self.goal[ended] = self.task.sample_goals(len(ended), self.gen)
                self.prev_action[ended] = 0
                self.noise[ended] = 0
                self.age[ended] = 0
        return torch.stack(states), torch.stack(actions), torch.stack(rewards), obs_log


# ----------------------------------------------------------------- evaluation
class Policy:
    """Deterministic actor, zero-action hold, or OU random policy for baselines."""

    def __init__(self, kind: str, actor=None, rep=None, task=None, device="cpu", noise_std=0.3,
                 rho=0.9, seed=0):
        self.kind, self.actor, self.rep, self.task, self.device = kind, actor, rep, task, device
        self.noise_std, self.rho = noise_std, rho
        self.seed = seed
        self.gen = None
        self.noise = None

    @torch.no_grad()
    def __call__(self, state, prev_action, goal):
        if self.kind == "zero":
            return torch.zeros_like(prev_action)
        if self.kind == "random":
            if self.gen is None:
                self.gen = torch.Generator(device=state.device).manual_seed(self.seed)
            eps = torch.randn(prev_action.shape, generator=self.gen, device=state.device)
            self.noise = eps * self.noise_std * math.sqrt(1 - self.rho**2) + (
                0 if self.noise is None else self.rho * self.noise)
            return self.noise.clone()
        self.actor.eval()
        obs = observe(self.rep, self.task, self.rep.represent(state.to(self.device)),
                      prev_action.to(self.device), goal.to(self.device))
        return self.actor(obs).float().to(state.device)


@torch.no_grad()
def evaluate(env: HandCube, task: YawTask, policy, seed: int = 12345, steps: int | None = None,
             *, capture=None, model=None, horizon=8) -> dict:
    """Fixed-seed episodes from randomized resets; half the worlds per direction.

    Metrics are physical simulator quantities: signed cube yaw (unwrapped), loss of
    the cube, and success = at least 90 deg of commanded rotation without loss.
    """
    steps = steps or env.episode_steps
    state = env.reset(rng=np.random.default_rng(seed))
    goal = task.eval_goals(env.num_envs)
    prev = state.new_zeros(env.num_envs, NUM_JOINTS)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    yaw = state.new_zeros(env.num_envs)
    ret = torch.zeros_like(yaw)
    alive_steps = torch.zeros_like(yaw)
    from superdex.tasks import yaw_delta
    metrics = {}
    if model is not None:
        from superdex.diagnostics import angle
        dyn, rep = model
        dyn.eval()
        imagined = Imagination(dyn, rep, task, False)
        obs = imagined.reset({"state": state, "prev_action": prev, "goal": goal})
        origin = state
        aux, rs = imagined.aux, imagined.rep_state
        imagined_yaw = torch.zeros_like(ret)
        predicted = torch.zeros_like(ret)
        survival = torch.ones_like(ret)
    for t in range(steps):
        if capture:
            capture(env)
        action = torch.where(alive[:, None], task.command(policy(state, prev, goal), prev), 0.)
        nxt = env.step(action)
        r, done = task.reward(state, nxt, action, prev, goal, imagined=False)
        ret += torch.where(alive, r, 0.0)
        if model is not None and t < horizon:
            # Matched closed-loop returns, plus open-loop predictions of measured actions.
            old = imagined.state
            obs, ir, prob = imagined.step(policy.actor(obs).float())
            predicted += survival * ir
            survival *= 1 - prob
            imagined_yaw += survival * yaw_delta(old[:, 3:7], imagined.state[:, 3:7]) * goal[:, 0]
            aux, rs = dyn(rs, action, aux, imagined.ctx)
            if t + 1 in (1, 4, 8, horizon):
                est = rep.reconstruct_full_state(aux, rs)
                for name, pred in (("wm", est), ("stationary", origin)):
                    prefix = f"{name}_{t+1}"
                    metrics[prefix+"_mm"] = ((pred[alive, :3]-nxt[alive, :3]).norm(dim=-1).mean()*1000).item() if alive.any() else None
                    metrics[prefix+"_deg"] = angle(pred[alive, 3:7], nxt[alive, 3:7]).rad2deg().mean().item() if alive.any() else None
            if t + 1 == min(steps, horizon):
                metrics.update(horizon=t+1, imagined_yaw_deg=imagined_yaw.rad2deg().mean().item(), imagined_return=predicted.mean().item(),
                               simulator_return=ret.mean().item(), gap=(predicted-ret).mean().item())
        alive &= done == 0
        yaw += torch.where(alive, yaw_delta(state[:, 3:7], nxt[:, 3:7]) * goal[:, 0], 0.0)
        if model is not None and t + 1 == min(steps, horizon):
            metrics["simulator_yaw_deg"] = yaw.rad2deg().mean().item()
        alive_steps += alive
        state, prev = nxt, action
    deg = torch.rad2deg(yaw)
    out = {"signed_yaw_deg": deg.mean().item(), "signed_yaw_deg_median": deg.median().item(),
           "yaw_rate_rad_s": (yaw.sum() / (alive_steps.sum().clamp_min(1) * env.dt)).item(),
           "success_360": ((deg >= 360) & alive).float().mean().item(),
           "success_90": ((deg >= 90) & alive).float().mean().item(),
           "lost_rate": (~alive).float().mean().item(), "return": ret.mean().item(),
           "grasp_seconds": alive_steps.mean().item() * env.dt}
    for name, sel in (("pos", goal[:, 0] > 0), ("neg", goal[:, 0] < 0)):
        if sel.any():
            out[f"{name}_signed_yaw_deg"] = deg[sel].mean().item()
            out[f"{name}_success_360"] = ((deg[sel] >= 360) & alive[sel]).float().mean().item()
            out[f"{name}_success_90"] = ((deg[sel] >= 90) & alive[sel]).float().mean().item()
            out[f"{name}_lost_rate"] = (~alive[sel]).float().mean().item()
    return out | metrics


# ------------------------------------------------------------------- training
class InstrumentedLearner(ActorCriticPolicyLearner):
    def _fit_critic(self, rollout, last_obs):
        stats = super()._fit_critic(rollout, last_obs)
        norms = [p.grad.detach().norm() for p in self.critic.parameters() if p.grad is not None]
        return stats | {"critic_grad_norm_clipped": torch.stack(norms).norm()}


def config_from(data):
    cfg = Config()
    cfg.world.servo_prior = False  # legacy checkpoint
    cfg.world.angular_scale = .7
    for key, value in data.items():
        if isinstance(value, dict):
            apply_overrides(cfg, {key+"."+k: v for k, v in value.items()})
        else:
            setattr(cfg, key, value)
    return cfg


def make_env(cfg, count, seed):
    if torch.device(cfg.device).type == "cuda":
        return WarpHandCube(count, cfg.hand, seed=seed, device=cfg.device)
    return HandCube(count, cfg.hand, seed=seed)


def build(cfg: Config):
    env = make_env(cfg, cfg.num_envs, cfg.seed)
    task = make_task(cfg, env)
    rep = make_representation(env, cfg).to(cfg.device)
    return env, task, rep


def train(cfg: Config, out: Path | None, resume=None) -> dict:
    if cfg.world.updates_per_iter == 0 and cfg.pretrain_world and cfg.world_init:
        raise ValueError("For frozen pretrained dynamics also set pretrain_world=0")
    if cfg.task.direction not in (-1, 0, 1) or cfg.actor.batch * cfg.actor.horizon % 4:
        raise ValueError("Invalid yaw direction or critic batch not divisible by four")
    if min(cfg.buffer_size, cfg.warmup_steps) < cfg.world.horizon:
        raise ValueError("Replay and warmup must cover the dynamics horizon")
    if out:
        if (out / "config.json").exists():
            raise FileExistsError("Use a new run directory, including for resume")
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    log = Logger(out)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log("run", sha=sha, torch=str(torch.__version__), device=cfg.device, seed=cfg.seed,
        output=str(out), resume_iteration=resume["iteration"] if resume else None)
    if not cfg.device.startswith("cuda") or os.getenv("SUPERDEX_EAGER") == "1":
        torch.compiler.set_stance("force_eager")
    seed_everything(cfg.seed)
    gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    env, task, rep = build(cfg)
    check_reward(task, env.rest_state)
    eval_env = make_env(cfg, cfg.eval_envs, cfg.seed + 10000)
    eval_task = make_task(cfg, eval_env)

    dynamics = make_dynamics(cfg, env, rep)
    actor = make_actor(cfg, rep, task)
    critic = make_critic(cfg, rep, task)
    w = cfg.world
    wm_learner = WorldModelLearner(dynamics, rep, world_learner_cfg(w, 1), device=cfg.device)
    a = cfg.actor
    imagination = Imagination(dynamics, rep, make_task(cfg, env).to(cfg.device), a.resample_goals)
    pi_learner = InstrumentedLearner(actor, critic, imagination, ActorCriticPolicyLearnerCfg(
        lr=a.lr, batch_size=a.batch, horizon=a.horizon, gamma=a.gamma, lam=a.lam,
        grad_clip_value=a.grad_clip_value,
    ), device=cfg.device)

    replay = ReplayBuffer(replay_schema(), cfg.buffer_size, cfg.num_envs, device=cfg.device)
    collector = Collector(env, task, rep, cfg, gen)

    optimizers = wm_learner.optimizers + pi_learner.actor_optimizers + pi_learner.critic_optimizers
    policy = Policy("actor", actor, rep, task, cfg.device)
    t0 = time.monotonic()
    first, elapsed, best = 0, 0., None

    def fit(count):
        if not count:
            return {}
        sums = {}
        for batch in world_batches(replay, w.horizon, w.batch, count, cfg.device):
            for key, value in wm_learner.update([batch]).items():
                sums[key] = sums.get(key, 0.) + value
        return {key: value.item() / count for key, value in sums.items()}

    if resume:
        first, elapsed = resume["iteration"], resume["wall_s"]
        if cfg.iterations <= first:
            raise ValueError("Set iterations higher than the saved iteration")
        baseline, best, env_steps = resume["baseline"], resume["best"], resume["env_steps"]
        for name, module in (("actor", actor), ("critic", critic), ("dynamics", dynamics)):
            module.load_state_dict(resume[name])
        restore(resume.pop("restart"), collector, replay, optimizers)
        if out:
            atomic_save(best["weights"], out/"best.pt")
    else:
        baseline = evaluate(eval_env, eval_task, policy)
        log("eval", iteration=0, env_steps=0, **baseline)
        states, actions, _, _ = collector.collect(cfg.warmup_steps, replay, None, cfg.warmup_noise_std)
        if cfg.world_init:
            init = torch.load(cfg.world_init, map_location="cpu", weights_only=True)
            for key in ("cube_mm", "decimation", "action_scale"):
                if init["config"]["hand"][key] != getattr(cfg.hand, key):
                    raise ValueError(f"Incompatible pretrained dynamics: {key}")
            saved = config_from(init["config"]).world
            for key in ("servo_prior", "angular_scale", "angular_persistence", "displacement"):
                if getattr(saved, key) != getattr(w, key):
                    raise ValueError(f"Incompatible pretrained dynamics: {key}")
            dynamics.load_state_dict(init["dynamics"])
        else:
            wm_learner.update_normalization(states, actions)
        if cfg.pretrain_world:
            log("pretrain_world", updates=cfg.pretrain_world, **fit(cfg.pretrain_world))
        env_steps = cfg.warmup_steps * cfg.num_envs
    start_steps, online = env_steps, time.monotonic()
    for it in range(first + 1, cfg.iterations + 1):
        stats = fit(w.updates_per_iter)
        if cfg.train_actor:
            for u in range(a.updates_per_iter):
                start = replay.sample_causal(1, a.batch)[0][:, 0]
                if it == 1 and u == 0:
                    actor.train()
                    actor.update_normalization(imagination.reset(start))
                stats |= {k: v.item() for k, v in pi_learner.update([start]).items()}
                stats["Policy/actor_loss"] = -stats["Policy/reward"] * a.horizon * env.dt
        states, actions, rewards, obs_log = collector.collect(
            cfg.collect_steps, replay, actor if cfg.train_actor else None, cfg.noise_std)
        actor.train()
        for obs in obs_log:
            actor.update_normalization(obs)
        if w.updates_per_iter:
            wm_learner.update_normalization(states, actions)
        env_steps += cfg.collect_steps * cfg.num_envs
        log("train", iteration=it, env_steps=env_steps, wall_s=elapsed+time.monotonic()-t0,
            transitions_s=(env_steps-start_steps)/(time.monotonic()-online),
            collect_reward=rewards.mean().item()/env.dt, action_std=actions.std().item(),
            saturation=((actions == task.low) | (actions == task.high)).float().mean().item(),
            peak_torch_mib=torch.cuda.max_memory_reserved(cfg.device)/2**20 if states.is_cuda else 0,
            lost=int(collector.episodes[0]), timeout=int(collector.episodes[1]), **stats)
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            result = evaluate(eval_env, eval_task, policy, model=(dynamics, rep), horizon=a.horizon)
            log("eval", iteration=it, env_steps=env_steps, **result)
            if out:
                weights = dict(config=to_dict(cfg), iteration=it, actor=actor.state_dict(),
                               critic=critic.state_dict(), dynamics=dynamics.state_dict(), sha=sha)
                rank = (result["success_360"], result["success_90"], -result["lost_rate"], result["return"])
                if best is None or rank > best["rank"]:
                    atomic_save(weights, out/"best.pt")
                    best = dict(rank=rank, weights=torch.load(out/"best.pt", map_location="cpu", weights_only=True))
                atomic_save(dict(**weights, env_steps=env_steps, baseline=baseline, best=best,
                                 wall_s=elapsed+time.monotonic()-t0,
                                 restart=snapshot(collector, replay, optimizers)), out/"checkpoint.pt")
    env.close()
    eval_env.close()
    return {"baseline": baseline, "final": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preset", action="append", default=[], choices=sorted(PRESETS))
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resume and ("restart" not in resume or args.preset or any(
            x.split("=")[0] not in ("iterations", "eval_every") for x in args.set)):
        parser.error("Resume requires checkpoint.pt and permits only iterations and eval_every overrides")
    cfg = config_from(resume["config"]) if resume else Config()
    for p in args.preset:
        apply_overrides(cfg, PRESETS[p])
    apply_overrides(cfg, dict(kv.split("=", 1) for kv in args.set))
    train(cfg, args.out, resume)


if __name__ == "__main__":
    main()
