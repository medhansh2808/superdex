"""SuperMimic training for LEAP in-hand manipulation.

The world model, its supervised multi-step learner, the multi-encoder actor and
the actor-critic BPTT learner are the official SuperMimic classes, unchanged.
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
import random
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
from superdex.hand import NUM_JOINTS, STATE_DIM, HandCfg, HandCube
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
    # SuperMimic network sizes on the RTX 4090.
    "gpu": {"device": "cuda:0", "num_envs": 512, "collect_steps": 8, "iterations": 3000,
            "world.batch": 2048, "actor.batch": 2048, "actor.horizon": 16, "eval_envs": 128,
            "eval_every": 100},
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
        line = json.dumps({"kind": kind, **data}, default=float)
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


def make_dynamics(cfg: Config, env: HandCube, rep) -> Dynamics:
    pose = torch.as_tensor(env.default_pose, dtype=torch.float32)
    return Dynamics(rep, NUM_JOINTS, 0, torch.full_like(pose, env.cfg.action_scale), pose,
                    cfg.world.hidden).to(cfg.device)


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
    for _ in range(count):
        w = replay.sample(horizon, batch)
        states = torch.cat((w["state"][:, :1], w["next_state"]), 1)
        actions = torch.cat((w["action"], w["action"][:, -1:]), 1)
        td = TensorDict({"state": states, "action": actions,
                         "sim_ctx": states.new_zeros((*states.shape[:2], 0))},
                        batch_size=states.shape[:2])
        yield td.to(device)


class Collector:
    """Steps the simulator with actor + OU exploration noise and fills the replay."""

    def __init__(self, env: HandCube, task, rep, cfg: Config, generator: torch.Generator) -> None:
        self.env, self.task, self.rep, self.cfg = env, task, rep, cfg
        self.gen = generator
        self.state = env.reset()
        self.goal = task.sample_goals(env.num_envs, generator)
        self.prev_action = torch.zeros(env.num_envs, NUM_JOINTS)
        self.noise = torch.zeros(env.num_envs, NUM_JOINTS)
        self.age = torch.zeros(env.num_envs, dtype=torch.long)
        self.episodes = {"lost": 0, "timeout": 0}

    @torch.no_grad()
    def collect(self, steps: int, replay: ReplayBuffer, actor=None, noise_std: float = 0.0):
        cfg, env, dev = self.cfg, self.env, self.cfg.device
        rho = cfg.noise_rho
        obs_log, states, actions, rewards = [], [], [], []
        if actor is not None:
            actor.eval()
        for _ in range(steps):
            eps = torch.randn(env.num_envs, NUM_JOINTS, generator=self.gen)
            self.noise = rho * self.noise + math.sqrt(1 - rho**2) * noise_std * eps
            if actor is None:
                mean = torch.zeros_like(self.noise)
            else:
                obs = observe(self.rep, self.task, self.rep.represent(self.state.to(dev)),
                              self.prev_action.to(dev), self.goal.to(dev))
                obs_log.append(obs)
                mean = actor(obs).float().cpu()
            action = mean + self.noise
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
            self.episodes["lost"] += int(terminated.sum())
            self.episodes["timeout"] += int(truncated.sum())
            if len(ended):
                self.state = env.reset(ended.numpy())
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
        self.gen = torch.Generator().manual_seed(seed)
        self.noise = None

    @torch.no_grad()
    def __call__(self, state, prev_action, goal):
        if self.kind == "zero":
            return torch.zeros_like(prev_action)
        if self.kind == "random":
            eps = torch.randn(prev_action.shape, generator=self.gen)
            self.noise = eps * self.noise_std * math.sqrt(1 - self.rho**2) + (
                0 if self.noise is None else self.rho * self.noise)
            return self.noise.clone()
        self.actor.eval()
        obs = observe(self.rep, self.task, self.rep.represent(state.to(self.device)),
                      prev_action.to(self.device), goal.to(self.device))
        return self.actor(obs).float().cpu()


@torch.no_grad()
def evaluate(env: HandCube, task: YawTask, policy, seed: int = 12345, steps: int | None = None) -> dict:
    """Fixed-seed episodes from randomized resets; half the worlds per direction.

    Metrics are physical simulator quantities: signed cube yaw (unwrapped), loss of
    the cube, and success = at least 90 deg of commanded rotation without loss.
    """
    steps = steps or env.episode_steps
    state = env.reset(rng=np.random.default_rng(seed))
    goal = task.eval_goals(env.num_envs)
    prev = torch.zeros(env.num_envs, NUM_JOINTS)
    alive = torch.ones(env.num_envs, dtype=torch.bool)
    yaw = torch.zeros(env.num_envs)
    ret = torch.zeros(env.num_envs)
    alive_steps = torch.zeros(env.num_envs)
    from superdex.tasks import yaw_delta
    for _ in range(steps):
        action = policy(state, prev, goal)
        nxt = env.step(torch.where(alive[:, None], action, 0.0))
        r, done = task.reward(state, nxt, action, prev, goal, imagined=False)
        yaw += torch.where(alive, yaw_delta(state[:, 3:7], nxt[:, 3:7]) * goal[:, 0], 0.0)
        ret += torch.where(alive, r, 0.0)
        alive &= done == 0
        alive_steps += alive
        state, prev = nxt, action
    deg = torch.rad2deg(yaw)
    out = {"signed_yaw_deg": deg.mean().item(), "signed_yaw_deg_median": deg.median().item(),
           "yaw_rate_rad_s": (yaw.sum() / (alive_steps.sum().clamp_min(1) * env.dt)).item(),
           "success_90": ((deg >= 90) & alive).float().mean().item(),
           "lost_rate": (~alive).float().mean().item(), "return": ret.mean().item()}
    for name, sel in (("pos", goal[:, 0] > 0), ("neg", goal[:, 0] < 0)):
        out[f"{name}_signed_yaw_deg"] = deg[sel].mean().item()
    return out


# ------------------------------------------------------------------- training
def save_checkpoint(path: Path, cfg: Config, it: int, actor, critic, dynamics) -> None:
    torch.save({"config": to_dict(cfg), "iteration": it, "actor": actor.state_dict(),
                "critic": critic.state_dict(), "dynamics": dynamics.state_dict()}, path)


def build(cfg: Config):
    env = HandCube(cfg.num_envs, cfg.hand, seed=cfg.seed)
    task = make_task(cfg, env)
    rep = make_representation(env, cfg).to(cfg.device)
    return env, task, rep


def train(cfg: Config, out: Path | None) -> dict:
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    log = Logger(out)
    if not cfg.device.startswith("cuda"):
        torch.compiler.set_stance("force_eager")
    seed_everything(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    env, task, rep = build(cfg)
    check_reward(task, env.rest_state)
    eval_env = HandCube(cfg.eval_envs, cfg.hand, seed=cfg.seed)
    eval_task = make_task(cfg, eval_env)

    dynamics = make_dynamics(cfg, env, rep)
    actor = make_actor(cfg, rep, task)
    critic = make_critic(cfg, rep, task)
    w = cfg.world
    wm_learner = WorldModelLearner(dynamics, rep, world_learner_cfg(w, w.updates_per_iter), device=cfg.device)
    a = cfg.actor
    imagination = Imagination(dynamics, rep, make_task(cfg, env).to(cfg.device), a.resample_goals)
    pi_learner = ActorCriticPolicyLearner(actor, critic, imagination, ActorCriticPolicyLearnerCfg(
        lr=a.lr, batch_size=a.batch, horizon=a.horizon, gamma=a.gamma, lam=a.lam,
        grad_clip_value=a.grad_clip_value,
    ), device=cfg.device)

    replay = ReplayBuffer(replay_schema(), cfg.buffer_size, cfg.num_envs, device="cpu")
    collector = Collector(env, task, rep, cfg, gen)

    baseline = evaluate(eval_env, eval_task, Policy("actor", actor, rep, task, cfg.device))
    log("eval", iteration=0, env_steps=0, **baseline)

    states, actions, _, _ = collector.collect(cfg.warmup_steps, replay, None, cfg.noise_std)
    if cfg.world_init:
        dynamics.load_state_dict(torch.load(cfg.world_init, map_location=cfg.device)["dynamics"])
    else:
        wm_learner.update_normalization(states.to(cfg.device), actions.to(cfg.device))
    for u in range(cfg.pretrain_world):
        st = wm_learner.update(world_batches(replay, w.horizon, w.batch, 1, cfg.device))
        if (u + 1) % 500 == 0:
            log("pretrain_world", update=u + 1, **{k: v.item() for k, v in st.items()})
    env_steps = cfg.warmup_steps * cfg.num_envs
    obs_log = []
    t0 = time.time()
    result = baseline
    for it in range(1, cfg.iterations + 1):
        stats = {}
        if w.updates_per_iter > 0:
            stats = {k: v.item() for k, v in wm_learner.update(
                world_batches(replay, w.horizon, w.batch, w.updates_per_iter, cfg.device)).items()}
        if cfg.train_actor:
            # SuperMimic refreshes actor normalizers from collected observations.
            if obs_log:
                actor.train()
                for obs in obs_log:
                    actor.update_normalization(obs)
            for _ in range(a.updates_per_iter):
                start = replay.sample(1, a.batch)[:, 0].to(cfg.device)
                if not obs_log:
                    actor.train()
                    actor.update_normalization(imagination.reset(start))
                stats |= {k: v.item() for k, v in pi_learner.update([start]).items()}
        states, actions, rewards, obs_log = collector.collect(
            cfg.collect_steps, replay, actor if cfg.train_actor else None, cfg.noise_std)
        if w.updates_per_iter > 0:
            wm_learner.update_normalization(states.to(cfg.device), actions.to(cfg.device))
        env_steps += cfg.collect_steps * cfg.num_envs
        if it % 10 == 0 or it == 1:
            log("train", iteration=it, env_steps=env_steps, wall_s=time.time() - t0,
                collect_reward=rewards.mean().item() / env.dt, **collector.episodes, **stats)
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            result = evaluate(eval_env, eval_task, Policy("actor", actor, rep, task, cfg.device))
            log("eval", iteration=it, env_steps=env_steps, **result)
            if out:
                save_checkpoint(out / "checkpoint.pt", cfg, it, actor, critic, dynamics)
    env.close()
    eval_env.close()
    return {"baseline": baseline, "final": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preset", action="append", default=[], choices=sorted(PRESETS))
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = Config()
    for p in args.preset:
        apply_overrides(cfg, PRESETS[p])
    apply_overrides(cfg, dict(kv.split("=", 1) for kv in args.set))
    train(cfg, args.out)


if __name__ == "__main__":
    main()
