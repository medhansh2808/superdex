"""Compare uniform and demonstration-biased SuperMimic actor starts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from supermimic.learners.policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.tasks.task_spec import TaskSpec

from superdex.manipulation import CubeManipulation, orientation_error
from superdex.plus30 import EVAL_SHIFTS, STEPS, TurnScore, goals, log, start_turn
from superdex.train import ImaginedManipulation


@torch.no_grad()
def evaluate(env, actor):
    state, action, stable = start_turn(env, EVAL_SHIFTS)
    zero = torch.zeros_like(action)
    target = goals(env, env.num_envs)
    score = TurnScore(env, state, stable)
    actor.eval()
    for _ in range(STEPS):
        action = env.bound_action(actor(env.observe(env.rep.represent(state), action, target)))
        following = env.step(torch.where(score.alive[:, None], action, zero))
        score.update(state, following, env.fingertip_contacts())
        state = following
    return dict(
        nominal_success=bool(score.success()[0]),
        perturbed_successes=int(score.success()[1:7].sum()),
        perturbed_stable_starts=int(stable[1:7].sum()),
        drops=int((stable & ~score.alive)[:7].sum()),
        supported_arrivals=int(score.reached[:7].sum()),
        nominal_yaw_deg=float(score.yaw[0]),
        max_hold_s=float(score.longest[:7].max()) * env.dt,
        nominal_hold_s=float(score.hold[0]) * env.dt,
    )


def load_data(path, *, validation=False):
    with np.load(path, allow_pickle=False) as archive:
        keys = ("state", "next_state", "action", "valid")
        if not validation:
            keys += ("prev_action", "tip_count", "success")
        data = {key: archive[key] for key in keys}
        if validation:
            shared = np.flatnonzero(archive["group"] == 2)[:3]
            data["valid"][shared] = False
    continued = data["valid"][:, 1:]
    if (continued & ~data["valid"][:, :-1]).any():
        raise ValueError(f"Noncontiguous episode in {path}")
    if not np.array_equal(data["state"][:, 1:][continued], data["next_state"][:, :-1][continued]):
        raise ValueError(f"Inconsistent successor states in {path}")
    return data


def windows(data, horizon):
    valid = np.lib.stride_tricks.sliding_window_view(data["valid"], horizon, axis=1)
    pool = np.argwhere(valid.all(-1))
    if not len(pool):
        raise ValueError(f"No eligible {horizon}-step dynamics windows")
    return pool


def sample(data, pool, size, rng, device, *, horizon=None):
    episode, start = pool[rng.integers(len(pool), size=size)].T
    if horizon is None:
        fields = {key: torch.as_tensor(data[key][episode, start], device=device)
                  for key in ("state", "prev_action")}
        return TensorDict(fields, batch_size=(size,))
    at = start[:, None] + np.arange(horizon)
    following = data["next_state"][episode[:, None], at]
    states = np.concatenate([data["state"][episode, start, None], following], axis=1)
    actions = data["action"][episode[:, None], at]
    state = torch.as_tensor(states, device=device)
    return TensorDict({
        "state": state,
        "action": torch.as_tensor(np.concatenate([actions, actions[:, -1:]], axis=1), device=device),
        "sim_ctx": state.new_empty(size, horizon + 1, 0),
    }, batch_size=(size, horizon + 1))


@torch.no_grad()
def validate_model(env, model, heldout):
    batch = sample(heldout, windows(heldout, 8), 512, np.random.default_rng(912), env.device, horizon=8)
    state = batch["state"][:, 0]
    aux, rep = env.rep.extract_aux_state(state), env.rep.represent(state)
    for step in range(1, 9):
        aux, rep = model(rep, batch["action"][:, step - 1], aux, batch["sim_ctx"][:, 0])
        if step in (1, 4, 8):
            actual = batch["state"][:, step]
            predicted = env.rep.reconstruct_full_state(aux, rep)

            def error(estimate):
                distance = (estimate[:, :3] - actual[:, :3]).norm(dim=-1).mean()
                angle = orientation_error(estimate[:, 3:7], actual[:, 3:7])
                return dict(position_mm=float(1000 * distance), orientation_deg=float(torch.rad2deg(angle).mean()))

            log("heldout", dict(horizon=step, model=error(predicted), stationary=error(state)))


def make_actor(env, width):
    def external_goals(*_):
        raise RuntimeError("The +30-degree task supplies actor goals")

    actor = MultiEncoderAE(
        obs_dim=env.rep.rep_state_dim + 16, action_dim=16,
        task_specs=[TaskSpec("positive", 1, external_goals)], slot_mix={"positive": 1.},
        latent_dim=32, hidden_dims=(width, width), latent_bc_weight=0., history_length=1,
    ).to(env.device)
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(.05)
        actor.decoder[-1].bias.zero_()
    return actor


def save(path, value):
    with path.open("xb") as stream:
        torch.save(value, stream)


def train_world(env, model, data, args):
    device = env.device
    pool = windows(data, 4)
    rng = np.random.default_rng(args.seed)
    learner = WorldModelLearner(model, env.rep, WorldModelLearnerCfg(
        horizon=4, batch_size=args.batch, num_batches=1, nominal_error_body_avel=1.), device=device)
    stats = sample(data, pool, 1024, rng, device, horizon=4)
    learner.update_normalization(stats["state"][:, :-1], stats["action"][:, :-1])
    for step in range(1, args.wm_updates + 1):
        batch = sample(data, pool, args.batch, rng, device, horizon=4)
        loss = learner.update([batch])
        if step == 1 or step % 80 == 0 or step == args.wm_updates:
            log("world", {"step": step, **{key: float(value) for key, value in loss.items()}})
    save(args.out / "world.pt", dict(dynamics=model.state_dict(), width=args.width, seed=args.seed,
                                    optimizers=[o.state_dict() for o in learner.optimizers],
                                    rng_json=json.dumps(rng.bit_generator.state), steps=args.wm_updates))


def train_actor(env, model, data, args, fraction):
    device = env.device
    ordinary = np.argwhere(data["valid"])
    if not len(ordinary):
        raise ValueError("No valid actor starts")
    demo_count = round(args.batch * fraction)
    use = data["valid"] & data["success"][:, None] & (data["tip_count"] >= 2)
    use[:, -env.hold_steps:] = False
    successful = np.argwhere(use)
    if demo_count and not len(successful):
        raise ValueError("No supported intermediate states in the successful episodes")
    torch.manual_seed(args.seed + 1)
    base_rng = np.random.default_rng(args.seed + 1)
    demo_rng = np.random.default_rng(args.seed + 2)
    actor = make_actor(env, args.width)
    critic = build_mlp(env.rep.rep_state_dim + 17, (128, 64), 1).to(device)
    learner = ActorCriticPolicyLearner(
        actor, critic, ImaginedManipulation(env, model),
        ActorCriticPolicyLearnerCfg(horizon=8, batch_size=args.batch), device=device)
    target = goals(env, args.batch)
    log("eval", dict(demo_fraction=fraction, step=0, **evaluate(env, actor)))
    for step in range(1, args.actor_updates + 1):
        starts = sample(data, ordinary, args.batch, base_rng, device)
        if demo_count:
            starts[-demo_count:] = sample(data, successful, demo_count, demo_rng, device)
        starts.update(target)
        with torch.no_grad():
            actor.train()
            actor.update_normalization(env.observe(
                env.rep.represent(starts["state"]), starts["prev_action"], target))
        policy = learner.update([starts])
        if step == 1 or step % 60 == 0 or step == args.actor_updates:
            log("actor", {"demo_fraction": fraction, "step": step,
                          **{key: float(value) for key, value in policy.items()}})
            log("eval", dict(demo_fraction=fraction, step=step, **evaluate(env, actor)))
            save(args.out / f"actor-{round(fraction * 100)}-step{step:04d}.pt",
                 dict(actor=actor.state_dict(), critic=critic.state_dict(), width=args.width,
                      seed=args.seed, demo_fraction=fraction, iteration=step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Collected train-71.npz with sibling heldout-113.npz")
    parser.add_argument("out", type=Path, help="New directory for pilot checkpoints")
    parser.add_argument("--world", type=Path, help="Load fitted dynamics from an existing pilot")
    parser.add_argument("--variant", choices=("both", "uniform", "demo"), default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--wm-updates", type=int, default=320)
    parser.add_argument("--actor-updates", type=int, default=180)
    args = parser.parse_args()
    if min(args.width, args.wm_updates, args.actor_updates) < 1 or args.batch < 4 or args.batch % 4:
        parser.error("Use positive widths and updates and a batch size divisible by four")
    heldout_path = args.archive.with_name("heldout-113.npz")
    data = load_data(args.archive)
    heldout = load_data(heldout_path, validation=True)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    for name, path in (("train_sha256", args.archive), ("heldout_sha256", heldout_path)):
        with path.open("rb") as stream:
            config[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    log("config", dict(config, successful_episodes=int(data["success"].sum())))
    torch.compiler.set_stance("force_eager")
    torch.manual_seed(args.seed)
    env = CubeManipulation(len(EVAL_SHIFTS), "cuda:0", cube_mm=50, yaw_reward="quarter")
    model = Dynamics(env.rep, 16, 0, torch.full_like(env.action_offset, .35),
                     env.action_offset, (args.width,) * 3).to(env.device)
    if args.world is None:
        train_world(env, model, data, args)
    else:
        weight = torch.load(args.world, weights_only=True, map_location=env.device)
        if weight["width"] != args.width:
            parser.error("--width must match the world-model checkpoint")
        model.load_state_dict(weight["dynamics"])
    model.eval().requires_grad_(False)
    validate_model(env, model, heldout)
    for fraction in {"both": (0., .25), "uniform": (0.,), "demo": (.25,)}[args.variant]:
        train_actor(env, model, data, args, fraction)


if __name__ == "__main__":
    main()
