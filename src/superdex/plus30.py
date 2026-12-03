"""Collect and score the +30-degree benchmark on the calibrated 50 mm scene."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from superdex.manipulation import ACTION_SCALE, CubeManipulation, heading_step, orientation_error, yawed_pose

STEPS = 200
EVAL_SHIFTS = (
    (0., 0., 0.), (.00025, 0., 0.), (-.00025, 0., 0.), (0., .00025, 0.),
    (0., -.00025, 0.), (0., 0., .00025), (0., 0., -.00025), (0., 0., 0.),
)
KNOT_TIMES = (0., .28, .68, 1.2, 2.1, 4.)
# Native MuJoCo search result, replayed successfully in Warp. Joint-target offsets
# in radians and LEAP actuator order. The last target is held until 4 seconds.
WITNESS_OFFSETS = (
    (-0.03310152383555448, -0.1627693081747701, 0.05150319745624703, -0.02156391587301358,
     0.08931401610452608, -0.07777795872167133, -0.05002200015504506, -0.19975840571091524,
     0.061471066998164965, 0.08171413844993486, 0.042368636291445105, 0.051426302933288454,
     0.06419559188158788, -0.10628993189147183, 0.06310178668553096, -0.17461197060290018),
    (0.08728254765274746, -0.16668565917697237, -0.029296864083883087, 0.25976944958939463,
     0.23439110605995045, -0.08599999405979743, -0.06473441360749868, -0.1619697039846954,
     -0.0020006048795500626, -0.14176181071129604, -0.2431022729054112, 0.17725312032965426,
     -0.009239115030908483, -0.11307400235212114, -0.12337023840703612, -0.1310293550342456),
    (-0.004076596337665578, 0.001930150371257884, -0.24568773201041194, 0.29872602580532714,
     -0.07593953935309167, -0.03530260071171887, -0.22183188265811535, -0.09375790528034433,
     0.03344631324316655, 0.13762466584762872, -0.1406246003179049, 0.04690789612223203,
     0.10506087324223383, 0.025805957646432093, 0.1767461778420246, -0.24220610122906372),
    (-0.002828373453094477, 0.1540353168362421, -0.24740439573617434, 0.021428077430076686,
     -0.17108203689450427, 0.005667758004123544, -0.15893974059962573, -0.044020115488473906,
     -0.19526666043694338, 0.2941749292006511, 0.007698653330808974, -0.12630119285042957,
     -0.005154675970403092, -0.27705991343204317, 0.35, -0.041678810204112016),
)


def log(label, fields):
    print(label, json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


def goals(env, count):
    yaw = env.origin.new_full((count,), 1 / 12)
    return TensorDict({
        "yaw": yaw[:, None],
        "reorient": yawed_pose(env.origin[3:7], yaw * (2 * np.pi)),
        "task_id": torch.zeros(count, device=env.device, dtype=torch.long),
    }, batch_size=(count,))


def start_turn(env, shifts):
    if abs(env.dt - .02) > 1e-8 or env.hold_steps != 50:
        raise ValueError("Expected a 20 ms control step and a one-second initial hold")
    pose = env._reset_pos.repeat(env.num_envs, 1)
    address = env._cube_pose.start
    pose[:, address:address + 3] += env.origin.new_tensor(shifts)
    state = env.reset(pose=pose)
    zero = state.new_zeros((env.num_envs, 16))
    stable = torch.ones_like(env.ids, dtype=torch.bool)
    for _ in range(env.hold_steps):
        state = env.step(zero)
        stable &= env.start_stable(state)
    return state, zero, stable


class TurnScore:
    def __init__(self, env, state, stable):
        self.env = env
        self.target = goals(env, env.num_envs)["reorient"]
        self.alive = stable.clone()
        self.yaw = state.new_zeros(env.num_envs)
        self.hold = torch.zeros_like(env.ids)
        self.longest = self.hold.clone()
        self.reached = torch.zeros_like(stable)
        self.anchor = state[:, :3]

    def update(self, state, following, tips):
        dropped = self.alive & (self.env.drop_error(following) > 1)
        self.alive = self.alive & ~dropped
        self.yaw += torch.where(self.alive, torch.rad2deg(heading_step(state, following)), 0.)
        error = torch.rad2deg(orientation_error(following[:, 3:7], self.target))
        reached = self.alive & ((self.yaw - 30).abs() <= 8) & (error <= 8) & (tips >= 2)
        self.reached |= reached
        position = following[:, :3]
        restart = (self.hold == 0) | ((position - self.anchor).norm(dim=-1) > .002)
        self.anchor = torch.where(restart[:, None], position, self.anchor)
        settled = reached & self.env.cube_still(following)
        self.hold = torch.where(settled, torch.where(restart, 1, self.hold + 1), 0)
        self.longest = torch.maximum(self.longest, self.hold)
        return dropped

    def success(self):
        return self.hold >= self.env.hold_steps


def commands_and_shifts(witness, worlds, seed):
    rng = np.random.default_rng(seed)
    per = worlds // 4
    independent = .05 * rng.standard_normal((STEPS, per, 16), dtype=np.float32)
    correlated = independent.copy()
    for step in range(1, STEPS):
        correlated[step] = .75 * correlated[step - 1] + np.sqrt(1 - .75**2) * independent[step]
    grid = .02 * np.arange(1, STEPS + 1)
    basis = np.stack([np.interp(grid, KNOT_TIMES, row) for row in np.eye(len(KNOT_TIMES))], axis=1)
    perturb = rng.normal(0., .10, (len(KNOT_TIMES), 2 * per, 16))
    perturb[0] = 0.
    perturb[-1] = perturb[-2]
    perturb[:, :3] = 0.
    guided = witness[:, None, :] + np.einsum("tk,kna->tna", basis, perturb)
    shift = rng.uniform(-.00004, .00004, (per, 3))
    shift[np.arange(per) % 3 == 1, 0] -= .00025
    shift[np.arange(per) % 3 == 2, 2] -= .00025
    shift[:3] = np.asarray(EVAL_SHIFTS)[[0, 2, 6]]
    groups = np.repeat([0, 1, 2], [per, per, 2 * per])
    return np.concatenate([independent, correlated, guided], axis=1), np.tile(shift, (4, 1)), groups


@torch.no_grad()
def collect(env, witness, seed):
    commands, shifts, groups = commands_and_shifts(witness, env.num_envs, seed)
    commands = env.bound_action(env.origin.new_tensor(commands))
    state, zero, stable = start_turn(env, shifts)
    score = TurnScore(env, state, stable)
    previous = zero
    tips = env.fingertip_contacts()
    rows = []
    for step, command in enumerate(commands, 1):
        valid = score.alive
        action = torch.where(valid[:, None], command, zero)
        following = env.step(action)
        next_tips = env.fingertip_contacts()
        terminated = score.update(state, following, next_tips)
        truncated = score.alive & (step == STEPS)
        rows.append((state, action, following, previous, tips, next_tips, valid, terminated, truncated))
        state, previous, tips = following, action, next_tips

    keys = ("state", "action", "next_state", "prev_action", "tip_count",
            "next_tip_count", "valid", "terminated", "truncated")
    arrays = {key: torch.stack(values, 1).cpu().numpy()
              for key, values in zip(keys, zip(*rows), strict=True)}
    arrays.update(group=groups, seed=seed, shift_m=shifts, start_stable=stable.cpu().numpy(),
                  success=score.success().cpu().numpy(), final_hold_s=score.hold.cpu().numpy() * env.dt,
                  longest_hold_s=score.longest.cpu().numpy() * env.dt)
    reached = score.reached.cpu().numpy()
    report = {"seed": seed}
    for group, label in enumerate(("independent", "correlated", "motion_seeded")):
        mask = groups == group
        report[label] = dict(attempted=int(mask.sum()), stable_starts=int(arrays["start_stable"][mask].sum()),
                             transitions=int(arrays["valid"][mask].sum()), drops=int(arrays["terminated"][mask].sum()),
                             reached_supported=int(reached[mask].sum()), successes=int(arrays["success"][mask].sum()))
    return arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for the recorded splits")
    parser.add_argument("--trace", type=Path, help="Override the bundled witness with a saved feasibility trace")
    parser.add_argument("--witness-slot", type=int, default=2)
    parser.add_argument("--envs", type=int, default=512)
    args = parser.parse_args()
    if args.envs < 12 or args.envs % 4:
        parser.error("--envs must be a multiple of four and at least 12")
    if args.trace is None:
        offsets = np.vstack([np.zeros(16), WITNESS_OFFSETS, WITNESS_OFFSETS[-1]])
        times = .02 * np.arange(1, STEPS + 1)
        witness = np.stack([np.interp(times, KNOT_TIMES, joint) for joint in offsets.T], axis=1) / ACTION_SCALE
        witness = witness.astype(np.float32)
    else:
        with np.load(args.trace, allow_pickle=False) as trace:
            witness = trace["action"][:, args.witness_slot]
    if witness.shape != (STEPS, 16) or not np.isfinite(witness).all():
        parser.error("Expected a finite 200-step witness with 16 actions at each step")
    args.out.mkdir(parents=True, exist_ok=False)
    env = CubeManipulation(args.envs, "cuda:0", cube_mm=50, yaw_reward="quarter")
    for name, seed in (("train", 71), ("heldout", 113)):
        arrays, report = collect(env, witness, seed)
        with (args.out / f"{name}-{seed}.npz").open("xb") as stream:
            np.savez(stream, **arrays)
        log("collection", report)


if __name__ == "__main__":
    main()
