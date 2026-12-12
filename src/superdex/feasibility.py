"""Task feasibility without any learned model: CEM over open-loop periodic finger gaits.

  python -m superdex.feasibility --direction 1 --out runs/feasibility-pos.json

a_j(t) = b_j + A_j sin(2 pi f t + phi_j), searched directly in the simulator.
Objective: commanded signed cube yaw over the episode, minus a large penalty if the
cube is lost. The best gait is then re-evaluated on held-out resets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from superdex.hand import NUM_JOINTS, HandCfg, HandCube
from superdex.tasks import yaw_delta

DIM = 3 * NUM_JOINTS + 1


def decode(theta: np.ndarray):
    b = np.tanh(theta[:, :NUM_JOINTS]) * 1.0
    amp = np.abs(np.tanh(theta[:, NUM_JOINTS:2 * NUM_JOINTS])) * 1.0
    phase = theta[:, 2 * NUM_JOINTS:3 * NUM_JOINTS]
    freq = 0.5 + 2.5 / (1 + np.exp(-theta[:, -1]))
    return b, amp, phase, freq


@torch.no_grad()
def rollout(env: HandCube, theta: np.ndarray, reps: int, seed: int, steps: int, direction: float):
    """Signed yaw (deg) and loss for each candidate on ``reps`` seeded resets."""
    n = len(theta)
    b, amp, phase, freq = (np.repeat(x, reps, axis=0) for x in decode(theta))
    state = env.reset(rng=np.random.default_rng(seed))
    yaw = torch.zeros(n * reps)
    alive = torch.ones(n * reps, dtype=torch.bool)
    for k in range(steps):
        t = k * env.dt
        ramp = min(1.0, t / 0.3)
        a = b * ramp + ramp * amp * np.sin(2 * np.pi * freq[:, None] * t + phase)
        nxt = env.step(torch.as_tensor(a, dtype=torch.float32))
        alive &= env.lost_error(nxt) <= 1
        yaw += torch.where(alive, yaw_delta(state[:, 3:7], nxt[:, 3:7]), 0.0)
        state = nxt
    yaw = torch.rad2deg(yaw * direction).view(n, reps)
    alive = alive.view(n, reps)
    return yaw, alive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direction", type=float, default=1.0)
    p.add_argument("--pop", type=int, default=256)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    cfg = HandCfg()
    env = HandCube(args.pop * args.reps, cfg, seed=args.seed)
    steps = round(args.seconds / env.dt)
    rng = np.random.default_rng(args.seed)
    mu, sigma = np.zeros(DIM), np.full(DIM, 1.0)
    elite_n = max(4, args.pop // 10)
    history = []
    for it in range(args.iters):
        theta = mu + sigma * rng.standard_normal((args.pop, DIM))
        theta[0] = mu
        yaw, alive = rollout(env, theta, args.reps, args.seed + it, steps, args.direction)
        score = (yaw.clamp(max=360) - 200 * (~alive).float()).mean(1).numpy()
        elite = theta[np.argsort(score)[-elite_n:]]
        mu, sigma = elite.mean(0), 0.8 * sigma + 0.2 * (elite.std(0) + 0.05)
        history.append({"iter": it, "best": float(score.max()), "mean_elite": float(np.sort(score)[-elite_n:].mean()),
                        "mu_score": float(score[0])})
        print(json.dumps(history[-1]), flush=True)
    env.close()
    test = HandCube(64, cfg, seed=args.seed + 1000)
    yaw, alive = rollout(test, mu[None].repeat(1, 0), 64, 999, steps, args.direction)
    result = {"direction": args.direction, "seconds": args.seconds,
              "heldout_signed_yaw_deg_mean": yaw.mean().item(), "heldout_signed_yaw_deg_median": yaw.median().item(),
              "heldout_success_90": ((yaw >= 90) & alive).float().mean().item(),
              "heldout_lost_rate": (~alive).float().mean().item(), "history": history, "theta": mu.tolist()}
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "theta")}))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
