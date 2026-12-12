"""World-model and gradient diagnostics against the real simulator.

  python -m superdex.diagnostics runs/x/checkpoint.pt [--out report.json]

1. accuracy   Open-loop multi-step prediction error on fresh simulator trajectories
              (random-policy and current-policy data), against a stationary baseline,
              including R^2 of the cumulative cube yaw that the task rewards.
2. gradients  For open-loop action sequences A from real start states, compare the
              world-model BPTT gradient of the H-step return with central finite
              differences of the *simulator* return along random directions, and
              test whether a step along the WM gradient raises the simulator return.
3. imagined   Closed-loop actor return in imagination vs the simulator from the same
              starts (detects model exploitation).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from superdex.hand import NUM_JOINTS, HandCube
from superdex.learn import (config_from, Imagination, Policy, apply_overrides, make_actor, make_dynamics,
                            make_representation, make_task)
from superdex.tasks import quat_conj, quat_mul, yaw_delta


def angle(q0, q1):
    rel = quat_mul(q1, quat_conj(q0))
    return 2 * torch.atan2(rel[..., 1:].norm(dim=-1), rel[..., 0].abs())


@torch.no_grad()
def record(env: HandCube, policy, task, steps: int, seed: int):
    """Simulator trajectory (states T+1, actions T, alive mask T+1) from seeded resets."""
    state = env.reset(rng=np.random.default_rng(seed))
    goal = task.eval_goals(env.num_envs)
    prev = torch.zeros(env.num_envs, NUM_JOINTS)
    states, actions, alive = [state], [], [torch.ones(env.num_envs, dtype=torch.bool)]
    for _ in range(steps):
        a = task.command(policy(state, prev, goal), prev)
        state = env.step(a)
        states.append(state)
        actions.append(a)
        alive.append(alive[-1] & (env.lost_error(state) <= 1))
        prev = a
    return torch.stack(states, 1), torch.stack(actions, 1), torch.stack(alive, 1)


@torch.no_grad()
def accuracy(dynamics, rep, states, actions, alive, horizons=(1, 2, 4, 8, 16, 32), stride=8):
    """Open-loop errors from every ``stride``-th start, valid windows only."""
    T = actions.shape[1]
    H = max(h for h in horizons if h <= T)
    starts = list(range(0, T - H + 1, stride))
    s0 = torch.cat([states[:, t] for t in starts])
    a = torch.cat([actions[:, t:t + H] for t in starts])
    truth = torch.cat([states[:, t:t + H + 1] for t in starts])
    ok = torch.cat([alive[:, t:t + H + 1] for t in starts])
    dev = next(dynamics.parameters()).device
    aux, rs = rep.extract_aux_state(s0).to(dev), rep.represent(s0).to(dev)
    ctx = s0.new_zeros((len(s0), 0)).to(dev)
    preds = []
    for k in range(H):
        aux, rs = dynamics(rs, a[:, k].to(dev), aux, ctx)
        preds.append(rep.reconstruct_full_state(aux, rs).cpu())
    out = {}
    real_yaw = torch.zeros(len(s0))
    pred_yaw = torch.zeros(len(s0))
    prev_real, prev_pred = truth[:, 0], truth[:, 0]
    for k in range(1, H + 1):
        p, y = preds[k - 1], truth[:, k]
        real_yaw += yaw_delta(prev_real[:, 3:7], y[:, 3:7])
        pred_yaw += yaw_delta(prev_pred[:, 3:7], p[:, 3:7])
        prev_real, prev_pred = y, p
        if k not in horizons:
            continue
        m = ok[:, k]
        if not m.any():
            out[k] = {"n": 0}
            continue
        ry, py = real_yaw[m], pred_yaw[m]
        moving = ry.abs() >= math.radians(2)
        corr = (torch.corrcoef(torch.stack((py, ry)))[0, 1].item()
                if len(py) > 1 and py.std() > 0 and ry.std() > 0 else None)
        ss = (ry - ry.mean()).square().sum().clamp_min(1e-12)
        out[k] = {
            "pos_mm": 1000 * (p[m, :3] - y[m, :3]).norm(dim=-1).mean().item(),
            "pos_mm_stationary": 1000 * (truth[m, 0, :3] - y[m, :3]).norm(dim=-1).mean().item(),
            "ori_deg": torch.rad2deg(angle(p[m, 3:7], y[m, 3:7])).mean().item(),
            "ori_deg_stationary": torch.rad2deg(angle(truth[m, 0, 3:7], y[m, 3:7])).mean().item(),
            "joint_rmse": (p[m, 7:23] - y[m, 7:23]).square().mean().sqrt().item(),
            "yaw_abs_err_deg": torch.rad2deg((py - ry).abs()).mean().item(),
            "yaw_real_std_deg": torch.rad2deg(ry.std(unbiased=False)).item(),
            "yaw_r2": (1 - (py - ry).square().sum() / ss).item(),
            "yaw_corr": corr,
            "moving_n": int(moving.sum()),
            "moving_yaw_mae": (py-ry)[moving].abs().rad2deg().mean().item() if moving.any() else None,
            "moving_stationary_mae": ry[moving].abs().rad2deg().mean().item() if moving.any() else None,
            "n": int(m.sum()),
        }
    return out


def sim_returns(env: HandCube, task, snapshots, A, goal, prev0):
    """Simulator H-step return (no bootstrap) of open-loop sequences A (B,H,16)."""
    state = env.set_physics(snapshots)
    prev = prev0.clone()
    ret = torch.zeros(len(A))
    alive = torch.ones(len(A))
    for k in range(A.shape[1]):
        applied = task.command(A[:, k], prev)
        nxt = env.step(applied)
        r, done = task.reward(state, nxt, applied, prev, goal, imagined=False)
        ret += alive * r
        alive *= 1 - done
        state, prev = nxt, applied
    return ret


def wm_return(imagination, start, A):
    """Imagined H-step return with the same survival masking as BPTT, no bootstrap."""
    imagination.reset(start)
    ret, survival = 0.0, 1.0
    for k in range(A.shape[1]):
        _, r, p = imagination.step(A[:, k])
        ret = ret + survival * r
        survival = survival * (1 - p)
    return ret


def gradients(cfg, dynamics, rep, actor, horizon=16, starts=16, directions=16, eps=0.1, seed=3):
    """Compare WM-BPTT and simulator finite-difference directional derivatives."""
    n_world = starts * (2 * directions + 1)
    env = HandCube(n_world, cfg.hand, seed=seed)
    task = make_task(cfg, env)
    dev = next(dynamics.parameters()).device
    rng = np.random.default_rng(seed)
    # Diverse real start states: reset, then run the actor (with noise) for a while.
    probe = HandCube(starts, cfg.hand, seed=seed)
    ptask = make_task(cfg, probe)
    policy = Policy("actor", actor, rep, ptask, cfg.device)
    state = probe.reset(rng=rng)
    goal = ptask.eval_goals(starts)
    prev = torch.zeros(starts, NUM_JOINTS)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(int(rng.integers(20, 60))):
        a = policy(state, prev, goal) + 0.3 * torch.randn(starts, NUM_JOINTS, generator=gen)
        a = task.command(a, prev)
        state = probe.step(a)
        prev = a
    snaps = probe.get_physics()
    probe.close()
    # Nominal sequence: the actor's own imagined plan is closed-loop; use its first action
    # plus smooth noise as an open-loop nominal so all comparisons are open-loop.
    with torch.no_grad():
        base = policy(state, prev, goal)
    A0 = base[:, None].repeat(1, horizon, 1) + 0.1 * torch.randn(starts, horizon, NUM_JOINTS, generator=gen)
    # WM gradient.
    imagination = Imagination(dynamics, rep, task, resample_goals=False)
    start = {"state": state.to(dev), "prev_action": prev.to(dev), "goal": goal.to(dev)}
    from tensordict import TensorDict
    start = TensorDict(start, batch_size=[starts])
    dynamics.requires_grad_(False)
    A = A0.clone().to(dev).requires_grad_(True)
    J = wm_return(imagination, start, A)
    g, = torch.autograd.grad(J.sum(), A)
    g = g.cpu()
    # Random unit directions (per start), plus the normalized WM gradient itself.
    D = torch.randn(starts, directions, horizon, NUM_JOINTS, generator=gen)
    D[:, 0] = g
    D = D / D.flatten(2).norm(dim=-1).clamp_min(1e-12)[..., None, None]
    seqs = [A0]
    for k in range(directions):
        seqs += [A0 + eps * D[:, k], A0 - eps * D[:, k]]
    all_A = torch.cat(seqs)  # ((2K+1)*starts, H, 16)
    all_snaps = snaps * (2 * directions + 1)
    all_goal = goal.repeat(2 * directions + 1, 1)
    all_prev = prev.repeat(2 * directions + 1, 1)
    R = sim_returns(env, task, all_snaps, all_A, all_goal, all_prev).view(2 * directions + 1, starts)
    fd = (R[1::2] - R[2::2]).T / (2 * eps)  # (starts, K) simulator directional derivatives
    pred = torch.einsum("bthj,bhj->bt", D, g)  # WM directional derivatives
    corr = [torch.corrcoef(torch.stack((pred[b], fd[b])))[0, 1].item() for b in range(starts)]
    sign = ((pred[:, 1:] * fd[:, 1:]) > 0).float().mean().item()
    env.close()
    # Ascent test along the WM gradient vs random directions at several step sizes.
    env = HandCube(starts * 3, cfg.hand, seed=seed)
    ascent = {}
    for step in (0.1, 0.3, 1.0):
        rand = torch.randn(starts, horizon, NUM_JOINTS, generator=gen)
        rand = rand / rand.flatten(1).norm(dim=-1)[:, None, None]
        gn = g / g.flatten(1).norm(dim=-1).clamp_min(1e-12)[:, None, None]
        seqs = torch.cat([A0, A0 + step * gn, A0 + step * rand])
        R = sim_returns(env, task, snaps * 3, seqs, goal.repeat(3, 1), prev.repeat(3, 1)).view(3, starts)
        ascent[step] = {"wm_dir_gain": (R[1] - R[0]).mean().item(),
                        "wm_dir_improved": (R[1] > R[0]).float().mean().item(),
                        "random_dir_gain": (R[2] - R[0]).mean().item(),
                        "random_dir_improved": (R[2] > R[0]).float().mean().item()}
    env.close()
    return {"horizon": horizon, "eps": eps,
            "corr_median": float(np.nanmedian(corr)), "corr_mean": float(np.nanmean(corr)),
            "sign_agreement_random_dirs": sign,
            "fd_along_wm_grad_mean": fd[:, 0].mean().item(),
            "fd_along_wm_grad_positive": (fd[:, 0] > 0).float().mean().item(),
            "wm_grad_norm": g.flatten(1).norm(dim=-1).mean().item(), "ascent": ascent}


@torch.no_grad()
def imagined_vs_real(cfg, dynamics, rep, actor, horizon=32, n=64, seed=11):
    env = HandCube(n, cfg.hand, seed=seed)
    task = make_task(cfg, env)
    dev = next(dynamics.parameters()).device
    state = env.reset(rng=np.random.default_rng(seed))
    goal = task.eval_goals(n)
    prev = torch.zeros(n, NUM_JOINTS)
    from tensordict import TensorDict
    start = TensorDict({"state": state.to(dev), "prev_action": prev.to(dev), "goal": goal.to(dev)}, [n])
    imagination = Imagination(dynamics, rep, task, resample_goals=False)
    obs = imagination.reset(start)
    actor.eval()
    ret_wm, surv, yaw_wm = torch.zeros(n), torch.ones(n), torch.zeros(n)
    s_prev = state.to(dev)
    for _ in range(horizon):
        a = actor(obs).float()
        obs, r, p = imagination.step(a)
        ret_wm += (surv * r.cpu())
        surv *= 1 - p.cpu()
        yaw_wm += surv * yaw_delta(s_prev[:, 3:7], imagination.state[:, 3:7]).cpu() * goal[:, 0]
        s_prev = imagination.state
    policy = Policy("actor", actor, rep, task, cfg.device)
    ret_sim, alive, yaw_sim = torch.zeros(n), torch.ones(n), torch.zeros(n)
    for _ in range(horizon):
        a = task.command(policy(state, prev, goal), prev)
        nxt = env.step(a)
        r, d = task.reward(state, nxt, a, prev, goal, imagined=False)
        ret_sim += alive * r
        alive *= 1 - d
        yaw_sim += alive * yaw_delta(state[:, 3:7], nxt[:, 3:7]) * goal[:, 0]
        state, prev = nxt, a
    env.close()
    return {"horizon": horizon, "return_wm": ret_wm.mean().item(), "return_sim": ret_sim.mean().item(),
            "signed_yaw_deg_wm": torch.rad2deg(yaw_wm).mean().item(),
            "signed_yaw_deg_sim": torch.rad2deg(yaw_sim).mean().item(),
            "yaw_corr": torch.corrcoef(torch.stack((yaw_wm, yaw_sim)))[0, 1].item(),
            **{f"{k}_signed_yaw_deg_{src}": torch.rad2deg(y[sel]).mean().item()
               for k, sel in (("pos", goal[:, 0] > 0), ("neg", goal[:, 0] < 0))
               for src, y in (("wm", yaw_wm), ("sim", yaw_sim)) if sel.any()}}


def load(path: Path, overrides: dict | None = None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = config_from(ck["config"])
    apply_overrides(cfg, overrides or {})
    cfg.device = "cpu"
    env = HandCube(4, cfg.hand)
    task = make_task(cfg, env)
    rep = make_representation(env, cfg)
    dynamics = make_dynamics(cfg, env, rep)
    dynamics.load_state_dict(ck["dynamics"])
    actor = make_actor(cfg, rep, task)
    actor.load_state_dict(ck["actor"])
    env.close()
    return cfg, rep, dynamics.eval(), actor.eval()


def run_all(cfg, rep, dynamics, actor, seed=0, quick=False) -> dict:
    torch.compiler.set_stance("force_eager")
    report = {}
    env = HandCube(32 if quick else 64, cfg.hand, seed=seed)
    task = make_task(cfg, env)
    for name, policy in (("random", Policy("random", noise_std=0.3, seed=seed)),
                         ("actor_noisy", None)):
        if policy is None:
            base = Policy("actor", actor, rep, task, cfg.device)
            gen = torch.Generator().manual_seed(seed)

            def policy(s, p, g, base=base, gen=gen):
                return base(s, p, g) + 0.1 * torch.randn(p.shape, generator=gen)
        S, A, M = record(env, policy, task, 96, seed + 100)
        report[f"accuracy_{name}"] = accuracy(dynamics, rep, S, A, M)
    env.close()
    for h in ((8, 16) if quick else (4, 8, 16, 32)):
        report[f"gradients_h{h}"] = gradients(cfg, dynamics, rep, actor, horizon=h,
                                              starts=8 if quick else 16, directions=8 if quick else 16)
    report["imagined_vs_real"] = imagined_vs_real(cfg, dynamics, rep, actor)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg, rep, dynamics, actor = load(args.checkpoint)
    report = run_all(cfg, rep, dynamics, actor, quick=args.quick)
    text = json.dumps(report, indent=1, default=float)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
