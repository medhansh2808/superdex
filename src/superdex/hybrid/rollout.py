"""Synchronous physical episodes and action-matched model evaluation."""

import time

import numpy as np
import torch

from superdex.manipulation import orientation_error
from superdex.plus30 import STEPS, start_turn

from .reference import train_shifts
from .scene import Score


def clock(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def shifts(n, seed, training):
    delta = np.random.default_rng(seed).uniform(-0.00004, 0.00004, (n, 3))
    if training:
        delta[:3] = 0
    return train_shifts(n) + delta


def signs(cfg, n):
    d = torch.full((n,), float(cfg.direction), device=cfg.device)
    if cfg.task == "reorient":
        d[1::2] *= -1
    return d


@torch.no_grad()
def collect(c, env, seed, *, train=False, script=False):
    cfg = c.cfg
    c.actor.eval()
    begin = clock(cfg.device)
    b = env.num_envs
    s, prev, stable = start_turn(env, shifts(b, seed, train))
    d = signs(cfg, b)
    score = Score(env, s, stable, cfg.task, d)
    dev = s.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eps = torch.randn(STEPS, b, 16, generator=gen, device=dev)
    scale = s.new_tensor([0.0, 0.012, 0.04, 0.12])[env.ids % 4, None]
    scale[:3] = 0
    noise = torch.zeros_like(prev)
    phase = torch.arange(STEPS, device=dev)[:, None].expand(-1, b)
    state = s.new_empty(b, STEPS + 1, 45)
    actions = s.new_empty(b, STEPS, 16)
    valid = stable.new_empty(b, STEPS)
    drop = torch.empty_like(valid)
    yaw = s.new_zeros(b, STEPS + 1)
    tips = torch.empty(b, STEPS + 1, device=dev, dtype=torch.int16)
    state[:, 0] = s
    tips[:, 0] = env.fingertip_contacts()
    for i, t in enumerate(phase.unbind()):
        valid[:, i] = score.alive
        if script or cfg.variant in ("B", "C"):
            a = c.commands[c.index(t)]
        else:
            a = c.compose(c.actor(c.observe(s, prev, t, d, yaw[:, i])).float(), t)
        if train:
            noise = 0.8 * noise + 0.6 * eps[i]
            a = env.bound_action(a + scale * noise)
        a = torch.where(valid[:, i, None], a, 0.0)
        n = env.step(a)
        hits = env.fingertip_contacts()
        drop[:, i] = score.update(s, n, hits)
        actions[:, i] = a
        state[:, i + 1] = n
        tips[:, i + 1] = hits
        yaw[:, i + 1] = score.yaw.deg2rad()
        s, prev = n, a
    seconds = clock(cfg.device) - begin
    if not (torch.isfinite(state).all() and torch.isfinite(actions).all()):
        raise FloatingPointError("Non-finite simulator trajectory")
    success = score.success()
    trunc = torch.zeros_like(drop)
    trunc[:, -1] = score.alive
    ep = {
        "truncated": trunc,
        "state": state,
        "action": actions,
        "valid": valid,
        "drop": drop,
        "tips": tips,
        "direction": d,
        "yaw": yaw,
        "success": success,
    }
    row, col = valid.nonzero(as_tuple=True)
    if not len(row):
        raise RuntimeError("No stable initial grasps")
    a = actions[row, col]
    prev = actions[row, (col - 1).clamp_min(0)] * (col > 0)[:, None]
    rewards, _ = c.reward(
        state[row, col], state[row, col + 1], a, prev, col, d[row], False
    )
    ep["reward"] = torch.zeros_like(valid, dtype=rewards.dtype)
    ep["reward"][row, col] = rewards
    ref_idx = c.index(col)
    following = state[row, col + 1]
    final = state[env.ids, valid.long().sum(1)]
    mean = lambda x: float(x.float().mean())
    metrics = {
        "seconds": seconds,
        "steps_per_s": 250 * b / seconds,
        "worlds": b,
        "stable": mean(stable),
        "valid": len(row),
        "success": mean(success),
        "successes": int(success.sum()),
        "arrived": mean(score.reached),
        "hold_s": mean(score.hold) * env.dt,
        "drop": mean(drop.any(1)),
        "grasp_s": len(row) * env.dt / b,
        "signed_deg": mean(score.yaw * d),
        "yaw_deg": mean(score.yaw),
        "survivor_deg": mean((score.yaw * d)[score.alive])
        if score.alive.any()
        else None,
        "supported_rate": mean(tips[row, col + 1] >= 2),
        "orientation_deg": mean(
            orientation_error(final[:, 3:7], score.target).rad2deg()
        ),
        "drift_mm": 1000 * mean((final[:, :3] - env.origin[:3]).norm(dim=1)),
        "simulator_return": float(rewards.sum() / b),
        "command_rms": float(a.square().mean().sqrt()),
        "saturation": mean((a <= env._min_action) | (a >= env._max_action)),
        "tip_error_mm": 1000
        * mean((c.tips(following[:, 7:23]) - c.tips(c.desired[ref_idx])).norm(dim=-1)),
        "residual_rms": float((a - c.commands[ref_idx]).square().mean().sqrt())
        if c.residual
        else None,
        "weak_support": mean(tips[row, col + 1] < 2),
    }
    return ep, metrics


@torch.no_grad()
def model_errors(c, ep):
    # Deterministically spread starts over all valid full-length windows.
    h = max(8, c.cfg.horizon)
    ids = ep["valid"][:, h - 1 :].nonzero()
    r, t = ids[:: max(1, len(ids) // 512)].unbind(-1)
    if not len(t):
        raise RuntimeError("No complete validation windows")
    base = s = ep["state"][r, t]
    a = ep["action"]
    prev = a[r, (t - 1).clamp_min(0)] * (t > 0)[:, None]
    real = imag = 0.0
    survival = 1.0
    output = {}
    changed = torch.zeros_like(t, dtype=torch.bool)
    for i in range(h):
        j = t + i
        u = a[r, j]
        n = c.predict(s, u)
        actual = ep["state"][r, j + 1]
        changed |= ep["tips"][r, j] != ep["tips"][r, j + 1]
        if i < c.cfg.horizon:
            val, p = c.reward(s, n, u, prev, j, ep["direction"][r], True)
            real = (
                real
                + 0.97**i
                * c.reward(
                    ep["state"][r, j], actual, u, prev, j, ep["direction"][r], False
                )[0]
            )
            imag = imag + 0.97**i * survival * val
            survival = survival * (1 - p)
        if i + 1 in (1, 4, 8, h):

            def errors(x, actual=actual):
                return (
                    (x[:, :3] - actual[:, :3]).norm(dim=1) * 1000,
                    orientation_error(x[:, 3:7], actual[:, 3:7]).rad2deg(),
                )

            mm, deg = errors(n)
            m0, d0 = errors(base)
            output[str(i + 1)] = {
                "mm": float(mm.mean()),
                "deg": float(deg.mean()),
                "angular_rad_s": float(
                    (n[:, 26:29] - actual[:, 26:29]).norm(dim=1).mean()
                ),
                "stationary_mm": float(m0.mean()),
                "stationary_deg": float(d0.mean()),
                "contact_changes": int(changed.sum()),
                "contact_deg": float(deg[changed].mean()) if changed.any() else None,
            }
        s, prev = n, u
    return {
        "errors": output,
        "imagined_short": float(imag.mean()),
        "physical_short": float(real.mean()),
        "return_mae": float((real - imag).abs().mean()),
    }


def alignment(c, env, seed):
    """Central directional differences on paired resets. One perturbation per world."""
    cfg = c.cfg
    h = cfg.horizon
    b = env.num_envs
    resets = shifts(b, seed, False)
    s, prev, ok = start_turn(env, resets)
    d = signs(cfg, b)
    u = (
        c.commands[:h, None].expand(-1, b, -1)
        if cfg.variant != "A"
        else s.new_zeros(h, b, 16)
    )
    noise = torch.randn(
        u.shape,
        device=s.device,
        generator=torch.Generator(device=s.device).manual_seed(seed),
    )
    v = noise / noise.flatten(2).norm(dim=-1, keepdim=True)

    def run(s, prev, commands, physics):
        value = 0.0
        survival = 1.0
        for i, cmd in enumerate(commands.unbind()):
            a = env.bound_action(cmd)
            n = env.step(a) if physics else c.predict(s, a)
            rew, p = c.reward(
                s, n, a, prev, torch.full_like(env.ids, i), d, not physics
            )
            value = value + 0.97**i * rew * survival
            survival = survival * (1 - p)
            s, prev = n, a
        return value

    alpha = s.new_zeros(b, requires_grad=True)
    model = torch.autograd.grad(
        run(s, prev, u + alpha[None, :, None] * v, False).sum(), alpha
    )[0]
    with torch.no_grad():

        def physical(sign):
            x, p, stable = start_turn(env, resets)
            ok.logical_and_(stable & torch.isclose(x, s, atol=2e-5, rtol=1e-4).all(1))
            return run(x, p, u + sign * 0.02 * v, True)

        sim = (physical(1) - physical(-1)) / 0.04
        valid = ok & (sim.abs() > 1e-6)
        return {
            "usable": int(valid.sum()),
            "model_norm": float(model.norm()),
            "sim_norm": float(sim.norm()),
            "agreement": float(((sim * model)[valid] > 0).float().mean())
            if valid.any()
            else None,
        }
