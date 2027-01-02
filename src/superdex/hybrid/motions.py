"""Search and evaluate bounded servo commands. No object forces or state playback."""

import json

import numpy as np
import torch

from .objects import ROOT
from .skills import GOAL, metrics, reward, score


def primitive(env, T):
    """Interpolate calibrated finger target offsets and then keep the grip."""
    path = ROOT / f"{env.name}_motion.json"
    row = json.loads(path.read_text())
    key = [0, *row["steps"]]
    delta = np.vstack([np.zeros(16), row["delta"]])
    times = np.arange(1, T + 1)
    return env.tensor(np.stack([np.interp(times, key, joint) for joint in delta.T], 1))


def proposal(env, task, T, g, round_id, best):
    n, device = env.n, env.device
    t = torch.arange(T, device=device).float()[None, :]

    def rand(*shape):
        return torch.randn(n, *shape, generator=g, device=device)

    delta = torch.zeros(n, T, 20, device=device)
    if env.finger_flip:
        # Launch, release, then return to the receiving grasp. The wrist does
        # not exist in this model. Preserve the calibrated command in slot 0.
        delta[:, :2, :16] = env.pulses + 0.004 * rand(2, 16)
        delta[0, :2, :16] = env.pulses
    elif task == "cube_flip":
        params = env.tensor([0.119526548, -0.23808229, 2, 6]) + rand(4) * env.tensor(
            [0.025, 0.2, 1.0, 1.0]
        )
        params[0] = env.tensor([0.119526548, -0.23808229, 2, 6])
        # Second proposal from a 32-world Warp CPU search (seed 42, row 19).
        # Rerank in the live backend. Small timing differences affect release.
        if env.use_warp and n >= 3 and round_id == 0:
            params[1] = env.tensor(
                [
                    0.1339016705751419,
                    -0.36642712354660034,
                    -0.20639848709106445,
                    5.249197006225586,
                ]
            )
        h, a, delay, length = params[:, :, None].unbind(1)
        length = length.clamp(4, 8)
        delta[:, :, 18] = h * ((t - 7 + length) / length).clamp(
            0, 1
        ).square() - 0.07 * ((t - 10) / 14).clamp(0, 1)
        delta[:, :, 19] = (
            a * ((t - 6 + delay) / 2).clamp(0, 1) * ((17 - t) / 7).clamp(0, 1)
        )
    elif (env.name, task) in {
        ("pen", "pen_spin"),
        ("coin", "coin_roll"),
        ("screwdriver", "screwdriver_turn"),
    }:
        motion = primitive(env, T)
        delta[:, :, :16] = motion + rand(1, 16) * 0.004
        delta[0, :, :16] = motion
    else:
        period = 32 + (rand(1) * 9).clamp(-16, 16)
        phase = rand(1, 4) * 1.5
        osc = torch.sin(6.283 * t[:, :, None] / period[..., None] + phase)
        amp = rand(1, 4, 4) * 0.08
        delta[:, :, :16] = (osc[..., None] * amp).flatten(2) * (t / 6).clamp_max(1)[
            ..., None
        ]
    if env.name == "ball" and best is None:
        from .grasps import shift_ball

        offset = env.tensor(shift_ball(env.model, GOAL[task]))
        delta[0, :, :16] = (t.T / 27).clamp_max(1) * offset
    if best is not None:
        noise = rand(20, 10)
        noise = torch.nn.functional.interpolate(noise, size=T, mode="linear").transpose(
            1, 2
        )
        scale = env.tensor([0.022] * 16 + [0.002, 0.002, 0.003, 0.035]) / round_id**0.5
        if env.finger_flip:
            noise[:, :2] *= 0.08
        count = max(n // 2, 1)
        delta[:count] = best + noise[:count] * scale
        delta[0] = best
    delta[-1] = 0
    return delta


@torch.no_grad()
def collect(
    env,
    task,
    T,
    seed,
    *,
    commands=None,
    policy=None,
    explore=False,
    nominal=False,
    level=1.0,
):
    g = torch.Generator(device=env.device).manual_seed(seed + 124)
    s, c, base, valid = env.reset(seed, nominal)
    stable = valid
    numerical_failure = torch.zeros_like(valid)
    prev = older = base
    origin = s
    noise = torch.zeros_like(base)
    scale = env.tensor([0.0, 0.012, 0.045, 0.1])[
        torch.arange(env.n, device=env.device) % 4, None
    ] * env.tensor([1] * 16 + [0.035, 0.035, 0.06, 0.5])
    phase = torch.zeros(env.n, device=env.device, dtype=torch.long)
    total = torch.zeros_like(phase, dtype=torch.float32)
    rows = {"s": [s], "c": [c]}
    if policy is not None:
        policy.activate()
        policy.actor.eval()
    for i in range(T):
        if commands is None:
            raw = policy.actor(
                policy.obs(s, c, base, prev, older, phase, origin, total, level)
            )
            a = policy.combine(raw, base, prev, older, phase, s)
        else:
            a = base + commands[:, i]
        if explore:
            noise = (
                0.88 * noise
                + 0.475
                * torch.randn(base.shape, generator=g, device=env.device)
                * scale
            )
            a = a + noise
        a = env.bound(a, prev, older)
        finite_action = torch.isfinite(a).all(-1)
        a = torch.where((valid & finite_action)[:, None], a, base)
        n, nc, touch = env.step(a)
        finite_step = finite_action & torch.isfinite(n).all(-1)
        numerical_failure = numerical_failure | (valid & ~finite_step)
        valid = valid & finite_step
        if env.finger_flip:
            rows.setdefault("palm", []).append(env.palm_touch)
            rows.setdefault("min_tips", []).append(env.min_tips)
        # Preserve the measured terminal transition. Discard all later samples.
        n = torch.where(valid[:, None], n, s)
        nc = torch.where(valid[:, None], nc, c)
        r, done, dp = reward(
            task,
            s,
            n,
            origin,
            nc,
            a,
            prev,
            phase / T,
            total,
            GOAL[task] * level,
            False,
            finger_only=env.finger_flip,
        )
        finite_reward = torch.isfinite(r) & torch.isfinite(total + dp)
        numerical_failure = numerical_failure | (valid & ~finite_reward)
        valid = valid & finite_reward
        n = torch.where(valid[:, None], n, s)
        nc = torch.where(valid[:, None], nc, c)
        dp = torch.where(valid, dp, 0)
        for k, v in dict(
            a=a,
            s=n,
            c=nc,
            touch=touch,
            valid=valid,
            done=done.bool() & valid,
            reward=torch.where(valid, r, 0),
            progress_start=total,
        ).items():
            rows.setdefault(k, []).append(v)
        older, prev, s, c, valid, phase, total = (
            prev,
            a,
            n,
            nc,
            valid & ~done.bool(),
            phase + 1,
            total + dp,
        )
    ep = {k: torch.stack(v, 1) for k, v in rows.items()}
    if not torch.isfinite(ep["s"]).all():
        raise FloatingPointError(f"Invalid simulator state for {task}")
    ep["base"] = base
    ep.update(score(task, ep, finger_only=env.finger_flip))
    ep["stable"] = stable
    ep["numerical_failure"] = numerical_failure
    return ep


def generate(env, task, cfg, log):
    best = None
    optimum = -float("inf")
    demos = []
    seed = cfg.seed
    g = torch.Generator(device=env.device).manual_seed(seed)
    for i in range(cfg.search):
        delta = proposal(env, task, cfg.steps, g, i, best)
        ep = collect(env, task, cfg.steps, seed + i, commands=delta, nominal=True)
        for j in ep["success"].nonzero().flatten()[:8].tolist():
            if not any(torch.equal(d["a"], ep["a"][j]) for d in demos):
                demos.append({key: value[j].clone() for key, value in ep.items()})
        rank = (
            100 * ep["success"].float()
            + ep["hold"] * 3
            + ep["reached"].float()
            + ep["reward"].sum(1)
            - 3 * ep["drop"].float()
        )
        rank -= ((ep["progress"] / GOAL[task]) - 1).abs().clamp_max(2)
        rank[~ep["stable"] | ep["numerical_failure"]] = -torch.inf
        k = int(rank.argmax())
        if float(rank[k]) > optimum:
            optimum = float(rank[k])
            # Reproduce the original input to bound() even for clipped commands.
            best = delta[k].clone()
            ref = dict(
                delta=best,
                state=ep["s"][k],
                success=bool(ep["success"][k]),
                base=ep["base"][k],
                task=task,
                object=env.obj,
                context=env.context,
                seed=seed,
                round=i,
                grasp=k % len(env.poses),
                backend="warp" if env.use_warp else "native",
            )
        log(
            "search",
            task=task,
            round=i,
            best_score=optimum if best is not None else None,
            **metrics(ep),
        )
    if best is None:
        raise RuntimeError(f"No stable {task} starts on this backend")
    log("reference", task=task, strict_witness=ref["success"], round=ref["round"])
    if demos:
        ref["demonstrations"] = {
            k: torch.stack([d[k] for d in demos]) for k in demos[0]
        }
    log("demonstrations", task=task, retained=len(demos))
    return ref
