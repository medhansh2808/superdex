"""Metrics use measured contact history. Rewards also accept predicted probabilities."""

import math

import torch

from superdex.tasks import quat_conj, quat_mul, rotation_6d

TASKS = dict(
    cube_flip="cube",
    pen_spin="pen",
    coin_roll="coin",
    ball_balance="ball",
    screwdriver_turn="screwdriver",
)
GOAL = dict(
    cube_flip=math.tau,
    pen_spin=math.tau,
    coin_roll=math.pi,
    ball_balance=0.014,
    screwdriver_turn=math.pi / 2,
)


def axis(s):
    r = rotation_6d(s[..., 3:7])
    return torch.linalg.cross(r[..., :3], r[..., 3:])


def increment(s, n):
    q = quat_mul(n[..., 3:7], quat_conj(s[..., 3:7]))
    v = q[..., 1:] * torch.where(q[..., :1] < 0, -1.0, 1.0)
    mag = v.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    return v * (2 * torch.atan2(mag, q[..., :1].abs()) / mag)


def gap(task, s, x):
    if task == "cube_flip":
        d = s[..., :3] - x[..., :3] - s[..., 45:48] + x[..., 45:48]
        return torch.maximum(d[..., :2].norm(dim=-1) / 0.17, -d[..., 2] / 0.09)
    return (s[..., :3] - x[..., :3]).norm(dim=-1) / 0.095


def tool_error(s, x):
    return (s[..., :3] - x[..., :3] + 0.12 * (axis(s) - axis(x))).norm(dim=-1)


def progress(task, s, n, x):
    if task == "ball_balance":
        return n[..., 0] - s[..., 0]
    delta = increment(s, n)
    if task == "cube_flip":
        return delta[..., :2].norm(dim=-1)
    if task == "pen_spin":
        a, b = axis(s)[..., :2], axis(n)[..., :2]
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return torch.atan2(cross, (a * b).sum(-1).clamp_min(1e-5))
    return (delta * axis(s)).sum(-1)


def reward(
    task, s, n, x, c, a, prev, phase, total, goal, imagined, *, finger_only=False
):
    g = gap(task, n, x)
    done = ((g - 1) * 35).sigmoid() if imagined else (g > 1).float()
    supported = 1 - (1 - c).prod(-1)
    quiet = torch.exp(
        -n[..., 23:26].norm(dim=-1) * 10 - n[..., 26:29].norm(dim=-1) * 0.3
    )
    step = progress(task, s, n, x)
    if task == "cube_flip":
        flying = (phase >= 0.08) & (phase < 0.37)
        rise = n[..., 2] - x[..., 2] - n[..., 47]
        # A stationary cup used to earn the catch reward throughout the episode.
        step = step * (1 - supported) * torch.sigmoid((rise - 0.035) * 90)
        earned = torch.sigmoid((total + step - 5.9) * 4)
        if finger_only:
            # Flight starts immediately. Credit reception only with two or
            # more predicted fingertips, using the independent Bernoulli model.
            flying = (phase < 0.37) & (total < 5.9)
            zero, one = torch.ones_like(g), torch.zeros_like(g)
            for tip in c[..., :4].unbind(-1):
                zero, one = zero * (1 - tip), one * (1 - tip) + zero * tip
            supported = (1 - zero - one).clamp(0, 1)
        catch = earned * supported * (0.6 + 1.8 * quiet + torch.exp(-g * 4))
        score = torch.where(
            flying,
            step.clamp_max(0.8) * 3 + (1 - supported) * torch.tanh(rise * 10),
            catch,
        )
    elif task == "ball_balance":
        delta = n[..., :3] - x[..., :3]
        err = torch.cat([delta[..., :1] - goal, delta[..., 1:]], -1).norm(dim=-1)
        score = (
            (1 - c[..., 4])
            * (1 - (1 - c[..., :4]).prod(-1))
            * (quiet + 2 * torch.exp(-err * 100))
        )
    else:
        error = goal - total
        gain = error.abs() - (error - step).abs()
        score = supported * (
            0.4
            + gain.clamp(-0.25, 0.25) * 7
            + torch.exp(-2 * (error - step).abs()) * quiet
        )
        if task == "screwdriver_turn":
            score = score - 0.6 * torch.tanh(tool_error(n, x) * 35)
        elif task == "coin_roll":
            score = score + 0.25 * c[..., 1:3].amax(-1)
    r = 0.02 * (score - 0.5 * g.clamp_max(2) - 0.3 * (a - prev).square().sum(-1))
    return r * (1 - done) - done, done, step


def score(task, ep, *, finger_only=False):
    """Require a valid start and uninterrupted end hold. Never join two flights."""
    s, c = ep["s"], ep["c"][:, 1:]
    x = s[:, :1]
    n = s[:, 1:]
    d = increment(s[:, :-1], n)
    quiet = (n[..., 23:26].norm(dim=-1) < 0.045) & (n[..., 26:29].norm(dim=-1) < 0.8)
    support = c.any(-1)
    p = progress(task, s[:, :-1], n, x).cumsum(1)
    goal = GOAL[task]
    if task == "cube_flip":
        air = ~ep["touch"].any(-1)
        idx = torch.arange(1, air.shape[1] + 1, device=s.device)
        last = (~air * idx).cummax(1).values
        vec = d[..., :2].cumsum(1)
        history = torch.cat([torch.zeros_like(vec[:, :1]), vec], 1)
        rotation = (vec - history.gather(1, last[..., None].expand_as(vec))).norm(
            dim=-1
        )
        above = n[..., 2] - x[..., 2] > 0.08
        flight = (idx - last >= 5) & above
        p = (rotation * flight).cummax(1).values
        target = p >= goal
        support = support & (gap(task, n, x) < 0.6)
        if finger_only:
            # The object must leave the fingers and return without a palm
            # bounce. Check support over all 2 ms steps of each final interval.
            initial = ep["c"][:, 0, :4].sum(-1) >= 2
            support = (
                support
                & initial[:, None]
                & ~ep["palm"].any(1, keepdim=True)
                & (ep["min_tips"] >= 2)
                & (c[..., :4].sum(-1) >= 2)
            )
    elif task == "ball_balance":
        support = c[..., :4].any(-1) & ~c[..., 4].bool()
        delta = n[..., :3] - x[..., :3]
        target = ((p - goal).square() + delta[..., 1:].square().sum(-1)) < 0.006**2
    else:
        target = (p - goal).abs() < math.radians(15)
        if task in ("coin_roll", "pen_spin"):
            # At least one new finger actually joins the grasp.
            new = (c[..., :4] > ep["c"][:, :1, :4]).any(-1)
            target = target & (new.cumsum(1) > 0)
        if task == "pen_spin":
            # Exclude vertical singularities, tumbling and spins after losing the grip.
            horizontal = axis(n)[..., 2].abs() < 0.75
            target = (
                target
                & ((~horizontal).cumsum(1) == 0)
                & (
                    support.long().cumsum(1)
                    >= 0.8 * torch.arange(1, n.shape[1] + 1, device=n.device)
                )
            )
        if task == "screwdriver_turn":
            target = (
                target
                & (tool_error(n, x) < 0.02)
                & ((axis(x) * axis(n)).sum(-1) > 0.96)
            )
    alive = ep["valid"] & ~ep["done"]
    hold = (target & support & quiet & alive).flip(1).long().cumprod(1).sum(1)
    length = ep["valid"].sum(1)
    end = (length - 1).clamp_min(0)
    val = p.gather(1, end[:, None]).squeeze(1)
    return dict(
        success=(hold >= (25 if task == "ball_balance" else 15)),
        hold=hold * 0.02,
        progress=val,
        reached=(target & support & alive).any(1),
        drop=ep["done"].any(1),
        length=length,
        stable=ep["valid"][:, 0],
    )


def metrics(ep):
    mask = ep["stable"]

    def avg(x):
        return (x.float() * mask).sum() / mask.sum().clamp_min(1)

    return {
        k: float(avg(ep[k])) for k in ("success", "hold", "drop", "reached", "progress")
    } | dict(
        valid_starts=int(mask.sum()),
        simulator_return=float(avg(ep["reward"].sum(1))),
        duration=float(avg(ep["length"] * 0.02)),
        attempts=len(mask),
        numerical_failures=int(ep["numerical_failure"].sum())
        if "numerical_failure" in ep
        else 0,
    )
