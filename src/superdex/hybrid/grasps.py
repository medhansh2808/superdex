"""Fit fingertip centres, apply preload, reject unstable simulator resets."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

TIPS = ("if_tip", "mf_tip", "rf_tip", "th_tip")
CUP = np.array([0.6, 0, 0.6, 0.6] * 3 + [1.2, 0.9, 0.4, 0.4])


def fit(m, center, offsets):
    d = mj.MjData(m)
    seed = np.array([1.0, 0, 0.9, 0.55] * 3 + [1.2, 0.9, 0.4, 0.4])

    def residual(q):
        d.qpos[:16] = q
        mj.mj_forward(m, d)
        tips = np.array([d.geom(TIPS[k]).xpos for k in offsets])
        return np.r_[
            (tips - center - np.array(list(offsets.values()))).ravel(),
            0.003 * (q - seed),
        ]

    return least_squares(residual, seed, bounds=m.jnt_range[:16].T, max_nfev=45).x


def proposal(m, name, x, z, gap):
    center = np.array([x, 0.027, z])
    quat = [1.0, 0, 0, 0]
    if name == "coin":
        center[1] = 0.009
        quat = [2**-0.5, 0, 2**-0.5, 0]
        offsets = {0: [gap, 0, 0], 3: [-gap, 0, 0]}
    elif name == "ball":
        offsets = {
            0: [0.019, -0.023, -0.016],
            1: [0.018, 0.024, -0.016],
            3: [-0.028, 0, -0.016],
        }
    else:
        quat = [2**-0.5, -(2**-0.5), 0, 0]
        offsets = {0: [gap, -0.026, 0], 1: [gap, 0.017, 0], 3: [-gap, -0.004, 0]}
        if name == "screwdriver":
            offsets[2] = [gap, 0.05, 0]
    return np.r_[fit(m, center, offsets), center, quat], fit(
        m, center, {k: np.array(v) * 0.75 for k, v in offsets.items()}
    )


def settled(m, q, u):
    d = mj.MjData(m)
    d.qpos[:] = q
    d.ctrl[:] = u
    mj.mj_step(m, d, nstep=300)
    p = d.qpos[-7:-4].copy()
    mj.mj_step(m, d, nstep=150)
    item = m.body("item").id
    pairs = d.contact.geom[d.contact.dist <= 0]
    touching = set(pairs[(m.geom_bodyid[pairs] == item).any(1)].flatten())
    tips = [i for i, k in enumerate(TIPS) if m.geom(k).id in touching]
    drift = np.linalg.norm(p - d.qpos[-7:-4])
    ok = bool(
        touching
        and drift < 0.002
        and d.qpos[-5] > 0.115
        and np.linalg.norm(d.qvel[-6:-3]) < 0.025
        and np.linalg.norm(d.qvel[-3:]) < 1
        and d.contact.dist.min(initial=0) > -0.003
    )
    return d.qpos.copy(), u, ok, tips, drift


def bank(m, name, mobile):
    if mobile:
        u = np.r_[CUP, np.zeros(4)]
        start = m.qpos0.copy()
        start[4:20] = CUP
        result = settled(m, start, u)
        if not result[2]:
            raise ValueError(f"Unstable cradle for {name}: {result[0][-7:]}")
        return [(result[0], u)]
    gap = {"pen": 0.019, "coin": 0.017, "screwdriver": 0.027, "ball": 0, "cube": 0.038}[
        name
    ]
    accepted = []
    proposals = [
        (x, z, gap)
        for x, z in [
            (-0.04, 0.232),
            (-0.039, 0.232),
            (-0.031, 0.227),
            (-0.041, 0.233),
            (-0.038, 0.23),
            (-0.035, 0.206),
            (-0.045, 0.24),
        ]
    ]
    if name == "pen":
        proposals = [
            (-0.041, 0.233, 0.019),
            (-0.034, 0.235, 0.02),
            (-0.045, 0.24, 0.018),
            (-0.034, 0.235, 0.018),
        ]
    for x, z, gap in proposals:
        q, u, ok, tips, _ = settled(m, *proposal(m, name, x, z, gap))
        if ok and len(tips) >= 2:
            # Re-initialize with float32 reset values and test for delayed slip.
            d = mj.MjData(m)
            d.qpos[:] = q.astype("f")
            d.ctrl[:] = u.astype("f")
            mj.mj_step(m, d, nstep=900)
            if (
                np.linalg.norm(q[-7:-4] - d.qpos[-7:-4]) < 0.01
                and np.linalg.norm(d.qvel[-6:-3]) < 0.035
            ):
                accepted.append((q, u))
        if len(accepted) == 3:
            break
    if not accepted:
        raise ValueError(f"No stable pinch for {name}")
    return accepted


def shift_ball(m, dx):
    """Move the same opposing three-tip preload with the desired ball centre."""
    return (
        proposal(m, "ball", -0.04 + dx, 0.232, 0)[1]
        - proposal(m, "ball", -0.04, 0.232, 0)[1]
    )
