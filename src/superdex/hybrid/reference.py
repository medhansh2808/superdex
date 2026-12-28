"""Offline LEAP retargeting and validation. Only training resets enter this stage."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from superdex.checkpoint import atomic_save
from superdex.manipulation import ACTION_SCALE, orientation_error
from superdex.plus30 import STEPS, start_turn

from .scene import Score, Tips, scene, witness


def digest(x):
    return hashlib.sha256(x).hexdigest()


def geometry(env):
    m = env.model
    return {
        "dt": env.dt,
        "timestep": m.opt.timestep,
        "scale": ACTION_SCALE,
        "control_range": m.actuator_ctrlrange.tolist(),
        "gain": m.actuator_gainprm[:, 0].tolist(),
        "damping": m.dof_damping[:16].tolist(),
        "bias": m.actuator_biasprm[:, :3].tolist(),
        "cube_mass": m.body("cube/object").mass.item(),
        "gravity": m.opt.gravity.tolist(),
        "friction": m.geom("cube/surface").friction.tolist(),
        "offset": env.action_offset.cpu().tolist(),
        "integrator": int(m.opt.integrator),
        "solver": int(m.opt.solver),
        "impratio": m.opt.impratio,
    }


def discover(root, source):
    if source:
        path = Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    folders = [root / "demos", root / "runs", root / "audits"]
    paths = [
        p
        for folder in folders
        if folder.is_dir()
        for p in folder.rglob("train-*.npz")
        if not any(x in str(p).lower() for x in ("heldout", "validation", "/test/"))
    ]
    for p in sorted(paths):
        try:
            with np.load(p, allow_pickle=False) as f:
                if (
                    {"success", "action", "state", "start_stable", "shift_m"}
                    <= set(f.files)
                    and f["action"].shape[1:] == (STEPS, 16)
                    and f["success"].any()
                ):
                    return p
        except (ValueError, OSError, KeyError):
            continue


def collision_loss(m, d, q, pose):
    """MuJoCo convex contacts, differentiated locally at the current contact points."""
    errors = []
    jac = np.empty((3, m.nv))
    for i, row in enumerate(q.detach().numpy()):
        d.qpos[:16], d.qpos[16:] = row, pose[i]
        mujoco.mj_fwdPosition(m, d)
        for c in d.contact:
            if c.dist >= -0.001:
                continue
            b1, b2 = m.geom_bodyid[c.geom]
            mujoco.mj_jac(m, d, jac, None, c.pos, int(b1))
            v = c.frame[:3] @ jac[:, :16]
            mujoco.mj_jac(m, d, jac, None, c.pos, int(b2))
            grad = torch.Tensor(c.frame[:3] @ jac[:, :16] - v)
            errors.append((c.dist + 0.001 + grad @ (q[i] - q[i].detach())).square())
    return sum(errors) / len(q)


def human_ik(env, keys, pose, iterations=36):
    """World-frame aligned LEAP fingertip landmarks, index/middle/ring/thumb, in metres."""
    if (
        keys.shape != (STEPS, 4, 3)
        or pose.shape != (STEPS, 7)
        or not np.isfinite(keys).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Expected finite tips[200,4,3] and object_pose[200,7]")
    if not np.allclose(np.linalg.norm(pose[:, 3:], axis=-1), 1, atol=1e-3):
        raise ValueError("Expected unit wxyz orientations")
    m = env.model
    d = mujoco.MjData(m)
    fk = Tips(m)
    init = env._reset_pos[:16].cpu()
    q = init.repeat(STEPS, 1).requires_grad_()
    limits = torch.Tensor(m.jnt_range[:16])
    opt = torch.optim.Adam([q], lr=0.018)
    xyz = torch.Tensor(pose[:, :3])
    ref = torch.Tensor(keys)
    desired = (ref - xyz[:, None]).norm(dim=-1)
    for _ in range(iterations):
        opt.zero_grad()
        actual = fk(q)
        rel = (actual - xyz[:, None]).norm(dim=-1)
        loss = (actual - ref).square().mean() + 0.5 * (rel - desired).square().mean()
        loss += (
            0.001 * q.diff(dim=0).square().mean()
            + 0.004 * q.diff(n=2, dim=0).square().mean()
        )
        loss += 0.001 * (q[0] - init).square().mean() + 4 * collision_loss(
            m, d, q, pose
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.clamp_(limits[:, 0], limits[:, 1])
    return q.detach()


def inverse_targets(env, q):
    """Free-motion seed from qvel, qacc and inverse dynamics, with no contact forces."""
    m = env.model
    d = mujoco.MjData(m)
    reset = m.opt.disableflags
    vel = torch.gradient(q, dim=0)[0] / env.dt
    acc = torch.gradient(vel, dim=0)[0] / env.dt
    targets = []
    try:
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        for x, v, a in zip(q, vel, acc, strict=True):
            d.qpos[:16], d.qvel[:16], d.qacc[:16] = x, v, a
            mujoco.mj_inverse(m, d)
            bias = m.actuator_biasprm
            targets.append(
                (
                    d.qfrc_inverse[:16]
                    - bias[:, 0]
                    - bias[:, 1] * x.numpy()
                    - bias[:, 2] * v.numpy()
                )
                / m.actuator_gainprm[:, 0]
            )
    finally:
        m.opt.disableflags = reset
    return torch.Tensor(np.stack(targets))


def train_shifts(count):
    return np.resize(
        np.array([[0.0, 0.0, 0.0], [-0.00025, 0, 0], [0, 0, -0.00025]]), (count, 3)
    )


@torch.no_grad()
def replay(env, actions, task="plus30", direction=1):
    s, _, ok = start_turn(env, train_shifts(env.num_envs))
    score = Score(env, s, ok, task, s.new_full((len(s),), direction))
    frames = [s]
    for a in actions:
        nxt = env.step(a)
        score.update(s, nxt, env.fingertip_contacts())
        frames.append(nxt)
        s = nxt
    return torch.stack(frames), score


def generate(cfg, root, log):
    """Tune on three training resets. Never read heldout-*.npz for selection."""
    path = discover(root, cfg.source)
    env = scene(3, cfg.device)
    asset = Path(__file__).parents[1] / "assets/leap_hand"
    meta = {
        "version": 3,
        "task": cfg.task,
        "direction": cfg.direction,
        "device": cfg.device,
        "mujoco": mujoco.__version__,
        "sim": geometry(env),
        "source": str(path or "bundled-b50159a"),
        "assets": digest(
            b"".join(p.read_bytes() for p in sorted(asset.rglob("*")) if p.is_file())
        ),
        "source_hash": digest(
            path.read_bytes() if path else witness().numpy().tobytes()
        ),
        "code": digest(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("scene.py").read_bytes()
        ),
    }
    key = digest(json.dumps(meta, sort_keys=True).encode())
    cache = root / "references" / (key + ".pt")
    if cache.is_file():
        data = torch.load(cache, map_location="cpu", weights_only=True)
        if data["meta"] == meta and data["key"] == key:
            log(
                "reference_cache",
                key=key,
                chosen=data["choice"],
                results=data["results"],
            )
            return data
    log("kinematics", source=meta["source"], key=key)
    device = cfg.device
    fk = Tips(env.model, device)
    script = witness().to(device)
    if cfg.task == "continuous":
        # A smooth periodic exploration seed, zero at both boundaries.
        t = torch.arange(STEPS, device=device)[:, None]
        script = (
            0.32
            * torch.sin(2 * torch.pi * t / 50)
            * torch.cos(2 * torch.pi * t / 50 + torch.arange(16, device=device))
        )
    elif cfg.direction < 0:
        script = -script
    imported = None
    q = None
    if path:
        with np.load(path, allow_pickle=False) as f:
            if "tips" in f:
                q = human_ik(env, f["tips"], f["object_pose"]).to(device)
            elif "q" in f:
                q = torch.Tensor(f["q"]).to(device)
            else:
                slots = np.flatnonzero(f["success"] & f["start_stable"])
                if len(slots):
                    candidate = torch.Tensor(f["action"][slots[0]]).to(device)
                    if candidate.shape == (200, 16) and torch.isfinite(candidate).all():
                        imported = env.bound_action(candidate)
    scripted = env.bound_action(script.contiguous())
    states, score = replay(
        env, scripted[:, None].expand(-1, 3, -1), cfg.task, cfg.direction
    )
    if imported is not None:
        demo, verified = replay(
            env, imported[:, None].expand(-1, 3, -1), cfg.task, cfg.direction
        )
        if verified.success().any():
            states, score = demo, verified
        else:
            log("incompatible_demo", reason="failed live replay", fallback="bundled")
            imported = None
    slot = int(score.success().long().argmax())
    if q is None:
        q = states[1:, slot, 7:23].contiguous()
    if q.shape != (200, 16) or not torch.isfinite(q).all():
        raise ValueError("Expected finite LEAP q[200,16]")
    q = q.clamp(
        *torch.as_tensor(env.model.jnt_range[:16], device=device, dtype=q.dtype).unbind(
            1
        )
    )
    direct = env.bound_action((q - env.action_offset) / ACTION_SCALE)
    inverse = env.bound_action(
        (inverse_targets(env, q.cpu()).to(device) - env.action_offset) / ACTION_SCALE
    )
    candidates = {"script": scripted, "direct": direct, "inverse": inverse}
    if imported is not None:
        candidates["demo"] = imported
    # Iterative learning control under full contacts, including velocity tracking.
    seed = imported if imported is not None else (inverse if path else scripted)
    current = seed
    for i in range(2):
        trace, _ = replay(
            env, current[:, None].expand(-1, 3, -1), cfg.task, cfg.direction
        )
        err = q - trace[1:, :, 7:23].mean(1)
        velocity_error = torch.diff(err, dim=0, prepend=err[:1])
        proposal = current + (0.25 * err + 0.05 * velocity_error) / ACTION_SCALE
        padded = torch.cat((proposal[:1], proposal, proposal[-1:]))
        current = env.bound_action(
            0.998 * (0.9 * proposal + 0.05 * (padded[:-2] + padded[2:]))
        )
        candidates[f"corrected{i}"] = current
    # One batched shootout on the original simulator.
    batch = scene(3 * len(candidates), device)
    actions = torch.stack(list(candidates.values()), 1).repeat_interleave(3, 1)
    trace, score = replay(batch, actions, cfg.task, cfg.direction)
    measured = trace[1:, :, 7:23]
    joint = (measured - q[:, None]).square().mean((0, 2)).sqrt()
    velocity = (measured.diff(dim=0) - q.diff(dim=0)[:, None]).square().mean(
        (0, 2)
    ).sqrt() / env.dt
    tip = (fk(measured) - fk(q)[:, None]).norm(dim=-1).mean((0, 2))
    final = orientation_error(trace[-1, :, 3:7], score.target)
    saturation = (
        ((actions == env._min_action) | (actions == env._max_action))
        .float()
        .mean((0, 2))
    )
    cost = (
        joint
        + 0.01 * velocity
        + 10 * tip
        + 0.1 * final
        + 0.02 * actions.diff(dim=0).square().mean((0, 2))
    )
    cost += 0.002 * actions.square().mean((0, 2)) + 0.01 * saturation
    results = {}
    for i, name in enumerate(candidates):
        sl = slice(3 * i, 3 * i + 3)
        results[name] = {
            "success": int(score.success()[sl].sum()),
            "stable_survivors": int(score.alive[sl].sum()),
            "yaw": float(score.yaw[sl].mean()),
            "hold": float(score.hold[sl].float().mean() * env.dt),
            "joint": float(joint[sl].mean()),
            "velocity": float(velocity[sl].mean()),
            "tip_mm": float(1000 * tip[sl].mean()),
            "saturation": float(saturation[sl].mean()),
            "cost": float(cost[sl].mean()),
        }

    def rank(k):
        r = results[k]
        return r["success"], r["stable_survivors"], -r["cost"]

    choice = max(results, key=rank)
    if cfg.task == "plus30" and results[choice]["success"] == 0:
        raise RuntimeError(f"No physically validated +30 reference: {results}")
    data = {
        "meta": meta,
        "key": key,
        "results": results,
        "choice": choice,
        "q": q.cpu(),
        "direct": direct.cpu(),
        "action": candidates[choice].cpu(),
        "script": scripted.cpu(),
        "states": states[:, slot].cpu(),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(data, cache)
    log("references", chosen=choice, results=results)
    return data
