"""Palm-up LEAP Hand with a free cube, simulated in native MuJoCo on CPU threads.

State layout (SuperMimic GenCoord "full state", world frame velocities):
  [cube_pos(3), cube_quat_wxyz(4), qj(16), cube_linvel(3), cube_angvel(3), vj(16)]

Actions are raw policy outputs a; the simulator applies joint position targets
``default_pose + action_scale * a`` (MuJoCo clamps them to each ctrlrange). No
clamp is applied to ``a`` on the learning path, matching SuperMimic.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from superdex.leap import LEAP_JOINTS, cube_spec, leap_spec

NUM_JOINTS = len(LEAP_JOINTS)
STATE_DIM = 13 + 2 * NUM_JOINTS
POS, QUAT = slice(0, 3), slice(3, 7)
QJ = slice(7, 7 + NUM_JOINTS)
LINVEL = slice(7 + NUM_JOINTS, 10 + NUM_JOINTS)
ANGVEL = slice(10 + NUM_JOINTS, 13 + NUM_JOINTS)
VJ = slice(13 + NUM_JOINTS, STATE_DIM)

# Cupped pose: fingertips curled in front of a cube resting on the palm.
CUP_POSE = (0.6, 0.0, 0.6, 0.6, 0.6, 0.0, 0.6, 0.6, 0.6, 0.0, 0.6, 0.6, 1.2, 0.9, 0.4, 0.4)
CUBE_DROP_POSITION = (-0.045, 0.035, 0.20)
TIP_GEOMS = ("if_tip", "mf_tip", "rf_tip", "th_tip")


@dataclass
class HandCfg:
    cube_mm: int = 50
    decimation: int = 10  # 10 x 2 ms = 20 ms control step
    action_scale: float = 0.4  # rad per unit action around CUP_POSE
    episode_seconds: float = 5.0
    lost_xy: float = 0.05  # cube xy displacement from the reset centre (m)
    lost_drop: float = 0.025  # cube height below its resting height (m)
    reset_bank: int = 1024
    reset_xy_jitter: float = 0.004
    reset_joint_jitter: float = 0.05
    threads: int = 0  # 0 = all cores


def build_model(cfg: HandCfg) -> mujoco.MjModel:
    spec = leap_spec()
    spec.attach(cube_spec(cfg.cube_mm), prefix="cube/", frame=spec.worldbody.add_frame())
    spec.body("cube/object").pos = CUBE_DROP_POSITION
    return spec.compile()


def quat_yaw(q: np.ndarray, angle: np.ndarray) -> np.ndarray:
    half = angle / 2
    r = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], -1)
    w1, x1, y1, z1 = np.moveaxis(r, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


class HandCube:
    """Batched palm-up hand-cube worlds; torch-in, torch-out (CPU tensors)."""

    def __init__(self, num_envs: int, cfg: HandCfg | None = None, seed: int = 0) -> None:
        self.cfg = cfg = cfg or HandCfg()
        self.num_envs = num_envs
        self.model = m = build_model(cfg)
        self.dt = m.opt.timestep * cfg.decimation
        self.episode_steps = round(cfg.episode_seconds / self.dt)
        self._act = np.array([m.actuator(f"{n}_act").id for n in LEAP_JOINTS])
        self._jq = np.array([m.joint(n).qposadr.item() for n in LEAP_JOINTS])
        self._jv = np.array([m.joint(n).dofadr.item() for n in LEAP_JOINTS])
        self._cq = m.joint("cube/free").qposadr.item()
        self._cv = m.joint("cube/free").dofadr.item()
        self._cube_body = m.body("cube/object").id
        self._tips = np.array([m.geom(n).id for n in TIP_GEOMS])
        self._cube_geom = m.geom("cube/surface").id
        self.default_pose = np.array(CUP_POSE)
        self.ctrl_low = m.actuator_ctrlrange[self._act, 0]
        self.ctrl_high = m.actuator_ctrlrange[self._act, 1]
        self.data = [mujoco.MjData(m) for _ in range(num_envs)]
        nthread = cfg.threads or min(os.cpu_count() or 1, 16)
        self._chunks = [c for c in np.array_split(np.arange(num_envs), nthread) if len(c)]
        self._pool = ThreadPoolExecutor(len(self._chunks))
        self._ctrl = np.zeros((num_envs, m.nu))
        self._state = np.zeros((num_envs, STATE_DIM))
        self._rest = self._settle_rest()
        self.rest_state = torch.as_tensor(self._rest_state_vector(), dtype=torch.float32)
        self.centre = self.rest_state[POS].clone()
        self._bank = self._make_reset_bank(np.random.default_rng(seed + 7919))
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ physics
    def _settle_rest(self) -> np.ndarray:
        m, d = self.model, mujoco.MjData(self.model)
        d.qpos[self._jq] = self.default_pose
        d.ctrl[self._act] = self.default_pose
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=1500)
        return np.concatenate([d.qpos, np.zeros(m.nv)])

    def _rest_state_vector(self) -> np.ndarray:
        d = mujoco.MjData(self.model)
        d.qpos[:] = self._rest[: self.model.nq]
        return self._read(d)

    def _read(self, d: mujoco.MjData) -> np.ndarray:
        q = d.qpos[self._cq + 3 : self._cq + 7]
        w_body = d.qvel[self._cv + 3 : self._cv + 6]
        w_world = np.empty(3)
        mujoco.mju_rotVecQuat(w_world, w_body, q)
        return np.concatenate([d.qpos[self._cq : self._cq + 3], q, d.qpos[self._jq],
                               d.qvel[self._cv : self._cv + 3], w_world, d.qvel[self._jv]])

    def _work(self, ids: np.ndarray, nstep: int) -> None:
        m = self.model
        for i in ids:
            d = self.data[i]
            d.ctrl[:] = self._ctrl[i]
            mujoco.mj_step(m, d, nstep=nstep)
            self._state[i] = self._read(d)

    def _run(self, nstep: int) -> None:
        list(self._pool.map(lambda c: self._work(c, nstep), self._chunks))

    def _make_reset_bank(self, rng: np.random.Generator) -> np.ndarray:
        """Settled resets: random cube yaw, small xy and joint jitter, 0.3 s settle."""
        n, m, cfg = self.num_envs, self.model, self.cfg
        bank = []
        for _ in range(-(-cfg.reset_bank // n)):
            yaw = rng.uniform(0, 2 * np.pi, n)
            for i, d in enumerate(self.data):
                mujoco.mj_resetData(m, d)
                d.qpos[:] = self._rest[: m.nq]
                d.qpos[self._cq : self._cq + 2] += rng.uniform(-1, 1, 2) * cfg.reset_xy_jitter
                d.qpos[self._cq + 2] += 0.001
                d.qpos[self._cq + 3 : self._cq + 7] = quat_yaw(d.qpos[self._cq + 3 : self._cq + 7], yaw[i])
                pose = self.default_pose + rng.uniform(-1, 1, NUM_JOINTS) * cfg.reset_joint_jitter
                d.qpos[self._jq] = np.clip(pose, self.ctrl_low, self.ctrl_high)
                self._ctrl[i] = 0
                self._ctrl[i, self._act] = self.default_pose
                mujoco.mj_forward(m, d)
            self._run(150)
            bank += [np.concatenate([d.qpos, d.qvel]) for d in self.data]
        return np.stack(bank[: cfg.reset_bank])

    # --------------------------------------------------------------- interface
    def state(self) -> torch.Tensor:
        return torch.as_tensor(self._state, dtype=torch.float32).clone()

    def reset(self, ids=None, rng: np.random.Generator | None = None) -> torch.Tensor:
        """Reset the given worlds (all if None) to random reset-bank entries."""
        rng = rng or self.rng
        ids = np.arange(self.num_envs) if ids is None else np.asarray(ids).reshape(-1)
        rows = rng.integers(len(self._bank), size=len(ids))
        m = self.model
        for i, row in zip(ids, rows):
            d = self.data[i]
            mujoco.mj_resetData(m, d)
            d.qpos[:] = self._bank[row, : m.nq]
            d.qvel[:] = self._bank[row, m.nq :]
            self._ctrl[i] = 0
            self._ctrl[i, self._act] = self.default_pose
            d.ctrl[:] = self._ctrl[i]
            mujoco.mj_forward(m, d)
            self._state[i] = self._read(d)
        return self.state()

    def get_physics(self) -> list[np.ndarray]:
        """Exact simulator snapshots (for open-loop gradient checks)."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        out = []
        for d in self.data:
            s = np.empty(mujoco.mj_stateSize(self.model, spec))
            mujoco.mj_getState(self.model, d, s, spec)
            out.append(s)
        return out

    def set_physics(self, snapshots) -> torch.Tensor:
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        for i, (d, s) in enumerate(zip(self.data, snapshots)):
            mujoco.mj_setState(self.model, d, s, spec)
            mujoco.mj_forward(self.model, d)
            self._state[i] = self._read(d)
            self._ctrl[i] = d.ctrl
        return self.state()

    def targets(self, action: torch.Tensor) -> np.ndarray:
        a = action.detach().cpu().double().numpy().clip(-3, 3)
        return self.default_pose + self.cfg.action_scale * a

    def step(self, action: torch.Tensor) -> torch.Tensor:
        self._ctrl[:, self._act] = self.targets(action)
        self._run(self.cfg.decimation)
        return self.state()

    def lost_error(self, state: torch.Tensor) -> torch.Tensor:
        """>1 means the cube left the hand (geometric criterion used everywhere)."""
        centre = self.centre.to(state)
        xy = torch.linalg.vector_norm(state[..., 0:2] - centre[0:2], dim=-1) / self.cfg.lost_xy
        drop = (centre[2] - state[..., 2]) / self.cfg.lost_drop
        return torch.maximum(xy, drop)

    def fingertip_contacts(self) -> torch.Tensor:
        counts = np.zeros(self.num_envs, dtype=np.int64)
        for i, d in enumerate(self.data):
            g = d.contact.geom[: d.ncon]
            hit = (g == self._cube_geom).any(1)
            other = np.where(g[:, 0] == self._cube_geom, g[:, 1], g[:, 0])[hit]
            counts[i] = np.isin(self._tips, other).sum()
        return torch.as_tensor(counts)

    def close(self) -> None:
        self._pool.shutdown()
