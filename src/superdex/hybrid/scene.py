"""Fixed LEAP topology. The Warp path uses the original benchmark environment."""

import math

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from superdex.grasp import reset_grasp
from superdex.hand import TIP_GEOMS
from superdex.leap import LEAP_JOINTS, grasp_spec
from superdex.manipulation import (
    ACTION_SCALE,
    CubeManipulation,
    front_normal,
    heading_step,
    orientation_error,
)
from superdex.mjlab_scene import leap_simulation_cfg
from superdex.plus30 import KNOT_TIMES, STEPS, WITNESS_OFFSETS, TurnScore
from superdex.tasks import quat_mul


def witness():
    offsets = np.vstack([np.zeros(16), WITNESS_OFFSETS, WITNESS_OFFSETS[-1]])
    times = 0.02 * np.arange(1, STEPS + 1)
    return torch.Tensor(
        np.stack([np.interp(times, KNOT_TIMES, q) for q in offsets.T], 1) / ACTION_SCALE
    )


def model50():
    model = grasp_spec(50).compile()
    leap_simulation_cfg().mujoco.apply(model)
    assert model.nu == 16 and model.nq == 23 and model.opt.timestep == 0.002
    assert all(
        model.actuator(i).name == name + "_act"
        and model.joint(name).qposadr[0] == i
        and model.joint(name).dofadr[0] == i
        for i, name in enumerate(LEAP_JOINTS)
    )
    return model


class Native(CubeManipulation):
    """Native double precision implementation of the benchmark state and contacts."""

    def __init__(self, n):
        self.model = m = model50()
        self.num_envs, self.device, self.dt, self.hold_steps = n, "cpu", 0.02, 50
        self.data = [mujoco.MjData(m) for _ in range(n)]
        d = self.data[0]
        reset_grasp(m, d)
        self._reset_pos = torch.Tensor(d.qpos)
        self.action_offset = self._reset_ctrl = torch.Tensor(d.ctrl)
        self._min_action, self._max_action = (
            (
                (torch.Tensor(m.actuator_ctrlrange) - self.action_offset[:, None])
                / ACTION_SCALE
            )
            .clamp(-1, 1)
            .unbind(-1)
        )
        self.ids = torch.arange(n)
        self._cube_pose = slice(16, 23)
        self.origin = self._reset_pos[16:]
        self.front_view = front_normal(self.origin[3:]).clone()
        self.front_view[2] = 0
        self.cube = m.geom("cube/surface").id
        self.tips = {m.geom(name).id for name in TIP_GEOMS}

    def reset(self, ids=None, *, pose=None, control=None):
        assert ids is None
        for i, d in enumerate(self.data):
            mujoco.mj_resetData(self.model, d)
            d.qpos[:] = self._reset_pos if pose is None else pose[i]
            d.ctrl[:] = self._reset_ctrl if control is None else control[i]
            mujoco.mj_forward(self.model, d)
        return self.state()

    def state(self):
        out = np.empty((self.num_envs, 45))
        for v, d in zip(out, self.data):
            v[:7], v[7:23], v[23:26], v[29:] = (
                d.qpos[16:],
                d.qpos[:16],
                d.qvel[16:19],
                d.qvel[:16],
            )
            mujoco.mju_rotVecQuat(v[26:29], d.qvel[19:], d.qpos[19:])
        return torch.Tensor(out)

    def step(self, action):
        u = (
            (self.action_offset + ACTION_SCALE * self.bound_action(action))
            .detach()
            .numpy()
        )
        for d, t in zip(self.data, u, strict=True):
            d.ctrl[:] = t
            mujoco.mj_step(self.model, d, nstep=10)
        return self.state()

    def fingertip_contacts(self):
        def count(d):
            g = d.contact.geom[d.contact.dist <= 0]
            return len(self.tips.intersection(g[(g == self.cube).any(1)].flatten()))

        return torch.tensor([count(d) for d in self.data])


class WarpControl(CubeManipulation):
    """Capture the complete control interval on this scene's fixed buffer addresses."""

    graph = None

    def enable(self):
        import mujoco_warp as mjw
        import warp as wp

        sim = self.sim
        if not sim.use_cuda_graph:
            return False
        with wp.ScopedDevice(sim.wp_device), wp.ScopedCapture() as capture:
            for _ in range(10):
                mjw.step(sim.wp_model, sim.wp_data)
        self.graph = capture.graph
        return True

    def step(self, action):
        if self.graph is None:
            return super().step(action)
        import warp as wp

        sim = self.sim
        self._ctrl[:, self._actuators] = (
            self.action_offset + ACTION_SCALE * self.bound_action(action)
        )
        with wp.ScopedDevice(sim.wp_device), sim.nan_guard.watch(sim.data):
            wp.capture_launch(self.graph)
        sim._notify_data_changed()
        return self.state()


def scene(n, device, fast=False):
    if device == "cpu":
        return Native(n)
    env = WarpControl(n, device, cube_mm=50, yaw_reward="quarter")
    env.model = env.sim.mj_model
    for name in ("_joint_pos", "_joint_vel", "_actuators"):
        setattr(env, name, torch.tensor(getattr(env, name), device=device))
    if fast and not env.enable():
        print("Warp graph unavailable. Using mjlab substeps.")
    return env


class Tips:
    """Product of exponentials in world coordinates for four fixed hinge chains."""

    def __init__(self, m, device="cpu", fast=True):
        d = mujoco.MjData(m)
        d.qpos[:16] = 0
        mujoco.mj_forward(m, d)

        def constant(x):
            return torch.as_tensor(np.array(x), device=device, dtype=torch.float32)

        self.axes = constant(d.xaxis[:16]).reshape(4, 4, 3)
        self.anchors = constant(d.xanchor[:16]).reshape(4, 4, 3)
        self.rest = constant([d.geom(name).xpos for name in TIP_GEOMS])
        self.fast = fast

    def __call__(self, q):
        q = q.reshape(*q.shape[:-1], 4, 4)
        if not self.fast:
            return torch.stack(
                [
                    self.chain(
                        q[..., i, :], self.rest[i], self.axes[i], self.anchors[i]
                    )
                    for i in range(4)
                ],
                -2,
            )
        return self.chain(q, self.rest, self.axes, self.anchors)

    @staticmethod
    def chain(q, x, axes, anchors):
        sn, cs = q.sin(), q.cos()
        for k in (3, 2, 1, 0):
            a, p = axes[..., k, :], anchors[..., k, :]
            y = x - p
            c = cs[..., k : k + 1]
            cross = torch.linalg.cross(a.expand_as(y), y)
            x = (
                p
                + c * y
                + sn[..., k : k + 1] * cross
                + (1 - c) * a * (a * y).sum(-1, keepdim=True)
            )
        return x

    def relative(self, s):
        delta = self(s[..., 7:23]) - s[..., None, :3]
        return quat_apply_inverse(
            s[..., None, 3:7].expand(*delta.shape[:-1], 4).reshape(-1, 4),
            delta.reshape(-1, 3),
        ).reshape_as(delta)


def target(env, task, direction):
    z = torch.zeros_like(direction)
    axis = torch.stack((z, z, torch.ones_like(z)), -1)
    degrees = {
        "plus30": 30,
        "yaw": 30,
        "quarter": 90,
        "continuous": 360,
        "reorient": 30,
    }[task]
    if task == "reorient":
        # Spatial goals including tilt, about both diagonal axes.
        axis = torch.stack(
            (torch.ones_like(direction), direction, direction.abs()), -1
        ) / math.sqrt(3)
    angle = math.radians(degrees) * direction
    half = angle[:, None] / 2
    rotation = torch.cat((half.cos(), half.sin() * axis), -1)
    return quat_mul(rotation, env.origin[3:].expand_as(rotation)), angle


class Score(TurnScore):
    def __init__(self, env, state, stable, task, direction):
        super().__init__(env, state, stable)
        self.task = task
        self.target, self.angle = target(env, task, direction)

    def update(self, state, following, tips):
        if self.task == "plus30":
            return super().update(state, following, tips)
        dropped = self.alive & (self.env.drop_error(following) > 1)
        self.alive = self.alive & ~dropped
        self.yaw += torch.where(
            self.alive, heading_step(state, following).rad2deg(), 0.0
        )
        err = orientation_error(following[:, 3:7], self.target).rad2deg()
        reached = self.alive & (tips >= 2) & (err <= 8)
        if self.task != "reorient":
            reached &= (self.yaw - self.angle.rad2deg()).abs() <= 8
        self.reached |= reached
        pos = following[:, :3]
        restart = (self.hold == 0) | ((pos - self.anchor).norm(dim=-1) > 0.002)
        self.anchor = torch.where(restart[:, None], pos, self.anchor)
        self.hold = torch.where(
            reached & self.env.cube_still(following),
            torch.where(restart, 1, self.hold + 1),
            0,
        )
        self.longest = torch.maximum(self.longest, self.hold)
        self.supported = tips >= 2
        return dropped

    def success(self):
        if self.task == "continuous":
            return self.alive & self.supported & (self.yaw * self.angle.sign() >= 360)
        return super().success()


def optimize_interval(env, log):
    """Adopt graph only after an on-device matched trajectory and speed check."""
    if not isinstance(env, WarpControl):
        return
    import time

    def measure():
        env.reset()
        commands = witness()[:16].to(env.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        trace = torch.stack(
            [env.step(v.expand(env.num_envs, -1)) for v in commands.unbind()]
        )
        torch.cuda.synchronize()
        return trace, time.perf_counter() - start

    measure()
    baseline, plain = measure()
    if not env.enable():
        log("control_graph", enabled=False, reason="driver or memory pool")
        return
    measure()
    candidate, graph = measure()
    agrees = torch.allclose(candidate, baseline, rtol=2e-4, atol=2e-5)
    if not agrees or graph >= plain:
        env.graph = None
    log(
        "control_graph",
        enabled=env.graph is not None,
        plain_s=plain,
        graph_s=graph,
        max_error=float((candidate - baseline).abs().max()),
    )
