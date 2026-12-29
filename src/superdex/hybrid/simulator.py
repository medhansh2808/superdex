"""One homogeneous simulator per object. Share only tensors across topologies."""

import mujoco as mj
import numpy as np
import torch
from mjlab.sim import Simulation
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from superdex.leap import LEAP_JOINTS, leap_spec
from superdex.mjlab_scene import leap_simulation_cfg

from . import grasps, objects, wrist
from .scene import Tips


class Simulator:
    def __init__(self, name, mobile, n, device, *, warp_cpu=False):
        self.name, self.mobile, self.n, self.device = name, mobile, n, device
        self.obj = objects.properties(name)
        self.model = m = objects.build(self.obj, mobile)
        cfg = leap_simulation_cfg()
        # Reduce tangential impedance for the tool to prevent unstable Warp solves.
        cfg.mujoco.impratio = self.obj.get("impratio", cfg.mujoco.impratio)
        # Warp's default allocation of 64 constraint rows overflowed on the tool.
        cfg.nconmax, cfg.njmax = 48, 192
        cfg.mujoco.apply(m)
        if m.opt.timestep != 0.002 or any(
            m.actuator(i).name != key + "_act"
            or m.joint(key).qposadr[0] != 4 * mobile + i
            for i, key in enumerate(LEAP_JOINTS)
        ):
            raise ValueError("Unexpected actuator order or timestep")
        self.context = self.tensor(objects.context(m, self.obj, mobile))
        self.fk = Tips(leap_spec().compile(), device)
        self.pivot = self.tensor(wrist.PIVOT)
        self.dv = self.tensor(wrist.ACCEL) * 0.0004
        self.v = self.tensor(wrist.VELOCITY) * 0.02
        self.low, self.high = self.tensor(
            np.pad(m.actuator_ctrlrange, ((0, 20 - m.nu), (0, 0)))
        ).T
        self.finger_flip = name == "cube" and not mobile
        if self.finger_flip:
            import json

            calibration = json.loads((objects.ROOT / "finger_flip.json").read_text())
            poses, ctrl = [calibration["qpos"]], [calibration["preload"]]
            self.pulses = self.tensor(calibration["pulses"])
        else:
            poses, ctrl = zip(*grasps.bank(m, name, mobile), strict=True)
        self.poses = self.tensor(np.stack(poses))
        self.ctrl = self.tensor(np.pad(np.stack(ctrl), ((0, 0), (0, 20 - m.nu))))
        table = np.full(m.ngeom, 4)
        table[m.geom_bodyid == m.body("item").id] = -1
        for i, k in enumerate(grasps.TIPS):
            table[m.geom(k).id] = i
        # Keep palm touches separate from distal finger links for scoring only.
        self.channels = 6 if self.finger_flip else 5
        if self.finger_flip:
            table[m.geom_bodyid == m.body("palm").id] = 5
        self.table = table
        self.use_warp = device != "cpu" or warp_cpu
        if self.use_warp:
            import warp as wp

            self.sim = Simulation(num_envs=n, cfg=cfg, model=m, device=device)
            self.q, self.dq, self.u = (
                x[:]
                for x in (self.sim.data.qpos, self.sim.data.qvel, self.sim.data.ctrl)
            )
            w = self.sim.wp_data
            self.pairs = wp.to_torch(w.contact.geom)
            self.world = wp.to_torch(w.contact.worldid)
            self.dist = wp.to_torch(w.contact.dist)
            self.count = wp.to_torch(w.nacon).reshape(-1)[0]
            self.slots = torch.arange(len(self.world), device=device)
            self.table = torch.tensor(table, device=device)
        else:
            self.data = [mj.MjData(m) for _ in range(n)]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def relative(self, s):
        tips = self.fk(s[..., 7:23])
        theta = s[..., 48, None] * 0.5
        z = torch.zeros_like(theta)
        q = torch.cat([theta.cos(), z, theta.sin(), z], -1)

        def rotate(f, q, v):
            return f(
                q.unsqueeze(-2).expand(*v.shape[:-1], 4).reshape(-1, 4),
                v.reshape(-1, 3),
            ).reshape_as(v)

        tips = (
            rotate(quat_apply, q, tips - self.pivot) + self.pivot + s[..., None, 45:48]
        )
        return rotate(quat_apply_inverse, s[..., 3:7], tips - s[..., None, :3])

    def bound(self, a, prev, older):
        if self.mobile:
            v = prev[..., 16:] - older[..., 16:]
            change = (
                (a[..., 16:] - prev[..., 16:])
                .clamp(v - self.dv, v + self.dv)
                .clamp(-self.v, self.v)
            )
            a = torch.cat([a[..., :16], prev[..., 16:] + change], -1)
        return a.clamp(self.low, self.high)

    def state(self):
        if self.use_warp:
            q, dq = self.q, self.dq
        else:
            q, dq = (
                self.tensor(np.stack([getattr(d, k) for d in self.data]))
                for k in ("qpos", "qvel")
            )
        pad = q.new_zeros(self.n, 4)
        return torch.cat(
            [
                q[:, -7:],
                q[:, -23:-7],
                dq[:, -6:-3],
                quat_apply(q[:, -4:], dq[:, -3:]),
                dq[:, -22:-6],
                q[:, :4] if self.mobile else pad,
                dq[:, :4] if self.mobile else pad,
            ],
            -1,
        )

    def contacts(self):
        if self.use_warp:
            pair = self.table[self.pairs.long().clamp(0, len(self.table) - 1)]
            a, b = pair.unbind(-1)
            ok = ((a < 0) ^ (b < 0)) & (self.dist <= 0) & (self.slots < self.count)
            idx = self.world.long().clamp(
                0, self.n - 1
            ) * self.channels + torch.maximum(a, b).clamp_min(0)
            counts = torch.zeros(
                self.n * self.channels, device=self.device, dtype=torch.long
            )
            counts.index_add_(0, idx, ok.long())
            labels = (counts.view(-1, self.channels) > 0).float()
        else:
            result = np.zeros((self.n, self.channels), np.float32)
            for row, d in zip(result, self.data, strict=True):
                pair = self.table[d.contact.geom[d.contact.dist <= 0]]
                a, b = pair.T
                row[np.maximum(a, b)[(a < 0) ^ (b < 0)]] = 1
            labels = self.tensor(result)
        if self.finger_flip:
            self.palm = labels[:, 5].bool()
            labels = torch.cat([labels[:, :4], labels[:, 4:].amax(1, keepdim=True)], 1)
        return labels

    def reset(self, seed, nominal=False):
        g = torch.Generator(device=self.device).manual_seed(seed)
        ids = torch.arange(self.n, device=self.device) % len(self.poses)
        q = self.poses[ids].clone()
        u = self.ctrl[ids]
        if not nominal:
            jitter = torch.randn(self.n, 16, generator=g, device=self.device) * 0.0015
            q[:, -23:-7] += jitter
        if self.use_warp:
            self.sim.reset()
            self.q.copy_(q)
            self.dq.zero_()
            self.u.copy_(u[:, : self.model.nu])
            self.sim.forward()
            for _ in range(100):
                self.sim.step()
        else:
            for d, x, y in zip(self.data, q.numpy(), u.numpy(), strict=True):
                mj.mj_resetData(self.model, d)
                d.qpos[:] = x
                d.ctrl[:] = y[: self.model.nu]
                mj.mj_step(self.model, d, nstep=100)
        s, c = self.state(), self.contacts()
        ok = (
            (c.sum(-1) > 0)
            & ((s[:, :3] - q[:, -7:-4]).norm(dim=-1) < 0.007)
            & (s[:, 23:26].norm(dim=-1) < 0.06)
            & (s[:, 26:29].norm(dim=-1) < 1.5)
        )
        finite = torch.isfinite(s).all(-1)
        ok = ok & finite
        if self.finger_flip:
            ok = ok & ~self.palm & (c[:, :4].sum(-1) >= 2)
        if not ok.any():
            raise RuntimeError(f"No valid {self.name} resets for seed {seed}")
        if not finite.all():
            # Padding only. Invalid slots never count as starts or enter replay.
            print(
                f"Rejected {int((~finite).sum())} nonfinite {self.name} resets, seed={seed}",
                flush=True,
            )
            s = torch.where(finite[:, None], s, s[ok][0])
        self.reset_ok = ok
        return s, c, u, ok

    def step(self, a):
        u = a[:, : self.model.nu]
        if self.use_warp:
            self.u.copy_(u)
        else:
            for d, y in zip(self.data, u.numpy(), strict=True):
                d.ctrl[:] = y
        # A 50 Hz sample alone misses short impacts during a toss.
        touched = None
        trace = self.name == "cube"
        for k in range(10 if trace or self.use_warp else 1):
            if self.use_warp:
                self.sim.step()
            else:
                for d in self.data:
                    mj.mj_step(self.model, d, nstep=1 if trace else 10)
            if trace or not self.use_warp or k == 9:
                c = self.contacts()
                touched = c if touched is None else torch.maximum(touched, c)
                if self.finger_flip:
                    tips = c[:, :4].sum(-1)
                    self.palm_touch = (
                        self.palm if k == 0 else self.palm_touch | self.palm
                    )
                    self.min_tips = (
                        tips if k == 0 else torch.minimum(self.min_tips, tips)
                    )
        s = self.state()
        # A rejected simulator slot can stay nonfinite until the next reset.
        s = torch.where(self.reset_ok[:, None], s, torch.zeros_like(s))
        return s, c, touched
