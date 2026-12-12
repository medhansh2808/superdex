"""Hand-cube representation and differentiable task objectives.

The same ``reward`` function scores simulator transitions (evaluation, logging)
and world-model transitions (BPTT), so the two objectives are identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from supermimic.representations import GenCoordRepresentation
from supermimic.utils.gencoord_helpers import decompose_rep_state
from supermimic.utils.helpers import quat_integrate

from superdex.hand import ANGVEL, NUM_JOINTS, POS, QUAT


# ------------------------------------------------------------------ quaternions
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack((w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2), -1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def rotation_6d(q: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix: continuous, no double cover."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y),
                        2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)), -1)


def yaw_delta(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """World-z component of the rotation from q0 to q1 (rad), sign-safe."""
    rel = quat_mul(q1, quat_conj(q0))
    rel = torch.where(rel[..., :1] < 0, -rel, rel)
    return 2 * torch.atan2(rel[..., 3], rel[..., 0].clamp_min(1e-6))


def tilt(q: torch.Tensor) -> torch.Tensor:
    """Angle between the cube's nearest face normal and world up (rad)."""
    r = rotation_6d(q)
    third = torch.linalg.cross(r[..., :3], r[..., 3:])
    up = torch.stack((r[..., 2], r[..., 5], third[..., 2]), -1).abs().amax(-1)
    return torch.acos(up.clamp(max=1 - 1e-6))


# --------------------------------------------------------------- representation
class HandCubeRepresentation(GenCoordRepresentation):
    """GenCoord with the cube as the free root, plus its absolute pose features.

    Adaptations of SuperMimic's GenCoordRepresentation (all measured, see RESEARCH_LOG):
    * The palm is fixed in the world, so cube xy and orientation relative to the
      hand are inputs; orientation as a continuous 6D rotation, not a quaternion.
    * ``displacement=True``: besides the velocity deltas [dv_b, dw_b, dvj], the network
      predicts residuals [e_v, e_w, e_j] on the *average* velocity used to integrate
      poses over the control step: pos += R(q) (v_b + c dv_b + e_v) dt, etc. With e = 0
      this is exactly SuperMimic's semi-implicit update. At 10 contact substeps per
      control step, endpoint velocities do not determine the displacement (oracle
      deltas through the upstream update are barely better than "no motion").
      Endpoint cube velocities are then supervised directly (cube_linvel/angvel).
    """

    def __init__(self, default_pose: torch.Tensor, dt: float, decimation: int,
                 displacement: bool = True) -> None:
        super().__init__(NUM_JOINTS, default_pose)
        self.dt = dt
        self.substep_coeff = (decimation + 1) / (2 * decimation)
        self.displacement = displacement
        self._base_dim = self.rep_state_dim
        self.rep_state_dim += 2 + 6
        if displacement:
            self.prediction_dim = 2 * (6 + NUM_JOINTS)
            self.LOSS_WEIGHT_CONFIG = {**GenCoordRepresentation.LOSS_WEIGHT_CONFIG,
                                       "cube_linvel": "nominal_error_body_vel",
                                       "cube_angvel": "nominal_error_body_avel"}

    def _extra(self, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        return torch.cat((pos[..., :2], rotation_6d(quat)), -1)

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        return torch.cat((super().represent(full_state),
                          self._extra(full_state[..., POS], full_state[..., QUAT])), -1)

    def apply_prediction(self, aux_state, curr_rep_state, prediction, dt):
        if not self.displacement:
            aux, rep = super().apply_prediction(aux_state, curr_rep_state[..., : self._base_dim], prediction, dt)
            return aux, torch.cat((rep, self._extra(aux[..., :3], aux[..., 3:7])), -1)
        n, c = NUM_JOINTS, self.substep_coeff
        _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state[..., : self._base_dim])
        dv, dw, dvj = prediction[..., 0:3], prediction[..., 3:6], prediction[..., 6:6 + n]
        e = prediction[..., 6 + n:]
        ev, ew, ej = e[..., 0:3], e[..., 3:6], e[..., 6:6 + n]
        pos, quat = aux_state[..., :3], aux_state[..., 3:7]
        v_global = quat_apply(quat, v_b + dv)
        w_global = quat_apply(quat, w_b + dw)
        next_pos = pos + quat_apply(quat, v_b + c * dv + ev) * dt
        next_quat = quat_integrate(quat, quat_apply(quat, w_b + c * dw + ew), dt)
        next_qj = qj + (vj + c * dvj + ej) * dt
        down = torch.zeros_like(v_global)
        down[..., 2] = -1.0
        rep = torch.cat([next_pos[..., 2:3], quat_apply_inverse(next_quat, down),
                         quat_apply_inverse(next_quat, v_global), quat_apply_inverse(next_quat, w_global),
                         next_qj, vj + dvj, self._extra(next_pos, next_quat)], -1)
        return torch.cat([next_pos, next_quat], -1), rep

    def reconstruct_full_state(self, aux_state, rep_state):
        return super().reconstruct_full_state(aux_state, rep_state[..., : self._base_dim])

    def loss_blocks(self, rep_state, aux_state):
        blocks = super().loss_blocks(rep_state[..., : self._base_dim], aux_state)
        if self.displacement:
            _, _, v_b, w_b, _, _ = decompose_rep_state(rep_state[..., : self._base_dim])
            blocks["cube_linvel"] = v_b
            blocks["cube_angvel"] = w_b
        return blocks


# ----------------------------------------------------------------------- tasks
@dataclass
class YawCfg:
    """Continuous yaw rotation of a cube resting on a palm-up hand.

    Goal: direction d in {-1, +1}. Per-second reward:
      w_rot * clip(d * yaw_rate / target_rate, -1, 1) + alive
      - w_xy * xy drift / lost_xy - w_tilt * tilt^2 - w_act * |a|^2 - w_rate * |a - a_prev|^2
      - w_excess * sum(relu(|a| - 1)^2)
    """

    target_rate: float = 1.0  # rad/s at which the rotation term saturates
    w_rot: float = 1.0
    alive: float = 0.5
    w_xy: float = 0.5
    w_tilt: float = 0.5
    w_act: float = 0.02
    w_rate: float = 1.0  # E5: 0.1 lets high-frequency chatter lose the cube
    w_excess: float = 1.0
    max_action_change: float = 0.0  # optional normalized target slew limit per tick
    w_drop: float = 0.5  # one-time loss cost, in return units
    termination_softness: float = 0.1
    direction: float = 0.0  # 0: sample +-1 per episode; +1 / -1: single fixed direction


class YawTask:
    name = "yaw"
    goal_dim = 1

    def __init__(self, cfg: YawCfg, env) -> None:
        self.cfg = cfg
        self.dt = env.dt
        self.centre = env.centre.clone()
        self.lost_xy = env.cfg.lost_xy
        self.lost_drop = env.cfg.lost_drop
        self.max_step_reward = (cfg.w_rot + cfg.alive) * self.dt
        self.low, self.high = env.action_bounds(self.centre.device)

    def to(self, device) -> "YawTask":
        """Keep constants on the learner device (CUDA-graph capture forbids host copies)."""
        self.centre = self.centre.to(device)
        self.low, self.high = self.low.to(device), self.high.to(device)
        return self

    def bound_action(self, action):
        return action.clamp(self.low, self.high)

    def command(self, action, prev):
        limit = self.cfg.max_action_change
        if limit > 0:
            action = prev + limit * torch.tanh((action - prev) / limit)
        return self.bound_action(action)

    def lost_error(self, state: torch.Tensor) -> torch.Tensor:
        """>1 means the cube left the hand; same rule as HandCube.lost_error."""
        c = self.centre if self.centre.device == state.device else self.centre.to(state.device)
        xy = torch.linalg.vector_norm(state[..., 0:2] - c[0:2], dim=-1) / self.lost_xy
        return torch.maximum(xy, (c[2] - state[..., 2]) / self.lost_drop)

    def sample_goals(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        if self.cfg.direction:
            return self.centre.new_full((n, 1), float(self.cfg.direction))
        return torch.randint(0, 2, (n, 1), generator=generator, device=self.centre.device).float() * 2 - 1

    def eval_goals(self, n: int) -> torch.Tensor:
        if self.cfg.direction:
            return self.centre.new_full((n, 1), float(self.cfg.direction))
        return torch.where(torch.arange(n, device=self.centre.device) % 2 == 0, 1.0, -1.0)[:, None]

    def terms(self, state, next_state, action, prev_action, goal) -> dict[str, torch.Tensor]:
        c = self.cfg
        rate = yaw_delta(state[..., QUAT], next_state[..., QUAT]) / self.dt
        signed = rate * goal[..., 0]
        lost = self.lost_error(next_state)
        ctr = self.centre if self.centre.device == state.device else self.centre.to(state.device)
        drift = (ctr[:2] - next_state[..., :2]).norm(dim=-1)
        return {
            "signed_rate": signed,
            "rotation": c.w_rot * (signed / c.target_rate).clamp(-1, 1),
            "xy": -c.w_xy * drift / self.lost_xy,
            "tilt": -c.w_tilt * tilt(next_state[..., QUAT]).square(),
            "action": -c.w_act * action.square().mean(-1),
            "action_rate": -c.w_rate * (action - prev_action).square().mean(-1),
            "excess": -c.w_excess * torch.relu(action.abs() - 1).square().sum(-1),
            "lost": lost,
        }

    def reward(self, state, next_state, action, prev_action, goal, *, imagined: bool):
        """Return (dt-scaled reward, termination probability)."""
        t = self.terms(state, next_state, action, prev_action, goal)
        per_second = (t["rotation"] + self.cfg.alive + t["xy"] + t["tilt"]
                      + t["action"] + t["action_rate"] + t["excess"])
        if imagined:
            done = torch.sigmoid((t["lost"] - 1) / self.cfg.termination_softness)
        else:
            done = (t["lost"] > 1).float()
        return self.dt * (per_second - t["rotation"] * done) - self.cfg.w_drop * done, done


def check_reward(task: YawTask, rest_state: torch.Tensor) -> None:
    """Reward prefers commanded rotation, and real and soft terminations agree."""
    s = rest_state[None].repeat(2, 1)
    goal = s.new_tensor([[1.0], [-1.0]])
    turned = s.clone()
    half = math.radians(1.0) / 2
    rot = s.new_tensor([math.cos(half), 0, 0, math.sin(half)])
    turned[:, QUAT] = quat_mul(rot.expand(2, 4), s[:, QUAT])
    a = s.new_zeros(2, NUM_JOINTS)
    r, _ = task.reward(s, turned, a, a, goal, imagined=False)
    assert r[0] > r[1], "positive command must prefer counter-clockwise yaw"
    assert abs(yaw_delta(s[:, QUAT], turned[:, QUAT])[0].item() - math.radians(1.0)) < 1e-4
    lost = s.clone()
    lost[:, 2] -= 0.1
    _, d_real = task.reward(s, lost, a, a, goal, imagined=False)
    _, d_soft = task.reward(s, lost, a, a, goal, imagined=True)
    assert (d_real == 1).all() and (d_soft > 0.99).all()
    _, d0 = task.reward(s, s, a, a, goal, imagined=True)
    assert (d0 < 1e-3).all()
    assert ANGVEL.stop <= s.shape[-1]
