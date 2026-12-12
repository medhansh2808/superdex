"""Matched-data CPU comparison with b50159a's HandCubeRepresentation and loss."""
import json

import torch
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.replay_buffer import ReplayBuffer
from supermimic.representations import GenCoordRepresentation

from superdex.diagnostics import accuracy, record
from superdex.learn import (Collector, Config, HandCube, Policy, make_dynamics, make_representation,
                            make_task, replay_schema, world_batches, world_learner_cfg)

NUM_ACTIONS, DECIMATION = 16, 10
CUBE_ANGULAR_VELOCITY = slice(26, 29)

class HandCubeRepresentation(GenCoordRepresentation):
    """Treat the cube as the free body in SuperMimic's integrated representation."""

    LOSS_WEIGHT_CONFIG = {
        **GenCoordRepresentation.LOSS_WEIGHT_CONFIG,
        "cube_angular_velocity": "nominal_error_body_avel",
    }

    def __init__(self, joint_targets: torch.Tensor, dt: float, *, angular_velocity_loss: bool = True) -> None:
        super().__init__(NUM_ACTIONS, joint_targets)
        if not angular_velocity_loss:
            self.LOSS_WEIGHT_CONFIG = GenCoordRepresentation.LOSS_WEIGHT_CONFIG
        self.dt = dt
        self.substep_coeff = (DECIMATION + 1) / (2 * DECIMATION)
        self._base_dim = self.rep_state_dim
        # Absolute cube pose matters because the hand is fixed to the world.
        self.rep_state_dim += 7

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        return torch.cat((super().represent(full_state), full_state[..., :7]), dim=-1)

    def apply_prediction(self, aux_state, curr_rep_state, prediction, dt):
        aux, rep = super().apply_prediction(
            aux_state, curr_rep_state[..., : self._base_dim], prediction, dt
        )
        return aux, torch.cat((rep, aux), dim=-1)

    def reconstruct_full_state(self, aux_state, rep_state):
        return super().reconstruct_full_state(aux_state, rep_state[..., : self._base_dim])

    def loss_blocks(self, rep_state, aux_state):
        blocks = super().loss_blocks(rep_state[..., : self._base_dim], aux_state)
        if "cube_angular_velocity" in self.LOSS_WEIGHT_CONFIG:
            full_state = self.reconstruct_full_state(aux_state, rep_state)
            blocks["cube_angular_velocity"] = full_state[..., CUBE_ANGULAR_VELOCITY]
        return blocks


def compare():
    torch.compiler.set_stance("force_eager")
    cfg = Config(num_envs=32)
    cfg.hand.reset_bank = 64
    cfg.world.hidden = (256,) * 3
    cfg.world.horizon, cfg.world.batch = 4, 128
    env = HandCube(32, cfg.hand)
    task = make_task(cfg, env)
    replay = ReplayBuffer(replay_schema(), 192, 32)
    s, a, _, _ = Collector(env, task, None, cfg, torch.Generator().manual_seed(42)).collect(
        192, replay, noise_std=.5)
    env.close()
    test = HandCube(32, cfg.hand, seed=205)
    held = record(test, Policy("random", noise_std=.5, seed=206), task, 128, 205)
    test.close()
    for seed in (42, 43):
        for name in ("main", "v2"):
            torch.manual_seed(seed)
            if name == "main":
                rep = HandCubeRepresentation(torch.Tensor(env.default_pose), env.dt)
                lc = WorldModelLearnerCfg(horizon=4, batch_size=128, num_batches=1, nominal_error_body_avel=1.)
            else:
                rep = make_representation(env, cfg)
                lc = world_learner_cfg(cfg.world, 1)
            model = make_dynamics(cfg, env, rep)
            learner = WorldModelLearner(model, rep, lc, device="cpu")
            learner.update_normalization(s, a)
            torch.manual_seed(seed)
            for batch in world_batches(replay, 4, 128, 320, "cpu"):
                learner.update([batch])
            result = accuracy(model.eval(), rep, *held, horizons=(1, 4, 8))
            print(json.dumps(dict(seed=seed, variant=name, accuracy=result)), flush=True)


if __name__ == "__main__":
    compare()
