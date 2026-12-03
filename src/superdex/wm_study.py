"""Offline world-model study: does WM accuracy, and the usefulness of its gradients,
depend on the loss scaling and the number of updates?

  python -m superdex.wm_study --out runs/wm-x [--set world.nominal_pos=0.001 ...]

Fits SuperMimic dynamics (official WorldModelLearner) to a fixed random-policy replay,
then reports held-out multi-step accuracy and sim-vs-WM gradient agreement.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.replay_buffer import ReplayBuffer

import superdex.compat  # noqa: F401
from superdex.diagnostics import accuracy, gradients, record
from superdex.hand import HandCube
from superdex.learn import (PRESETS, Collector, Config, Logger, Policy, apply_overrides, make_actor,
                            make_dynamics, make_representation, make_task, replay_schema, world_learner_cfg, seed_everything,
                            to_dict, world_batches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--report-every", type=int, default=1000)
    p.add_argument("--data-steps", type=int, default=500)
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    cfg = Config()
    apply_overrides(cfg, PRESETS["cpu"])
    apply_overrides(cfg, dict(kv.split("=", 1) for kv in args.set))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(to_dict(cfg) | vars(args), indent=2, default=str))
    log = Logger(args.out)
    torch.compiler.set_stance("force_eager")
    seed_everything(cfg.seed)
    env = HandCube(cfg.num_envs, cfg.hand, seed=cfg.seed)
    task = make_task(cfg, env)
    rep = make_representation(env, cfg)
    replay = ReplayBuffer(replay_schema(), args.data_steps, cfg.num_envs)
    states, actions, _, _ = Collector(env, task, rep, cfg, torch.Generator().manual_seed(cfg.seed)).collect(
        args.data_steps, replay, None, cfg.noise_std)
    env.close()
    dyn = make_dynamics(cfg, env, rep)
    w = cfg.world
    learner = WorldModelLearner(dyn, rep, world_learner_cfg(w, 1), device="cpu")
    learner.update_normalization(states, actions)
    actor = make_actor(cfg, rep, task)  # untrained: near-zero actions for gradient probes
    heldout_env = HandCube(64, cfg.hand, seed=cfg.seed + 1)
    S, A, M = record(heldout_env, Policy("random", noise_std=cfg.noise_std, seed=99), task, 64, 4242)
    heldout_env.close()
    t0 = time.time()
    for u in range(1, args.updates + 1):
        stats = learner.update(world_batches(replay, w.horizon, w.batch, 1, "cpu"))
        if u % args.report_every == 0 or u == args.updates:
            dyn.eval()
            acc = accuracy(dyn, rep, S, A, M, horizons=(1, 4, 8, 16, 32))
            grads = {h: gradients(cfg, dyn, rep, actor, horizon=h, starts=8, directions=12) for h in (8, 16)}
            log("wm", update=u, wall_s=time.time() - t0, **{k: v.item() for k, v in stats.items()},
                accuracy=acc, gradients=grads)
            torch.save({"config": to_dict(cfg), "dynamics": dyn.state_dict(), "update": u}, args.out / "world.pt")


if __name__ == "__main__":
    main()
