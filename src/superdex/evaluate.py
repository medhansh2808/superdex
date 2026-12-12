"""Held-out reset bank, deterministic evaluation and optional videos from measured poses."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
import torch

from superdex.hand import WarpHandCube
from superdex.learn import (Policy, config_from, evaluate, make_actor, make_dynamics,
                            make_env, make_representation, make_task)


def recorder(stack, directory, env):
    import imageio_ffmpeg

    directory.mkdir(parents=True, exist_ok=False)
    env.model.vis.headlight.ambient[:] = .65
    env.model.vis.headlight.diffuse[:] = .85
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    stack.callback(renderer.close)
    frame = mujoco.MjData(env.model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = env.centre.cpu().numpy()
    camera.distance, camera.azimuth, camera.elevation = .32, 115., -62.
    writers = []
    for index in range(min(2, env.num_envs)):
        writer = imageio_ffmpeg.write_frames(str(directory/f"world-{index}.mp4"), (640, 480),
                                             fps=round(1/env.dt), codec="libx264")
        writer.send(None)
        stack.callback(writer.close)
        writers.append(writer)

    def capture(sim):
        poses = (sim._qpos[:len(writers)].cpu().numpy() if isinstance(sim, WarpHandCube)
                 else [d.qpos for d in sim.data[:len(writers)]])
        for pose, writer in zip(poses, writers, strict=True):
            frame.qpos[:] = pose
            mujoco.mj_forward(sim.model, frame)
            renderer.update_scene(frame, camera=camera)
            writer.send(np.ascontiguousarray(renderer.render()))
    return capture


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--video-dir", type=Path)
    p.add_argument("--policy", choices=["actor", "zero", "random"], default="actor")
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = config_from(ck["config"])
    cfg.device = args.device
    with ExitStack() as stack:
        env = make_env(cfg, args.envs, args.seed)
        stack.callback(env.close)
        task = make_task(cfg, env)
        rep = make_representation(env, cfg).to(cfg.device)
        actor, dyn = make_actor(cfg, rep, task), make_dynamics(cfg, env, rep)
        actor.load_state_dict(ck["actor"])
        dyn.load_state_dict(ck["dynamics"])
        policy = Policy(args.policy, actor, rep, task, cfg.device, seed=args.seed)
        capture = recorder(stack, args.video_dir, env) if args.video_dir else None
        result = evaluate(env, task, policy, seed=args.seed, capture=capture,
                          model=(dyn, rep) if args.policy == "actor" else None, horizon=cfg.actor.horizon)
        print(json.dumps(dict(checkpoint=str(args.checkpoint), iteration=ck["iteration"],
                              seed=args.seed, policy=args.policy, envs=args.envs, **result), allow_nan=False))


if __name__ == "__main__":
    main()
