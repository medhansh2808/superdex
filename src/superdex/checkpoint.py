"""Save between collection blocks. Keep full restart state separate from inference weights."""
import os
import random
import tempfile

import numpy as np
import torch


def atomic_save(data, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        try:
            torch.save(data, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(file.name, path)
        finally:
            if os.path.exists(file.name):
                os.unlink(file.name)


FIELDS = ("state", "goal", "prev_action", "noise", "age", "episodes")


def snapshot(c, replay, optimizers):
    physics = c.env.get_physics()
    if isinstance(physics, list):
        physics = torch.from_numpy(np.stack(physics))
    n = replay.num_transitions
    numpy_rng = list(np.random.get_state())
    numpy_rng[1] = numpy_rng[1].tolist()
    return dict(physics=physics, collector={k: getattr(c, k) for k in FIELDS},
                cursor=replay._step, ticks=n,
                replay={k: v[:, :n].cpu().clone() for k, v in replay._storage.items()},
                optimizers=[opt.state_dict() for opt in optimizers],
                numpy=numpy_rng, python=random.getstate(), torch_rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(c.env.device) if c.state.is_cuda else None,
                generator=c.gen.get_state(), resets=c.env.rng.bit_generator.state)


def restore(data, c, replay, optimizers):
    for opt, state in zip(optimizers, data["optimizers"], strict=True):
        opt.load_state_dict(state)
        for group in opt.param_groups:
            if torch.is_tensor(group["lr"]):
                group["lr"] = group["lr"].to(c.env.device)
    n = replay.num_transitions = data["ticks"]
    replay._step = data["cursor"]
    for key, value in data["replay"].items():
        replay._storage[key][:, :n].copy_(value)
    for key in FIELDS:
        getattr(c, key).copy_(data["collector"][key])
    physics = data["physics"]
    state = c.env.set_physics(physics.numpy() if torch.is_tensor(physics) else physics)
    torch.testing.assert_close(state, c.state, atol=1e-5, rtol=1e-5)
    c.env.rng.bit_generator.state = data["resets"]
    c.gen.set_state(data["generator"])
    np.random.set_state(tuple(data["numpy"]))
    random.setstate(data["python"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda"] is not None:
        torch.cuda.set_rng_state(data["cuda"], c.env.device)
