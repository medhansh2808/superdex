"""Measure only the visible device. Respect both a free-memory reserve and a process cap."""

import gc
from dataclasses import replace

import torch

from superdex.learn import seed_everything

from .control import Control, Episodes
from .rollout import clock, start_turn, train_shifts
from .scene import Tips, scene, witness
from .train import update

GB = 2**30


def verify(device, reserve, limit):
    if device == "cpu":
        print("Native CPU MuJoCo, no GPU measurements")
        return 0
    import warp as wp

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Use --smoke --device cpu for native validation"
        )
    free, total = torch.cuda.mem_get_info()
    allowance = min(free - reserve * GB, (limit or 14) * GB)
    if allowance < 2 * GB:
        raise RuntimeError(
            f"Insufficient free VRAM after reserving {reserve} GiB. Retry when free."
        )
    torch.cuda.set_per_process_memory_fraction(allowance / total)
    wp.init()
    if not wp.is_cuda_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Warp CUDA and BF16 required")
    torch.testing.assert_close(
        torch.ones(8, device=device) @ torch.ones(8, device=device),
        torch.tensor(8.0, device=device),
    )
    print(
        f"{torch.cuda.get_device_name()} | {free / GB:.2f} GiB free | target {allowance / GB:.2f} GiB | reserve {reserve:g} GiB"
    )
    return allowance


def trial(cfg, n, b, log):
    device = cfg.device
    env = scene(n, device)

    def timed(fn):
        then = clock(device)
        result = fn()
        return result, (clock(device) - then) * 1000

    actions = witness().to(device)
    (s, a, stable), reset = timed(lambda: start_turn(env, train_shifts(n)))
    if not stable.any():
        raise RuntimeError("No stable initial grasp in benchmark")
    turns = max(cfg.horizon, cfg.model_horizon, 12)
    frames = [s]
    tips = [env.fingertip_contacts()]
    durations = []
    for command in actions[:turns]:
        frame, ms = timed(lambda command=command: env.step(command.expand(n, -1)))
        frames.append(frame)
        hits, query = timed(env.fingertip_contacts)
        tips.append(hits)
        durations.append((ms, query))
    steps, contacts = (sum(seq) / len(seq) for seq in zip(*durations[2:]))
    states = torch.stack(frames, 1)
    if not torch.isfinite(states).all():
        raise FloatingPointError("Unstable trajectory")
    q = states[:, -1, 7:23]
    fast = Tips(env.model, device)
    slow = Tips(env.model, device, False)
    torch.testing.assert_close(fast(q), slow(q), atol=1e-6, rtol=1e-5)
    _, fk = timed(lambda: fast(q))
    _, old = timed(lambda: slow(q))
    # Actual fit, actor and critic updates on measured transitions, discarded before training.
    config = replace(
        cfg, num_envs=n, actor_batch=b, model_batch=b, eager=True, variant="E"
    )
    c = Control(
        env,
        config,
        {"action": actions, "q": states[0, 1:, 7:23].repeat(200 // turns + 1, 1)[:200]},
    )
    d = s.new_ones(n)
    phase = torch.zeros_like(env.ids)
    _, obs = timed(lambda: c.observe(s, a, phase, d, d * 0))
    _, reward = timed(lambda: c.reward(s, frames[1], a, a, phase, d, False))
    cmds = env.bound_action(actions[:turns, None].expand(-1, n, -1)).transpose(0, 1)
    drop = env.drop_error(states[:, 1:]) > 1
    valid = stable[:, None] & (
        torch.nn.functional.pad(drop[:, :-1], (1, 0)).cumsum(1) == 0
    )
    buf = Episodes(config)
    buf.add(
        {
            "state": states,
            "action": cmds,
            "valid": valid,
            "drop": drop,
            "tips": torch.stack(tips, 1),
            "success": torch.zeros_like(stable),
            "direction": d,
            "yaw": states.new_zeros(n, turns + 1),
        }
    )
    c.world.update_normalization(states[:, :-1][valid], cmds[valid])
    start = buf.draw(config.horizon, b, True)
    c.actor.update_normalization(c.reset(start))
    update(c, buf, 1)
    _, sample = timed(lambda: buf.draw(config.model_horizon, b))
    wm = update(c, buf, 2)["updates_s"]
    update(c, buf, 1, True)

    def imagine():
        view = c.reset(start)
        total = 0
        for _ in range(cfg.horizon):
            view, r, _ = c.step(c.actor(view))
            total = total + r.mean()
        return total

    ret, forward = timed(imagine)
    _, back = timed(ret.backward)
    ac = update(c, buf, 1, True)["updates_s"]
    _, sync = timed(lambda: None)
    steps_per_s = n * 1000 / (steps + contacts)
    log(
        "profile",
        num_envs=n,
        batch=b,
        steps_s=steps_per_s,
        physics_including_collision_ms=steps,
        contact_query_ms=contacts,
        reset_with_hold_ms=reset,
        observation_ms=obs,
        reward_ms=reward,
        replay_ms=sample,
        model_updates_s=wm,
        imagine_ms=forward,
        actor_backward_ms=back,
        actor_critic_updates_s=ac,
        sync_ms=sync,
        parallel_fk_ms=fk,
        serial_fk_ms=old,
    )
    return steps_per_s, b * wm, b * ac


def choose(cfg, budget, reserve, requested, log):
    torch.compiler.set_stance("force_eager")
    seed_everything(cfg.seed)
    gpu = cfg.device.startswith("cuda")
    options = (
        [requested] if requested else ([64, 128, 256, 512, 1024] if gpu else [4, 8])
    )
    results = []
    cap = budget
    for n in options:
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
            cap = min(budget, torch.cuda.mem_get_info()[0] - reserve * GB)
            if cap < 2 * GB + n * 3 * 2**20:
                break
        b = min(512, max(64, n)) if gpu else 32
        try:
            speed, wm, ac = trial(cfg, n, b, log)
            results.append((speed, n, wm, ac, b))
            if len(results) > 1 and speed < 0.97 * results[-2][0]:
                break
        except torch.cuda.OutOfMemoryError:
            log("oom_probe", num_envs=n, batch=b)
            break
    if not results:
        raise RuntimeError(
            "No candidate fit safely. Retry with fewer worlds or more free VRAM."
        )
    n = max(results)[1]
    rounds = min(6, max(2, int(cap * 0.07 / (n * 200 * 288)))) if gpu else 3
    return replace(
        cfg,
        num_envs=n,
        model_batch=max(results, key=lambda x: x[2])[4],
        actor_batch=max(results, key=lambda x: x[3])[4],
        replay_rounds=rounds,
    )
