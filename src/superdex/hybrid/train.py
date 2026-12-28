"""Run at episode boundaries so a restart never needs a partial simulator restore."""

import json
import subprocess
import time
from dataclasses import asdict

import mujoco
import numpy as np
import torch

from superdex.checkpoint import atomic_save
from superdex.learn import seed_everything

from .control import Control, Episodes
from .reference import generate, geometry
from .rollout import alignment, clock, collect, model_errors
from .scene import optimize_interval, scene


class Log:
    def __init__(self, out):
        self.out = out
        self.begin = time.monotonic()
        self.elapsed = 0.0

    def __call__(self, stage, **data):
        row = dict(
            stage=stage, elapsed_s=time.monotonic() - self.begin + self.elapsed, **data
        )
        if torch.cuda.is_initialized():
            row.update(
                peak_torch_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                free_mib=round(torch.cuda.mem_get_info()[0] / 2**20),
            )
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (self.out / "metrics.jsonl").open("a") as f:
            print(line, file=f)


def weights(c):
    return {
        name: getattr(c, name).state_dict() for name in ("actor", "critic", "dynamics")
    }


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def restore(c, buf, saved):
    if geometry(c.env) != saved["reference"]["meta"]["sim"]:
        raise ValueError("Checkpoint physics differ from current simulator")
    for name in weights(c):
        getattr(c, name).load_state_dict(saved[name])
    if buf is None:
        return
    device = c.cfg.device
    for opt, state in zip(c.optimizers, saved["optimizers"], strict=True):
        opt.load_state_dict(state)
        for group in opt.param_groups:
            if torch.is_tensor(group["lr"]):
                group["lr"] = group["lr"].to(device)
    for ep in saved["episodes"]:
        buf.add({k: v.to(device) for k, v in ep.items()})
    buf.cursor = saved["cursor"]
    torch.set_rng_state(saved["rng"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"], device)


def video(ep, env, out, log):
    import imageio_ffmpeg

    from .scene import model50

    model = model50()
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = env.origin[:3].cpu().numpy()
    cam.distance, cam.azimuth, cam.elevation = 0.34, 130, -25
    model.vis.headlight.ambient[:] = 0.65
    try:
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for value, label in ((True, "success"), (False, "failure")):
                ids = (ep["success"] == value).nonzero().flatten()
                if not len(ids):
                    continue
                index = int(ids[0])
                writer = imageio_ffmpeg.write_frames(
                    str(out / f"{label}-{index}.mp4"),
                    (640, 480),
                    fps=50,
                    codec="libx264",
                )
                writer.send(None)
                try:
                    for s in ep["state"][index].cpu().numpy():
                        data.qpos[:16], data.qpos[16:] = s[7:23], s[:7]
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera=cam)
                        writer.send(np.ascontiguousarray(renderer.render()))
                finally:
                    writer.close()
                log("video", label=label, world=index)
    except Exception as exc:  # noqa: BLE001 - optional headless renderer plugin errors
        log("video_unavailable", reason=str(exc))


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    for panel, key in zip(
        ax.flat, ["success", "signed_deg", "simulator_return", "return_mae"]
    ):
        rows = [x for x in data if x["stage"] == "validation" and key in x]
        panel.plot([x["epoch"] for x in rows], [x[key] for x in rows], "o-")
        panel.set(xlabel="Epoch", title=key)
    fig.tight_layout()
    fig.savefig(out / "progress.png")
    plt.close(fig)


def update(c, buf, count, actor=False):
    cfg = c.cfg
    batch = cfg.actor_batch if actor else cfg.model_batch
    h = cfg.horizon if actor else cfg.model_horizon
    learner = c.policy if actor else c.world
    start = clock(cfg.device)
    for _ in range(count):
        stats = learner.update([buf.draw(h, batch, actor)])
    seconds = clock(cfg.device) - start
    stats = {k: float(v) for k, v in stats.items()}
    if actor:
        stats["actor_loss"] = -stats["Policy/reward"] * cfg.horizon * c.env.dt
    else:
        grads = [p.grad.norm() for p in c.dynamics.parameters() if p.grad is not None]
        stats["model_grad_clipped"] = float(torch.stack(grads).norm())
    return dict(updates=count, seconds=seconds, updates_s=count / seconds, **stats)


def warm_critic(c, ep):
    """Fit discounted Monte Carlo targets from initial simulator exploration only."""
    from supermimic.learners.learner_utils import _optimize_step

    with torch.no_grad():
        returns = ep["reward"].clone()
        for i in reversed(range(returns.size(1) - 1)):
            # Padded rewards vanish after the measured drop or the finite task horizon.
            returns[:, i].add_(returns[:, i + 1], alpha=c.policy.cfg.gamma)
        valid = ep["valid"].nonzero()
        ids = torch.randint(
            len(valid), (c.cfg.critic_warmup, c.cfg.actor_batch), device=valid.device
        )
    losses = []
    for batch in ids.unbind():
        r, t = valid[batch].unbind(1)
        prev = ep["action"][r, (t - 1).clamp_min(0)] * (t > 0)[:, None]
        obs = c.observe(ep["state"][r, t], prev, t, ep["direction"][r], ep["yaw"][r, t])
        loss = (c.critic(obs["critic"]).squeeze(-1) - returns[r, t]).square().mean()
        _optimize_step(
            c.policy.critic_optimizers, loss, c.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return float(torch.stack(losses).mean())


def verify_bptt(c, buf):
    cfg = c.cfg
    start = buf.draw(cfg.horizon, cfg.actor_batch, True)
    c.reset(start)
    a = torch.zeros_like(start["prev"], requires_grad=True)
    for i in range(cfg.horizon):
        c.step(a if i == 0 else torch.zeros_like(a))
    # Use object coordinates only. No direct action costs or critic shortcuts.
    grad = torch.autograd.grad(c.current[0][:, :7].sum(), a)[0]
    if not grad.isfinite().all() or grad.norm() == 0:
        raise FloatingPointError("No usable BPTT path to object pose")
    return float(grad.norm())


def run(cfg, out, root, saved=None, evaluate=False):
    log = Log(out)
    seed_everything(cfg.seed)
    torch.compiler.set_stance(
        "force_eager"
        if cfg.device == "cpu" or cfg.eager or cfg.variant != "E"
        else "default"
    )
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = asdict(cfg)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log(
        "config",
        directory=str(out),
        git=sha,
        torch=str(torch.__version__),
        mujoco=mujoco.__version__,
        **config,
    )
    ref = saved["reference"] if saved else generate(cfg, root, log)
    atomic_save(ref, out / "reference.pt")
    env = scene(cfg.eval_envs if evaluate else cfg.num_envs, cfg.device)
    val = env if evaluate else scene(cfg.eval_envs, cfg.device)
    if not evaluate and cfg.variant == "E" and not cfg.eager:
        optimize_interval(env, log)
    c = Control(env, cfg, ref)
    buf = Episodes(cfg)
    baseline = cfg.variant in ("B", "C")
    if not saved and c.residual:
        _, metrics = collect(c, val, 910001, script=True)
        log("script_validation", **metrics)

    best = None
    epoch = samples = 0

    def inference():
        return dict(
            config=config,
            git=sha,
            epoch=epoch,
            reference=ref,
            samples=samples,
            **weights(c),
        )

    def checkpoint():
        data = dict(
            **inference(),
            best=best,
            cursor=buf.cursor,
            episodes=buf.data,
            optimizers=[o.state_dict() for o in c.optimizers],
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if cfg.device.startswith("cuda") else None,
            elapsed=time.monotonic() - log.begin + log.elapsed,
        )
        atomic_save(data, out / "latest.pt")
        log("checkpoint", epoch=epoch, samples=samples, path=str(out / "latest.pt"))

    def validate():
        nonlocal best
        ep, metrics = collect(c, val, 910001)
        diagnostics = {} if baseline else model_errors(c, ep)
        log("validation", epoch=epoch, samples=samples, **metrics, **diagnostics)
        if epoch == 0 and not saved and c.residual and metrics["residual_rms"] > 1e-6:
            raise RuntimeError("Residual initialization changed reference commands")
        rank = (
            metrics["success"],
            -metrics["drop"],
            metrics["hold_s"],
            metrics["signed_deg"]
            if cfg.task == "continuous"
            else -metrics["orientation_deg"],
        )
        if best is None or rank > best:
            best = rank
            atomic_save(inference(), out / "best.pt")
        plot(out)

    def aggregate(ep):
        nonlocal samples
        samples += 250 * cfg.num_envs
        buf.add(ep)
        valid = ep["valid"]
        if not cfg.freeze_world:
            c.world.update_normalization(
                ep["state"][:, :-1][valid], ep["action"][valid]
            )

    def test():
        split_seed = 920003 if cfg.smoke else 920002
        ep, r = collect(c, val, split_seed)
        if c.residual:
            reference, stats = collect(c, val, split_seed, script=True)
            log("script_test", **stats)
            good, base = ep["success"], reference["success"]
            log(
                "paired_test",
                gained=int((good & ~base).sum()),
                lost=int((base & ~good).sum()),
                delta=r["success"] - stats["success"],
            )
            atomic_save(reference, out / "script_test.pt")
        log(
            "test",
            epoch=epoch,
            samples=samples,
            **r,
            **({} if baseline else model_errors(c, ep)),
        )
        atomic_save(ep, out / "test.pt")
        if cfg.video:
            video(ep, val, out, log)
        return r

    if saved:
        epoch, samples = saved["epoch"], saved["samples"]
        restore(c, None if evaluate else buf, saved)
        if evaluate:
            return test()
        log.elapsed = saved["elapsed"]
        best = saved["best"]
        log("resumed", epoch=epoch, samples=samples)
        del saved
    elif baseline:
        validate()
        return test()
    else:
        if cfg.world_init:
            prior = load(cfg.world_init)
            if prior["reference"]["meta"]["sim"] != geometry(env):
                raise ValueError("Incompatible pretrained dynamics")
            c.dynamics.load_state_dict(prior["dynamics"])
            del prior
        ep, r = collect(c, env, cfg.seed, train=True, script=c.residual)
        aggregate(ep)
        log("initial_collection", samples=samples, **r)
        if not cfg.freeze_world:
            log("pretraining", **update(c, buf, cfg.pretrain))
        c.actor.train()
        with torch.no_grad():
            c.actor.update_normalization(
                c.reset(buf.draw(cfg.horizon, cfg.actor_batch, True))
            )
        if cfg.critic_warmup:
            log("critic_warmup", updates=cfg.critic_warmup, mse=warm_critic(c, ep))
        log("gradient", pose_bptt=verify_bptt(c, buf), **alignment(c, val, 910001))
        validate()
        checkpoint()
    next_epoch = epoch + 1
    for epoch in range(next_epoch, cfg.epochs + 1):
        before = (
            [
                torch.cat([p.detach().flatten() for p in m.parameters()])
                for m in (c.actor, c.critic, c.dynamics)
            ]
            if cfg.smoke
            else []
        )
        log("actor", epoch=epoch, **update(c, buf, cfg.actor_updates, True))
        ep, r = collect(c, env, cfg.seed + epoch, train=True)
        aggregate(ep)
        log("collection", epoch=epoch, samples=samples, **r)
        if not cfg.freeze_world:
            log("world", epoch=epoch, **update(c, buf, cfg.wm_updates))
        if cfg.smoke:
            for old, m in zip(before, (c.actor, c.critic, c.dynamics), strict=True):
                now = torch.cat([p.detach().flatten() for p in m.parameters()])
                if not now.isfinite().all() or torch.equal(now, old) != (
                    m is c.dynamics and cfg.freeze_world
                ):
                    raise RuntimeError(
                        f"Unexpected parameter update in {type(m).__name__}"
                    )
        if epoch <= 2 or epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            validate()
            checkpoint()
    selected = load(out / "best.pt")
    restore(c, None, selected)
    epoch = selected["epoch"]
    log("selected", epoch=epoch, path=str(out / "best.pt"))
    return test()
