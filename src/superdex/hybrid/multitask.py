"""Five LEAP skills sharing object-conditioned physics and optional policy weights."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import torch

from superdex.checkpoint import atomic_save
from superdex.learn import seed_everything

from .dynamics import Dynamics, fit
from .motions import collect, generate
from .multieval import controls, errors, gallery, gradient_probe, plot, video
from .multipolicy import Policy, make_actor
from .objects import ROOT, properties
from .replay import Replay
from .resources import verify
from .simulator import Simulator
from .skills import GOAL, TASKS, metrics
from .train import Log, load


def resolve(root, path, kind="latest.pt", smoke=False):
    if path in ("latest", "best"):
        if path == "best":
            kind = "best.pt"
        paths = [
            p
            for p in root.glob("*/" + kind)
            if p.parent.name.startswith("smoke-") == smoke
        ]
        if not paths:
            raise FileNotFoundError(f"No matching {kind} in {root}")
        return max(paths, key=lambda x: x.stat().st_mtime_ns)
    path = Path(path)
    return path / kind if path.is_dir() else path


def parse(root):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "generate", "transfer", "evaluate"])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--task", choices=TASKS)
    group.add_argument("--tasks", nargs="+", choices=TASKS)
    group.add_argument("--all", action="store_true")
    p.add_argument("--object", choices=TASKS.values())
    p.add_argument("--device", choices=["cpu", "cuda:0"])
    p.add_argument("--checkpoint")
    p.add_argument("--test-seed", type=int)
    p.add_argument("--resume")
    p.add_argument("--references")
    p.add_argument(
        "--mode", choices=["scratch", "frozen", "finetune", "full"], default="scratch"
    )
    for key in [
        "num-envs",
        "epochs",
        "batch",
        "width",
        "steps",
        "search",
        "seed",
        "pretrain",
        "world-updates",
        "actor-updates",
        "eval-every",
        "horizon",
        "model-horizon",
        "capacity",
    ]:
        p.add_argument("--" + key, type=int)
    for key in ["residual", "lr", "reserve-gb", "vram-budget-gb"]:
        p.add_argument("--" + key, type=float)
    p.add_argument("--independent", action="store_true")
    p.add_argument("--feedback", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--calibration",
        action="store_true",
        help="Replay the exact reference starts separately from test resets",
    )
    p.add_argument(
        "--native-references",
        action="store_true",
        help="Select reference commands on native MuJoCo",
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="Evaluate the final checkpoint on both native reset sets",
    )
    p.add_argument(
        "--wrist-assisted",
        action="store_true",
        help="Use the previous moving mount for cube_flip",
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--warp-cpu",
        action="store_true",
        help="Exercise the Warp simulator without CUDA",
    )
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    if args.calibration and args.command != "evaluate":
        p.error("--calibration belongs to evaluate")
    if args.report and args.command not in ("train", "transfer"):
        p.error("--report requires training")

    def read(name):
        return json.loads((ROOT / f"{name}.json").read_text())

    d = read("multitask")
    d.update(
        mode=args.mode, objects=TASKS.copy(), references=args.references, source=None
    )
    if args.command == "transfer":
        d.update(read("transfer"))
    saved = None
    if args.resume or args.command == "evaluate":
        if args.resume and args.command != "train":
            p.error("--resume belongs to train")
        path = resolve(root, args.resume or args.checkpoint or "best", smoke=args.smoke)
        saved = load(path)
        if saved["version"] != 1:
            p.error("Unsupported checkpoint schema")
        d = saved["cfg"].copy()
        # Original checkpoints predate the fixed-palm finger flip.
        d.setdefault("wrist_assisted", True)
        d.setdefault("feedback", False)
        if args.feedback is not None and args.feedback != d["feedback"]:
            p.error("Feedback mode must match the checkpoint")
        if args.wrist_assisted and not d["wrist_assisted"]:
            p.error("Cannot attach a wrist to a fixed-palm checkpoint")
        d["source"] = str(path)
        if args.command == "evaluate":
            selected = [args.task] if args.task else args.tasks
            if selected:
                if not set(selected).issubset(d["tasks"]):
                    p.error("Requested skill missing from checkpoint")
                d["tasks"] = selected
            d["video"] = not args.no_video
            if args.test_seed is not None:
                d["test_seed"] = args.test_seed
            if args.num_envs:
                d["num_envs"] = args.num_envs
        elif args.epochs is not None:
            d["epochs"] = args.epochs
    else:
        if args.smoke:
            d.update(
                smoke=True,
                num_envs=4,
                epochs=1,
                search=2,
                pretrain=3,
                world_updates=2,
                actor_updates=1,
                batch=8,
                width=128,
                eval_every=1,
            )
        for k in d:
            if getattr(args, k, None) is not None:
                d[k] = getattr(args, k)
        if args.task:
            d["tasks"] = [args.task]
        if args.all:
            d["tasks"] = list(TASKS)
        if args.object:
            if (
                len(d["tasks"]) != 1
                or d["tasks"][0] not in properties(args.object)["skills"]
            ):
                p.error("Specify one compatible task for --object")
            d["objects"][d["tasks"][0]] = args.object
        if args.mode != "scratch":
            if not args.checkpoint:
                p.error("Transfer requires --checkpoint")
            d["source"] = str(resolve(root, args.checkpoint, smoke=args.smoke))
        elif args.checkpoint:
            p.error("Use --resume, evaluate, or select transfer mode")
    if args.device:
        d["device"] = args.device
    d["calibration"] = args.calibration
    d["report"] = args.report
    if not saved:
        d["native_references"] = args.native_references
    if args.warp_cpu:
        if args.device not in (None, "cpu"):
            p.error("--warp-cpu requires a CPU device")
        d["device"] = "cpu"
    d["warp_cpu"] = args.warp_cpu or bool(
        args.resume and not args.device and d.get("warp_cpu")
    )
    if args.no_video:
        d["video"] = False
    for k in ("reserve_gb", "vram_budget_gb"):
        if getattr(args, k) is not None:
            d[k] = getattr(args, k)
    cfg = SimpleNamespace(**d)
    if (
        len(set(cfg.tasks)) != len(cfg.tasks)
        or min(
            cfg.batch,
            cfg.epochs,
            cfg.horizon,
            cfg.model_horizon,
            cfg.eval_every,
            cfg.search,
            cfg.actor_updates,
            cfg.world_updates,
            cfg.pretrain,
            cfg.width,
        )
        <= 0
        or cfg.num_envs < 2
        or cfg.capacity < 2
        or cfg.steps < max(60, cfg.horizon, cfg.model_horizon)
        or cfg.batch * cfg.horizon % 4
        or min(cfg.lr, cfg.residual, cfg.vram_budget_gb) <= 0
        or cfg.reserve_gb < 0
    ):
        p.error(
            "Need unique tasks, positive sizes, >=2 environments and blocks, >=60 steps and batch*horizon divisible by 4"
        )
    return args.command, cfg, saved


def aggregate(stats):
    return {
        key: float(torch.stack([row[key] for row in stats]).mean()) for key in stats[0]
    }


def run(command, cfg, saved, root, out):
    log = Log(out)
    device = cfg.device
    seed_everything(cfg.seed)
    source = load(cfg.source) if cfg.source and not saved else None
    if source:
        cfg.width = source["cfg"]["width"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = dict(
        config=vars(cfg),
        revision=revision,
        torch=str(torch.__version__),
        mujoco=mujoco.__version__,
        out=str(out),
        command=command,
    )
    (out / "config.json").write_text(json.dumps(info, indent=2))
    log("configuration", **info)
    if cfg.warp_cpu:
        log("backend", simulator="MuJoCo Warp CPU")
    else:
        verify(device, cfg.reserve_gb, cfg.vram_budget_gb)
    refs = (
        saved["refs"]
        if saved
        else (
            load(resolve(root, cfg.references, "references.pt", cfg.smoke))
            if cfg.references
            else {}
        )
    )
    envs = {}
    for task in cfg.tasks:
        if device != "cpu" and torch.cuda.mem_get_info()[0] < cfg.reserve_gb * 2**30:
            raise RuntimeError(
                "Shared GPU reserve reached. Lower --num-envs or start later."
            )
        env = envs[task] = Simulator(
            cfg.objects[task],
            task == "cube_flip" and cfg.wrist_assisted,
            1 if cfg.calibration else cfg.num_envs,
            device,
            warp_cpu=cfg.warp_cpu,
        )
        if task not in refs:
            if saved:
                raise ValueError(f"Missing saved reference for {task}")
            if cfg.native_references:
                # Generate once on the authoritative backend. Do not let
                # different world counts change which trajectory is selected.
                ref_env = Simulator(cfg.objects[task], env.mobile, 4, "cpu")
                settings = SimpleNamespace(**(vars(cfg) | {"search": 1}))
                refs[task] = generate(ref_env, task, settings, log)
            else:
                refs[task] = generate(env, task, cfg, log)
        ref = refs[task]
        if cfg.calibration:
            # One real rollout per controller. Never duplicate a nominal start.
            idx = ref.get("grasp", 0)
            env.poses = env.poses[idx : idx + 1]
            env.ctrl = env.ctrl[idx : idx + 1]
        if (
            ref["object"] != env.obj
            or ref["task"] != task
            or ref["delta"].shape != (cfg.steps, 20)
            or not torch.allclose(ref["context"].to(device), env.context)
        ):
            raise ValueError(f"Incompatible {task} reference")
        backend = "warp" if env.use_warp else "native"
        if ref.get("backend", backend) != backend and not saved:
            # Reference commands transfer, contact targets and successors
            # must come from the actual collection backend.
            ref.pop("demonstrations", None)
            log("cross_backend", task=task, reference=ref["backend"], simulator=backend)
        if "demonstrations" in ref:
            ref["demonstrations"] = {
                k: v.to(device) for k, v in ref["demonstrations"].items()
            }
        refs[task] = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in ref.items()
        }
    atomic_save(refs, out / "references.pt")
    if command == "generate":
        return
    model = Dynamics(cfg.width).to(device)
    world_opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
    if source or saved:
        model.load_state_dict((saved or source)["world"])
    if cfg.mode == "frozen":
        model.requires_grad_(False)
    policies, buffers, opts = {}, {}, [world_opt]
    trained_tasks = saved["cfg"]["tasks"] if saved else cfg.tasks
    shared = None if cfg.independent else make_actor(trained_tasks, cfg)
    shared_opts = None
    for task in cfg.tasks:
        actor = shared if shared is not None else make_actor([task], cfg)
        p = policies[task] = Policy(
            task, envs[task], cfg, actor, model, refs[task], shared_opts
        )
        if shared_opts is None:
            opts.extend(p.learner.actor_optimizers)
            if shared is not None:
                shared_opts = p.learner.actor_optimizers
        opts.extend(p.learner.critic_optimizers)
        buffers[task] = Replay(cfg.capacity)
        if saved:
            p.actor.load_state_dict(saved["actor"][task])
            p.critic.load_state_dict(saved["critic"][task])
            p.level = saved["levels"][task]
        elif source and cfg.mode == "full":
            old = source["actor"].get(task, next(iter(source["actor"].values())))
            # New goals keep a fresh encoder. Decoder weights transfer even across skills.
            p.actor.load_state_dict(old, strict=False)
            if task in source["critic"]:
                p.critic.load_state_dict(source["critic"][task])
    samples = 0
    epoch = 0
    best = -float("inf")
    if saved:
        samples, epoch, best = saved["samples"], saved["epoch"], saved["best"]
        if command != "evaluate":
            for opt, state in zip(opts, saved["opts"], strict=True):
                opt.load_state_dict(state)
                for group in opt.param_groups:
                    if torch.is_tensor(group["lr"]):
                        group["lr"] = group["lr"].to(device)
            for task, b in buffers.items():
                for ep in saved["blocks"][task]:
                    b.add({k: v.to(device) for k, v in ep.items()})
                b.cursor = saved["cursor"][task]
            torch.set_rng_state(saved["rng"])
            if device != "cpu" and saved["cuda"] is not None:
                torch.cuda.set_rng_state(saved["cuda"])
            prior = Path(cfg.source).with_name("best.pt")
            if prior.is_file():
                shutil.copyfile(prior, out / ".prior")
                (out / ".prior").replace(out / "best.pt")
            log("resume", epoch=epoch, samples=samples)

    def save(improved):
        data = dict(
            version=1,
            cfg=vars(cfg),
            revision=revision,
            refs=refs,
            world=model.state_dict(),
            actor={k: p.actor.state_dict() for k, p in policies.items()},
            critic={k: p.critic.state_dict() for k, p in policies.items()},
            levels={k: p.level for k, p in policies.items()},
            opts=[opt.state_dict() for opt in opts],
            blocks={k: b.blocks for k, b in buffers.items()},
            cursor={k: b.cursor for k, b in buffers.items()},
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if device != "cpu" else None,
            epoch=epoch,
            samples=samples,
            best=best,
        )
        atomic_save(data, out / "latest.pt")
        if improved:
            atomic_save(data, out / "best.pt")
        log(
            "checkpoint",
            epoch=epoch,
            samples=samples,
            path=str(out / "latest.pt"),
            new_best=improved,
        )

    baseline = {}

    def evaluate(test=False, render=False):
        quality = []
        for task, p in policies.items():
            seed = (
                getattr(cfg, "test_seed", cfg.seed + 2000000)
                if test
                else cfg.seed + 1000000
            )
            if task not in baseline:
                for key, delta in [
                    ("hold", torch.zeros_like(p.delta)),
                    ("script", p.delta),
                ]:
                    ep = collect(
                        p.env,
                        task,
                        cfg.steps,
                        seed,
                        commands=delta[None],
                        nominal=cfg.calibration,
                    )
                    baseline[task] = metrics(ep)
                    log(key, task=task, epoch=epoch, **baseline[task])
                    if render and key == "script":
                        video(p, ep, out, log, key)
            ep = collect(
                p.env, task, cfg.steps, seed, policy=p, nominal=cfg.calibration
            )
            stats = metrics(ep)
            if not stats["valid_starts"]:
                raise RuntimeError(f"No valid validation starts for {task}")
            log(
                "calibration"
                if cfg.calibration
                else ("test" if test else "validation"),
                task=task,
                epoch=epoch,
                samples=samples,
                success_minus_script=stats["success"] - baseline[task]["success"],
                return_minus_script=stats["simulator_return"]
                - baseline[task]["simulator_return"],
                **stats,
                **errors(p, ep),
                **controls(p, ep),
            )
            quality.append(
                stats["success"]
                - 0.25
                * (stats["drop"] + stats["numerical_failures"] / stats["valid_starts"])
                + 0.025 * stats["simulator_return"]
            )
            if render:
                video(p, ep, out, log, "policy")
        return sum(quality) / len(quality)

    if command == "evaluate":
        evaluate(True, cfg.video)
        return

    def gather(p, initial=False):
        nonlocal samples
        begin = time.monotonic()
        ep = collect(
            p.env,
            p.task,
            cfg.steps,
            cfg.seed + epoch + 100,
            commands=p.delta[None] if initial else None,
            policy=None if initial else p,
            explore=True,
            level=p.level,
        )
        b = buffers[p.task]
        new = int(ep["valid"].sum())
        collected = metrics(ep)
        if initial and p.env.use_warp and refs[p.task].get("backend") == "native":
            measured = collect(
                p.env, p.task, cfg.steps, cfg.seed, nominal=True, commands=p.delta[None]
            )
            # Only keep one copy of each nominal grasp, including failures.
            measured = {k: v[: len(p.env.poses)] for k, v in measured.items()}
            log("warp_reference", task=p.task, **metrics(measured))
            new += int(measured["valid"].sum())
            ep = {k: torch.cat([x, measured[k]]) for k, x in ep.items()}
        if initial and "demonstrations" in refs[p.task]:
            demos = refs[p.task]["demonstrations"]
            if "numerical_failure" not in demos:
                demos = demos | {"numerical_failure": torch.zeros_like(demos["stable"])}
            ep = {k: torch.cat([x, demos[k]]) for k, x in ep.items()}
        b.add(ep)
        samples += new
        log(
            "collection",
            epoch=epoch,
            task=p.task,
            samples=samples,
            new_samples=new,
            simulated_per_block=cfg.steps * cfg.num_envs,
            valid_per_s=new / (time.monotonic() - begin),
            level=p.level,
            **collected,
        )
        if not initial and p.level < 1:
            passed = (
                (ep["progress"] >= p.level * GOAL[p.task])
                & ~ep["drop"]
                & ~ep["numerical_failure"]
                & ep["stable"]
            )
            if float(passed.sum() / ep["stable"].sum()) >= 0.2:
                p.level = min(1.0, p.level + 0.25)

    def updates(count, actor=False):
        if cfg.mode == "frozen" and not actor:
            return
        stats = {t: [] for t in policies}
        begin = time.monotonic()
        for j in range(count):
            for t in policies:
                b = buffers[t]
                p = policies[t]
                idx = (epoch + j) % len(b.blocks)
                batch = b.draw(
                    idx, cfg.batch, cfg.horizon if actor else cfg.model_horizon, actor
                )
                if actor:
                    row = p.learner.update([batch])
                else:
                    row = fit(model, world_opt, p.env, batch)
                stats[t].append(row)
        for t in policies:
            vals = aggregate(stats[t])
            log(
                "actor" if actor else "world",
                task=t,
                epoch=epoch,
                updates=count,
                **vals,
            )
        log(
            "throughput",
            phase="actor" if actor else "world",
            updates_per_s=count * len(policies) / (time.monotonic() - begin),
        )

    if not saved:
        for p in policies.values():
            gather(p, True)
        updates(cfg.pretrain)
        for p in policies.values():
            log("gradient", task=p.task, **gradient_probe(p, cfg.seed + 3000000))
        best = evaluate()
        save(True)
    if epoch >= cfg.epochs:
        raise ValueError("Checkpoint already complete. Increase --epochs to continue.")
    for epoch in range(epoch + 1, cfg.epochs + 1):
        updates(cfg.actor_updates, True)
        for p in policies.values():
            gather(p)
        updates(cfg.world_updates)
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs or epoch == 1:
            quality = evaluate(render=cfg.video and epoch == cfg.epochs)
            improved = quality > best
            best = max(quality, best)
            save(improved)
    plot(out, cfg.tasks)
    log("complete", epoch=epoch, samples=samples)


def main():
    root = Path(os.environ["SUPERDEX_STORAGE"]) / "runs" / "multitask"
    command, cfg, saved = parse(root)
    root.mkdir(parents=True, exist_ok=True)
    prefix = ("smoke-" if cfg.smoke else "") + f"{command}-{cfg.seed}-"
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    with torch.compiler.set_stance("force_eager"):
        run(command, cfg, saved, root, out)
        if cfg.report:
            # Never select a checkpoint or tune feedback on these results.
            source = out / "latest.pt"
            checkpoint = load(source)
            for calibrated, label in [(True, "calibration"), (False, "heldout")]:
                folder = out / label
                folder.mkdir()
                options = dict(
                    device="cpu",
                    warp_cpu=False,
                    source=str(source),
                    report=False,
                    calibration=calibrated,
                    num_envs=1 if calibrated else 16,
                )
                report = SimpleNamespace(**(vars(cfg) | options))
                print(f"Native {label} evaluation in {folder}", flush=True)
                run("evaluate", report, checkpoint, root, folder)
            if cfg.video:
                gallery(out / "calibration", out / "heldout", out / "rollouts.html")
                print(
                    f"Offline videos and scores in {out / 'rollouts.html'}", flush=True
                )


if __name__ == "__main__":
    main()
