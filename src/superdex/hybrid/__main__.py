import argparse
import gc
import json
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .control import Settings
from .resources import choose, verify
from .train import Log, load, run


def parse():
    p = argparse.ArgumentParser(
        description="LEAP hybrid. Default runs automatic smoke then real training."
    )
    p.add_argument(
        "--task",
        choices=["plus30", "yaw", "quarter", "continuous", "reorient"],
        default="plus30",
    )
    p.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    p.add_argument("--device", choices=("cpu", "cuda:0"))
    p.add_argument("--variant", choices=list("ABCDE"), default="E")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source", help="Training-only motion NPZ")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument(
        "--eager", action="store_true", default=os.getenv("SUPERDEX_EAGER") == "1"
    )
    p.add_argument("--world-init")
    p.add_argument("--freeze-world", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume")
    group.add_argument("--evaluate")
    group.add_argument("--benchmark", action="store_true")
    group.add_argument("--ablation", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=5)
    p.add_argument("--vram-budget-gb", type=float, default=14)
    for name in (
        "num_envs",
        "model_batch",
        "actor_batch",
        "eval_envs",
        "horizon",
        "pretrain",
        "critic_warmup",
        "wm_updates",
        "actor_updates",
        "epochs",
        "eval_every",
        "replay_rounds",
        "width",
        "model_horizon",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("smoothness", "learning_rate", "residual_scale"):
        p.add_argument("--" + name.replace("_", "-"), type=float)
    args = p.parse_args()
    if args.reserve_gb < 0 or not args.vram_budget_gb > 0:
        p.error("Check memory limits")
    if args.task == "plus30" and args.direction != 1:
        p.error("Use --task yaw --direction -1 for negative 30")
    if args.freeze_world and not args.world_init:
        p.error("--freeze-world requires --world-init")
    return args


def check(cfg):
    if (
        min(
            cfg.actor_batch,
            cfg.model_batch,
            cfg.eval_envs,
            cfg.epochs,
            cfg.eval_every,
            cfg.actor_updates,
            cfg.wm_updates,
            cfg.pretrain,
            cfg.learning_rate,
            cfg.residual_scale,
        )
        <= 0
        or cfg.num_envs < 4
        or cfg.critic_warmup < 0
        or cfg.replay_rounds < 2
        or cfg.actor_batch * cfg.horizon % 4
        or cfg.width < 32
        or not 1 <= cfg.horizon <= 32
        or not 1 <= cfg.model_horizon <= 32
        or cfg.smoothness < 0
    ):
        raise ValueError(
            "Require positive counts, >=4 worlds, >=2 rounds, width>=32, horizons 1..32, actor batch × horizon divisible by 4"
        )


def find(folder, which, smoke=False, evaluate=False):
    if which != "latest":
        return Path(which).resolve(strict=True)
    for file in sorted(
        folder.glob("*/latest.pt"), key=lambda f: f.stat().st_mtime, reverse=True
    ):
        cfg = json.loads((file.parent / "config.json").read_text())
        if cfg["smoke"] == smoke and file.parent.name.startswith(("train-", "smoke-")):
            return file.parent / "best.pt" if evaluate else file
    raise FileNotFoundError(
        "No compatible run for latest. Smoke checkpoints require --smoke."
    )


def execute(cfg, folder, root, label, resume=None, evaluate=False):
    while True:
        check(cfg)
        out = Path(
            tempfile.mkdtemp(
                prefix=f"{label}-{cfg.task}-{cfg.variant}-{cfg.seed}-", dir=folder
            )
        )
        source = load(resume) if resume else None
        if source and not evaluate:
            if "episodes" not in source or cfg.epochs <= source["epoch"]:
                raise ValueError(
                    "Resume a latest.pt with --epochs greater than the saved epoch"
                )
            shutil.copyfile(resume.parent / "best.pt", out / "best.pt")
        print("Starting", out, flush=True)
        try:
            result = run(cfg, out, root, source, evaluate)
            return dict(directory=str(out), variant=cfg.variant, **result)
        except torch.cuda.OutOfMemoryError:
            if source or cfg.num_envs <= 16:
                raise
            print(
                "CUDA OOM. Retaining partial run and restarting smaller in a new directory."
            )
            cfg = replace(
                cfg,
                num_envs=cfg.num_envs // 2,
                model_batch=max(8, cfg.model_batch // 2),
                actor_batch=max(8, (cfg.actor_batch // 8) * 4),
                replay_rounds=2,
                eager=True,
            )
        finally:
            del source
            gc.collect()
            if cfg.device.startswith("cuda"):
                torch.cuda.empty_cache()


def main():
    args = parse()
    root = Path(os.environ["SUPERDEX_STORAGE"]).resolve()
    folder = root / "runs/hybrid"
    folder.mkdir(parents=True, exist_ok=True)
    device = args.device or (
        "cpu" if args.smoke and not torch.cuda.is_available() else "cuda:0"
    )
    budget = verify(device, args.reserve_gb, args.vram_budget_gb)
    if args.resume or args.evaluate:
        path = find(
            folder, args.resume or args.evaluate, args.smoke, bool(args.evaluate)
        )
        cfg = Settings(**load(path)["config"])
        if cfg.device != device:
            raise ValueError("Restore using the same device as the original run")
        if args.epochs:
            cfg.epochs = args.epochs
        cfg.video = not args.no_video
        cfg.eager |= args.eager
        execute(
            cfg,
            folder,
            root,
            "evaluation" if args.evaluate else ("smoke" if cfg.smoke else "train"),
            path,
            bool(args.evaluate),
        )
        return
    cfg = Settings(device=device, video=not args.no_video)
    overrides = {
        k: v for k, v in vars(args).items() if k in asdict(cfg) and v is not None
    }
    cfg = replace(cfg, **overrides)
    check(cfg)
    if args.benchmark or not args.smoke:
        directory = Path(tempfile.mkdtemp(prefix="benchmark-", dir=folder))
        log = Log(directory)
        cfg = replace(
            choose(cfg, budget, args.reserve_gb, args.num_envs, log), **overrides
        )
        log("selected_resources", **asdict(cfg))
        if args.benchmark:
            return
    smoke = replace(
        cfg,
        smoke=True,
        num_envs=min(cfg.num_envs, 8),
        eval_envs=6,
        model_batch=32,
        actor_batch=32,
        width=64 if not cfg.world_init else cfg.width,
        replay_rounds=2,
        pretrain=6,
        critic_warmup=min(cfg.critic_warmup, 4),
        actor_updates=4,
        wm_updates=4,
        epochs=1,
        eval_every=1,
        video=cfg.video and args.smoke,
    )
    if not args.smoke:
        execute(
            replace(smoke, variant="E" if cfg.variant == "E" else "D"),
            folder,
            root,
            "preflight",
        )
    common = smoke if args.smoke else cfg
    results = []
    for v in "ABCDE" if args.ablation else [cfg.variant]:
        results.append(
            execute(
                replace(common, variant=v),
                folder,
                root,
                "smoke" if args.smoke else "train",
            )
        )
    print("Physical evaluations", json.dumps(results, allow_nan=False))
    if args.ablation:
        study = Path(tempfile.mkdtemp(prefix="ablation-", dir=folder))
        (study / "results.json").write_text(json.dumps(results, indent=2))
        print("Ablation report", study)


if __name__ == "__main__":
    main()
