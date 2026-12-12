#!/usr/bin/env bash
# Exercise the actual training, restart and inference CLIs in an isolated run.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-cpu}
case "$device" in
    cpu) scripts/py -m unittest discover -s tests -v ;;
    cuda:0) bash scripts/check-gpu.sh ;;
    *) echo 'usage: bash scripts/validate.sh [cpu|cuda:0]' >&2; exit 2 ;;
esac
mkdir -p runs
out=$(mktemp -d runs/validation-XXXXXXXX)
echo "Validation artifacts $out"
scripts/py -m superdex.learn --preset smoke --out "$out/train" --set device="$device"
scripts/py -m superdex.learn --resume "$out/train/checkpoint.pt" --out "$out/restart" --set iterations=6
scripts/py -m superdex.evaluate "$out/restart/best.pt" --device "$device" --envs 4 --video-dir "$out/videos"
scripts/py - "$out" <<'PY'
import json
import sys
from pathlib import Path

import imageio_ffmpeg

out = Path(sys.argv[1])
for name, end in (("train", 4), ("restart", 6)):
    data = [json.loads(line) for line in (out/name/"metrics.jsonl").read_text().splitlines()]
    last = [d for d in data if d["kind"] == "train"][-1]
    assert last["iteration"] == end and last["env_steps"] == 8*(24+4*end)
    for k in ("Policy/grad_norm", "Policy/critic_grad_norm_clipped"):
        assert last[k] > 0, (name, k)
    assert data[-1]["kind"] == "eval" and "simulator_return" in data[-1]
for world in (0, 1):
    frames = imageio_ffmpeg.read_frames(str(out/"videos"/f"world-{world}.mp4"))
    next(frames)
    assert sum(1 for _ in frames) == 20
print("Training, restart, evaluation and video smoke passed")
PY
