#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: gpu.sh NAME [--resume checkpoint.pt] [--set key=value ...]}
shift
[[ $name =~ ^[a-zA-Z0-9_-]+$ ]]
runs=${SUPERDEX_RUNS:-$PWD/runs}
mkdir -p "$runs"
out=$(mktemp -d "$runs/$name-XXXXXXXX")
echo "Output $out"
git rev-parse HEAD > "$out/commit.txt"
git diff --stat > "$out/diff.txt"
bash scripts/check-gpu.sh | tee "$out/gpu.txt"
preset=(--preset gpu)
if [[ ${1:-} == --resume ]]; then preset=(); fi
scripts/py -u -m superdex.learn --out "$out" "${preset[@]}" "$@" 2>&1 | tee "$out/train.log"
