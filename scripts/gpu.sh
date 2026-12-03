#!/usr/bin/env bash
# Launch a Superdex experiment on the RTX 4090 host.
#
#   bash scripts/gpu.sh NAME [--preset ...] [--set key=value ...]
#
# Environment (defaults match the shared server layout used previously):
#   SUPERDEX_PYTHON  python of the SuperMimic venv (torch CUDA, mujoco, mjlab)
#   SUPERMIMIC_ROOT  checkout that contains .upstream/{supermimic,mjlab_research}
#   SUPERDEX_RUNS    output directory for runs
set -eo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: gpu.sh NAME [args...]}; shift
export SUPERDEX_PYTHON=${SUPERDEX_PYTHON:-/home/sra/medhansh/supermimic-official/.venv/bin/python}
export SUPERMIMIC_ROOT=${SUPERMIMIC_ROOT:-$PWD}
runs=${SUPERDEX_RUNS:-/mnt/data1/sra/medhansh/superdex/runs}
cache=$(dirname "$runs")/cache
export TMPDIR=$(dirname "$runs")/tmp XDG_CACHE_HOME=$cache TORCHINDUCTOR_CACHE_DIR=$cache/torchinductor \
       TRITON_CACHE_DIR=$cache/triton PYTHONDONTWRITEBYTECODE=1
mkdir -p "$runs" "$TMPDIR" "$cache"
out="$runs/$name-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
git diff --stat > "$out/diff.txt"
echo "Run directory: $out"
scripts/py -u -m superdex.learn --out "$out" "$@" 2>&1 | tee "$out/train.log"
scripts/py -m superdex.diagnostics "$out/checkpoint.pt" --out "$out/diagnostics.json" > "$out/diagnostics.log" 2>&1 || true
python3 scripts/evals.py "$out"
