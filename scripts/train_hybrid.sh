#!/usr/bin/env bash
# No changes to an existing Python environment. Prefer a compatible read-only one.
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
if [[ -d /mnt/data1/sra/medhansh ]]; then
    default_store=/mnt/data1/sra/medhansh/superdex
else
    default_store="$base/runs/local"
fi
export SUPERDEX_STORAGE="${SUPERDEX_STORAGE:-$default_store}"
export SUPERMIMIC_ROOT="${SUPERMIMIC_ROOT:-$base}"
store=$SUPERDEX_STORAGE
mkdir -p "$store"/{tmp,cache,runs/hybrid}
export TMPDIR="$store/tmp" XDG_CACHE_HOME="$store/cache"
export CUDA_CACHE_PATH="$store/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$store/cache/inductor"
export TRITON_CACHE_DIR="$store/cache/triton" MPLCONFIGDIR="$store/cache/matplotlib"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$store/cache/warp}" PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$store/cache/uv}" UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$store/cache/python}"
export GIT_TERMINAL_PROMPT=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
PYTHONPATH="$base/src:$SUPERMIMIC_ROOT/.upstream/supermimic/src:$SUPERMIMIC_ROOT/.upstream/mjlab_research/src"
export PYTHONPATH
SUPERDEX_SOURCES_ONLY=1 bash scripts/setup-upstream.sh
compatible() {
    [[ -x "$1" ]] && "$1" -c '
import sys
from importlib.metadata import version
assert sys.version_info[:2] == (3,13)
for pkg,v in dict(torch="2.15.0",mujoco_core="4.0.1",mujoco_warp="4.0.1",warp_lang="1.19.0",numpy="2.4.2",tensordict="0.11.0",imageio_ffmpeg="0.6.0",matplotlib="3.10.8").items():
    assert version(pkg).split("+")[0]==v, pkg
import mujoco, torch, warp, tensordict, imageio_ffmpeg, matplotlib, supermimic, mjlab, scipy
'
}
private="$store/cache/venv-698ea39-$(uname -m)"
chosen=""
for candidate in "${SUPERDEX_PYTHON:-}" "$SUPERMIMIC_ROOT/.upstream/supermimic/.venv/bin/python" "$base/../supermimic-official/.venv/bin/python" "$private/bin/python"; do
    if compatible "$candidate"; then chosen=$candidate; break; fi
done
if [[ -z "$chosen" ]]; then
    # The upstream lock uses format revision 5. Older uv installations can reject it.
    if ! command -v uv >/dev/null || ! printf '%s\n' 0.13.7 "$(uv --version | cut -d' ' -f2)" | sort -V -C; then
        python3 -m venv "$store/cache/uv-tool"
        "$store/cache/uv-tool/bin/python" -m pip install 'uv==0.13.7'
        export PATH="$store/cache/uv-tool/bin:$PATH"
    fi
    UV_PROJECT_ENVIRONMENT="$private" bash scripts/setup-upstream.sh
    chosen="$private/bin/python"
    compatible "$chosen"
fi
echo "Hybrid | $chosen | $store"
if [[ ${1:-} == multitask ]]; then
    shift
    exec "$chosen" -u -m superdex.hybrid.multitask "$@"
fi
exec "$chosen" -u -m superdex.hybrid "$@"
