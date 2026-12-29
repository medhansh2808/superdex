#!/usr/bin/env bash
# Keep a single reference bank across backends, then report native performance.
set -euo pipefail
exec bash "$(dirname "$0")/train_multitask.sh" --all --native-references --report "$@"
