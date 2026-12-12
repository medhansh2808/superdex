#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi -i 0
active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$active" ]]; then
    echo "GPU 0 has active compute processes. Retry when it is free." >&2
    exit 1
fi
scripts/py -c 'import torch, warp as wp
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.mem_get_info())
assert torch.cuda.is_bf16_supported()
wp.init()
assert wp.is_cuda_available()
assert (torch.ones(8,device="cuda:0") @ torch.ones(8,device="cuda:0")).item() == 8'
