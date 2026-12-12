# Training and recovery

## CPU setup on the server

From your laptop run `ssh sra@omen`. Then paste the following on the server. Keep this shell in the checkout. The randomly named directory preserves other checkouts. The install requires uv on PATH, Git, enough storage for the CUDA wheels, and network access to GitHub, PyPI and NVIDIA.

```bash
mkdir -p /mnt/data1/sra/medhansh
cd /mnt/data1/sra/medhansh
repo=$(mktemp -d "$PWD/superdex-v2-XXXXXXXX")
git clone --single-branch --branch research-v2 https://github.com/medhansh2808/superdex.git "$repo"
cd "$repo"
pwd
git rev-parse HEAD
export UV_CACHE_DIR="$PWD/.upstream/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.upstream/python"
bash scripts/setup-upstream.sh && bash scripts/validate.sh cpu
```

Optional CPU checks include `CHECK_WARP=1 bash scripts/validate.sh cpu` for the Warp CPU backend and `scripts/py scripts/compare_main.py` for the matched dynamics benchmark.

## GPU smoke and full baseline

Use an idle 4090. The launcher checks for active compute PIDs on physical GPU 0. The smoke run tests four updates plus restart through iteration six, evaluation and two video decodes. Training uses a separate new directory under runs. No automatic time limit.

```bash
bash scripts/validate.sh cuda:0 && tmux new-session -d -s dex -c "$PWD" 'bash scripts/gpu.sh rotate'
```

The GPU preset uses 512 worlds, 125 warmup ticks, 1,200 pretraining updates, 1,000 iterations of 16 ticks, six dynamics batches and two actor updates per iteration. Both batches are 512, both horizons eight. The replay holds 2,000 ticks per world, about 506 MB of transition fields. Training consumes 8,256,000 simulator transitions excluding evaluation. Total VRAM and time need GPU measurement. After compilation estimate remaining seconds with (8,256,000 minus env_steps) divided by transitions_s. A different scene's collection-only throughput is a poor training estimator.

## Monitor from the checkout

```bash
run=$(ls -td runs/rotate-*/ | head -1)
echo "$run"
tmux capture-pane -pt dex | tail -15
python3 scripts/evals.py "$run"
tail -n 3 "$run/train.log"
watch -n 2 nvidia-smi
```

Stop watch with Ctrl-C. For live logs use `tail -f "$run/train.log"`. After two evaluations, plot with `scripts/py scripts/plot.py "$run/curves.png" "$run"`. The output must be new.

## GPU restart or held-out evaluation

After the training process exits, use the same run variable. The restart loads the latest completed evaluation, including replay, simulator state, normalization, RNG and optimizer states. It creates a new directory. Iterations is a total. To extend a completed run append `--set iterations=1500` after the checkpoint inside the tmux command.

```bash
tmux new-session -d -s dex-restart -c "$PWD" "bash scripts/gpu.sh resumed --resume '$PWD/${run}checkpoint.pt'"
```

For a resumed run select `run=$(ls -td runs/resumed-*/ | head -1)`. Evaluate after training exits. Videos show worlds 0 and 1 regardless of success. Default evaluation uses a separate reset bank from validation. Use the same seed, device, count and policy for comparisons.

```bash
bash scripts/check-gpu.sh && scripts/py -m superdex.evaluate "$run/best.pt" --device cuda:0 --envs 64 --video-dir "$run/videos-$(date +%s)"
```

CPU diagnostics and baselines for the same checkpoint use native physics. Always compare CPU baselines with a CPU actor.
```bash
for policy in zero random actor; do
  scripts/py -m superdex.evaluate "$run/best.pt" --policy "$policy"
done
scripts/py -m superdex.diagnostics "$run/best.pt" --quick
```

## Decisions

Use the unmodified GPU preset first. Every 50 iterations inspect signed yaw, survival and return separately by direction. best.pt ranks by surviving 360° then 90° rates, lower drop rate and total simulator return. checkpoint.pt always describes the latest evaluation. Both rotate atomically. Keep the final held-out seed separate from checkpoint selection. A net 360° alone cannot prove sustained control. Review full episodes, repeated turns and failures.

If imagined gains coincide with deteriorating simulator return or rising loss of grasp across three validations, pause scaling and check the gradient probe, motion coverage and actual actions. If the model predicts motion well but the actor fails, compare `bash scripts/gpu.sh discount --set actor.gamma=0.99` at the same budget. Only after both directions improve, repeat with seeds 1 and 2. Use one job at a time. Override counts with `--set num_envs=256 world.batch=256 actor.batch=256`. This changes sample and update budgets. For compiler issues, `SUPERDEX_EAGER=1 bash scripts/gpu.sh eager` disables learner compilation and capture.

For later matched transfer studies use the same physical settings and hidden widths. Start fresh actors with `bash scripts/gpu.sh frozen --set world_init="$run/best.pt" pretrain_world=0 world.updates_per_iter=0` or `bash scripts/gpu.sh fine --set world_init="$run/best.pt" pretrain_world=0`. Record pretraining cost separately. Same-task reuse tests initialization only.
