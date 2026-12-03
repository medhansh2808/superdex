# Superdex

Superdex extends [SuperMimic](https://github.com/HybridRobotics/supermimic) to dexterous
in-hand manipulation with a LEAP Hand. A differentiable world model is fit to
simulator replay. The policy is trained by backpropagating imagined returns through
that model (SuperMimic's actor-critic BPTT). The official SuperMimic `Dynamics`,
`WorldModelLearner`, `MultiEncoderAE` and `ActorCriticPolicyLearner` are used unchanged.

**Read `RESEARCH_LOG.md` first.** It records what was broken in the earlier pipeline,
the experiments behind every change, and what is verified versus hypothesised.

## Task

The base task (T0) is **continuous yaw rotation of a 50 mm cube resting on a palm-up
LEAP Hand**, with the command direction (±1) as the goal.
- State: privileged cube pose and velocity plus joint state.
- Actions: 16 joint-position offsets around a cupped pose (0.4 rad per unit).
- Episodes last 5 s. The cube is lost if it moves more than 5 cm in xy or drops 2.5 cm.
- Success means at least 90° of commanded yaw without loss.
- The same reward function scores the simulator and imagination.

## Code

| file | purpose |
|---|---|
| `src/superdex/hand.py` | palm-up hand + cube, native MuJoCo stepped on CPU threads, deterministic reset bank |
| `src/superdex/tasks.py` | hand-cube representation (GenCoord + displacement residual) and the yaw task |
| `src/superdex/learn.py` | config, SuperMimic training loop, evaluation, checkpoints, JSONL logs |
| `src/superdex/diagnostics.py` | WM multi-step accuracy, WM-vs-simulator gradient agreement, imagined vs real |
| `src/superdex/wm_study.py` | offline world-model fitting study on fixed replay |
| `src/superdex/feasibility.py` | model-free CEM gait search (task feasibility) |
| `src/superdex/compat.py` | CPU-only fp32 Muon patch; `SUPERDEX_EAGER=1` disables CUDA-graph capture |

Configs are dataclasses in `learn.py`. Override any field with
`--set key=value` (e.g. `world.horizon=8`). Presets: `cpu` (small networks) and `gpu`
(SuperMimic sizes). Every run writes `config.json`, `metrics.jsonl` (train and eval
lines) and `checkpoint.pt`. Seeds control torch, numpy, resets and goals.

## Environment

The code runs in the pinned SuperMimic virtualenv (Python 3.13, torch, mujoco 4.0.1,
mjlab) with `.upstream/{supermimic,mjlab_research}` on `PYTHONPATH`. `scripts/py` sets
this up. `SUPERMIMIC_ROOT` points at the checkout containing `.upstream/`
(`bash scripts/setup-upstream.sh` creates it), and `SUPERDEX_PYTHON` overrides the
interpreter. No Docker is needed.

## Run locally (CPU)

```bash
# Model-free feasibility (both directions)
scripts/py -m superdex.feasibility --direction 1 --out runs/feas-pos.json
# Offline world-model fit + accuracy/gradient report
scripts/py -m superdex.wm_study --out runs/wm --set world.nominal_pos=0.001 world.nominal_ori=0.005
# Full loop, best CPU configuration so far (E5 in the log)
scripts/py -m superdex.learn --out runs/e5 --preset cpu \
  --set world_init=runs/wm/world.pt actor.updates_per_iter=4 actor.lr=5e-4 iterations=250
python3 scripts/evals.py runs/e5
scripts/py -m superdex.diagnostics runs/e5/checkpoint.pt --quick
```

Defaults in `Config` already include the validated fixes: task-scaled Bryson nominals
(1 mm, 0.005 rad), the displacement residual, and an action-rate penalty of 1.0.

## Run on the RTX 4090

The simulator runs on CPU threads; the networks run on the GPU. `scripts/gpu.sh` writes
each run to `$SUPERDEX_RUNS/NAME-<timestamp>/` and then runs the diagnostics. See the
"GPU experiments" section of `RESEARCH_LOG.md` for which question each run answers.

```bash
cd /home/sra/medhansh/superdex          # this repository, branch research-v2
git fetch && git checkout research-v2 && git pull
export SUPERDEX_PYTHON=/home/sra/medhansh/supermimic-official/.venv/bin/python
export SUPERMIMIC_ROOT=$PWD             # must contain .upstream/{supermimic,mjlab_research}
nvidia-smi                              # confirm the GPU is free
tmux new -s superdex

# G0: 5-minute smoke test of the GPU path (CUDA graphs + compile)
bash scripts/gpu.sh g0-smoke --preset gpu --set iterations=20 eval_every=10 pretrain_world=200
# If capture fails, rerun with: SUPERDEX_EAGER=1 bash scripts/gpu.sh ...

# G1: main run, SuperMimic network sizes, 3 seeds
for s in 0 1 2; do
  bash scripts/gpu.sh g1-main-s$s --preset gpu --set seed=$s pretrain_world=5000
done

# G2: ablation, upstream world model (no displacement residual, upstream nominals)
bash scripts/gpu.sh g2-upstream-wm --preset gpu --set pretrain_world=5000 \
  world.displacement=false world.nominal_pos=0.01 world.nominal_ori=0.02

# G3: ablation, weak action-rate penalty
bash scripts/gpu.sh g3-rate0.1 --preset gpu --set pretrain_world=5000 task.w_rate=0.1
```

## Earlier setup

The sideways fingertip-pinch scene (`grasp.py`, `smoke.py`, `mjlab_scene.py`) is kept as
an asset check (`scripts/py -m superdex.grasp`). Its training pipeline was removed; see
`RESEARCH_LOG.md` §0 for why.

## Credits

The unchanged right-hand MJCF and meshes are from
[MuJoCo Menagerie at `370c439`](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/leap_hand)
(MIT, see `src/superdex/assets/leap_hand/LICENSE`). Learning code is from
[SuperMimic `698ea39`](https://github.com/HybridRobotics/supermimic/tree/698ea39bc901d8fe733b3c8621df3199d241f7e4)
and [mjlab_research `6ea3e57`](https://github.com/HybridRobotics/mjlab_research/tree/6ea3e574b08605b79a290a6d464a812a26acd6fd),
both Apache-2.0.
