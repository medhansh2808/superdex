# SuperDex

**Five-object training** — [Multi-task commands, metrics and transfer](MULTITASK.md). Run `bash scripts/train_five.sh --smoke` before `bash scripts/train_five.sh`. The palm is fixed, including during the cube toss. Each run writes native MuJoCo videos and scores in `rollouts.html`. All five reference motions work on calibrated starts. Robust control on perturbed starts remains experimental.

**Single cube benchmark** — [Hybrid +30° training, architecture, results and restart instructions](HYBRID.md). After pulling main on the 4090, run `bash scripts/train_hybrid.sh`. The launcher prepares dependencies, profiles the GPU, validates references, runs a smoke test and starts training.

## Original research-v2 palm-up baseline

Learn task-independent LEAP hand–cube dynamics from simulator interaction. Optimize a goal-conditioned actor for signed yaw through the frozen differentiable model, then collect fresh experience. The proof of concept is a palm-up hand, a 50 mm cube and two directions. This branch is experimental. Reliable continuous turns and downstream transfer remain open.

## Quick start

Use Linux, Git, uv, NVIDIA EGL and tmux. Run from the checkout root. See [TRAINING.md](TRAINING.md) for exact server commands and [RESEARCH_LOG.md](RESEARCH_LOG.md) for historical results and the matched comparison.

```bash
bash scripts/setup-upstream.sh
bash scripts/validate.sh cpu
# On an idle 4090
bash scripts/validate.sh cuda:0
tmux new-session -d -s dex 'bash scripts/gpu.sh rotate'
```

The setup script fetches pinned SuperMimic and mjlab revisions. Its locked Python 3.13 environment includes torch, Warp, MuJoCo and imageio-ffmpeg. Use `scripts/py` for all training commands. The root project's smaller environment only handles asset checks.

## Method

- [SuperMimic paper](https://arxiv.org/pdf/2610.28480v3) and [upstream learner](https://github.com/HybridRobotics/supermimic/tree/698ea39bc901d8fe733b3c8621df3199d241f7e4/src/supermimic/learners). We keep the official autoregressive world learner, multi-encoder actor, survival-weighted BPTT, value bootstrap and GAE critic. The policy learner subclass adds gradient logging. This task uses privileged state, signed goals and correlated exploration without motion references.
- `hand.py` uses native MuJoCo or GPU Warp. Every 20 ms the hand receives 16 position offsets around a cupped pose, at 0.4 rad per unit. Settled resets vary cube yaw, xy and initial fingers. A loss occurs beyond 5 cm horizontal displacement or 2.5 cm below rest. This workspace proxy can miss transient unsupported flight. There is no all-fingers-contact requirement.
- `tasks.py` converts world velocities to body coordinates, keeps xy and continuous rotation features, integrates orientation on SO(3) and scores position, rotation, velocities and joints over measured windows. `ServoDynamics` in `learn.py` adds a 50 Hz joint-response estimate plus learned residuals for endpoint and average velocities. This prior is specific to these actuator settings. Actions, hand state and cube state determine dynamics. Direction and previous action condition control.
- Reward integrates clipped directed yaw rate, survival, drift, tilt and action costs. A drop suppresses its rotation credit and incurs a one-time penalty. Imagination replaces the threshold with a sigmoid. The actor maximizes the sum of discounted rewards weighted by prior survival plus the discounted surviving critic bootstrap. Critic targets mask each successor by its own survival. Time limits break replay windows without labeling a physical drop.
- `learn.py` stores actual transitions on the learner device, samples contiguous windows, normalizes from real data, alternates model and policy updates and saves restart state. `diagnostics.py` compares identical action sequences and simulator finite differences. `evaluate.py` renders measured poses from the selected backend. The optional CPU Muon patch in `compat.py` uses FP32 for orthogonalization. CUDA retains the pinned optimizer.
