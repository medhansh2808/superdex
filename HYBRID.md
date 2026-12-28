# SuperDex hybrid training

## First run

The default experiment uses a sideways LEAP hand, a 50 mm cube and a +30° turn with a supported final hold. Start from a clean tracked checkout on an available GPU. This executes a real training job after preflight.

```bash
cd /home/sra/medhansh/superdex
git switch main
git pull --ff-only origin main
nvidia-smi
tmux new-session -s dex30 'bash scripts/train_hybrid.sh'
```

Detach with Ctrl-B then D. Reattach with `tmux attach -t dex30`. For noninteractive use run the same command with `tmux new-session -d`. On a fresh Linux checkout the launcher validates pinned sources, tries compatible Python 3.13 environments read-only, and otherwise runs locked uv sync in private storage. If uv is absent it uses python3 with venv and pip to bootstrap it. Git and network access are needed on first setup. Headless rendering needs EGL. No credentials for external experiment tracking are required.

The launcher respects CUDA_VISIBLE_DEVICES. The selected GPU appears as cuda:0. Use SUPERDEX_STORAGE to override the default data root, SUPERDEX_PYTHON for a preferred interpreter and SUPERMIMIC_ROOT for a directory containing the pinned .upstream checkouts. The usual server data root is /mnt/data1/sra/medhansh/superdex. Without that user's mount the default is runs/local relative to the checkout.

### CPU

```bash
bash scripts/train_hybrid.sh --smoke --device cpu
# After scripts/setup-upstream.sh, run the complete baseline regression suite
CHECK_WARP=1 bash scripts/validate.sh cpu
```

CPU hybrid uses native double-precision MuJoCo. The graph parity test uses CPU Warp. Contact trajectories can diverge across solver backends. Do not combine their success rates.

### GPU

Each command below is independent. The default launcher includes profiling and a smoke run. Actor–critic BPTT runs eagerly on GPU because backward triggered a forbidden stream synchronization during capture on the 4090. The default retains world-model acceleration. Use --eager to disable world-model compilation, world-model graph capture and the hybrid interval graph while retaining mjlab's simulator implementation.

```bash
bash scripts/train_hybrid.sh --benchmark
bash scripts/train_hybrid.sh --smoke --device cuda:0
bash scripts/train_hybrid.sh --num-envs 512 --vram-budget-gb 14 --reserve-gb 5
bash scripts/train_hybrid.sh --help
```

Tuning measures real contact steps and replay, model and policy updates with discarded weights. It tries 64 through 1024 worlds subject to conservative headroom and throughput, or a requested count. A Torch allocator cap, free memory check and trial sizes limit risk. Warp, other external allocations and concurrent users are outside the Torch cap. There is no exclusive GPU lock. Run only when the device is available. Fresh jobs back off on Torch OOM where possible, preserving the failed directory. For a failed CUDA capture, retry with --eager. Smoke intentionally caps sizes.

### Monitor, restart, evaluate

```bash
cd /home/sra/medhansh/superdex
root=/mnt/data1/sra/medhansh/superdex/runs/hybrid
run=$(ls -td "$root"/train-plus30-E-* | head -1)
tail -f "$run/metrics.jsonl"
# From another terminal
watch -n 2 nvidia-smi
```

```bash
# GPU, interrupted job
tmux new-session -s dex30resume 'bash scripts/train_hybrid.sh --resume latest'
# GPU, score the most recent training run's best checkpoint and render measured poses
bash scripts/train_hybrid.sh --evaluate latest
```

Latest searches by latest.pt modification time across training tasks. To select an exact run, use `--resume "$run/latest.pt"` or `--evaluate "$run/best.pt"`. Supply `--epochs 150` to extend a completed 100 epoch run to 150. Resume requires the same backend, uses a new directory, and restores the previous best, normalizers, replay, Torch RNG and optimizer states at a full episode boundary. Noise and reset streams derive from seed and epoch. Automatic smoke runs and evaluation directories never become latest. Use --smoke --resume latest --epochs 2 for a standalone interrupted smoke experiment.

Each run has config.json, metrics.jsonl and reference.pt. Training writes best.pt for inference and latest.pt for resumption, plus progress.png. Evaluation writes test.pt and, for residual policies, script_test.pt. Video files success-*.mp4 and failure-*.mp4 are created for the first available example of each outcome when rendering is supported. Rendering failures produce a video_unavailable event. Replay poses depict the 200 control steps. Standalone benchmarks, automatic preflight and actual runs have distinct directories.

## Architecture and attribution

1. **SuperDex benchmark**. The bundled piecewise joint-target motion came from the project's native MuJoCo search. The original plus30.py scoring code is reused. There are ten 2 ms physics substeps per control. A 50-step reset hold requires all four distinct tips, stillness and alignment. During the 200 controlled steps fingers can release. Success requires the final 50 steps to stay quiet with at least two distinct tips touching, both directed accumulated yaw and geodesic goal error within 8°, linear speed ≤0.01 m/s, angular speed ≤0.15 rad/s and ≤2 mm hold drift. Failed starts count against success. Loss uses 80 mm displacement or 55 mm downward travel.
2. **[LeanRetarget](https://arxiv.org/abs/2612.40583)** inspired the separation of [kinematics, actuator retargeting and residual control](https://github.com/lean-retarget/lean-retarget/tree/3ec3066f5fac0a22dd0776fd1b68f24050edae47). Our implementation uses MuJoCo inverse dynamics with contact disabled for the initial compensation, followed by two tracking error corrections under actual contacts. It does not reproduce the paper's iLQR solver. The reference selector ranks original, direct, inverse and corrected commands by strict successes, survivors and tracking cost on three training resets. Costs include pose, joint position and velocity, tips, command effort, smoothness and saturation. The original script may win. If no +30 candidate passes, the job fails before policy training. Metadata includes source and asset hashes, simulator parameters and reference code.
3. **SuperDex residual policy**. The actor starts at zero correction. Its output becomes `clip(reference[t] + 0.08 tanh(raw))` inside normalized actuator bounds, then `ctrl = grasp + 0.35 action` radians. Current state, previous applied action, four fingertip positions in object coordinates, relative 6D rotation goal, direction, phase, unwrapped yaw, current and 100 ms future commands and joint tracking error condition the actor. The reference clock advances independently of the policy. Only continuous commands repeat. The reward combines orientation progress, a quiet target bonus, drift and action costs and a differentiable two-tip proximity proxy. Contact truth is reserved for simulator scoring and sampling. A geometric drop removes motion credit. The proxy can disagree with actual support.
4. **[SuperMimic](https://arxiv.org/abs/2610.28480)** supplies the [official autoregressive world learner, multi-encoder actor, optimizers, BPTT, survival-weighted bootstrap and GAE critic](https://github.com/HybridRobotics/supermimic/tree/698ea39bc901d8fe733b3c8621df3199d241f7e4/src/supermimic). SuperDex v2 adds absolute object position, continuous rotation inputs, a local 50 Hz servo prior, learned residual endpoint and interval-average velocities, and direct cube velocity losses. The model receives physical state and the combined applied action. It receives no task, phase, future contacts or reward. Orientation updates use quaternion composition. The local servo coefficients are an approximation. Contact effects are learned implicitly.
5. **Training schedule**. The first bank mixes exact script executions and temporally correlated perturbations at several scales. The model sees successes, slips and failures. Valid windows never cross resets and retain measured terminal successors. The first bank stays in replay alongside recent policy data. Within each bank the sampler requests half uniform, one quarter successful and one quarter contact-change/drop windows, falling back to uniform for empty strata. The actor receives successful starts and a command reference. There is no action cloning loss. Defaults use a 3×512 dynamics MLP, eight-step model loss, 500 pretraining updates, then 100 epochs of eight policy updates, fresh simulation and 80 world updates. Set --critic-warmup 20 to fit the critic on measured discounted returns before imagination. By default the critic starts cold. Validation runs at epochs 0, 1, 2, every fifth epoch and the final epoch. Imagination uses four steps, gamma 0.97 and lambda 0.95. Dynamics parameters freeze while gradients still flow through actions. Geometric loss uses soft survival in imagination and hard masking in simulation. The finite task ends at step 200. At N worlds, training alone steps 101 × 250 × N times including reset holds. The valid count excludes invalid starts and post-drop padding. Profiling, selection, evaluation and smoke have additional costs.
6. **[Metamorphysics](https://github.com/metamorphysics/mmp_sgs_uwlab/blob/1402d608c42b95da6f43e7b5cbf754b2d1691d23/docs/metamorphysics_acceleration.md)** inspired the fixed-scene profiling and parity checks. SuperDex batches four fixed hinge chains with differentiable rotations, preallocates device episode tensors, and tests a Warp graph combining ten exact physics substeps for collection. The interval graph must agree with ordinary stepping on a short matched trajectory and win a timing check. Evaluation uses ordinary simulator steps. There is no custom contact kernel or reduced physics. CPU results do not establish a GPU speedup.

## Reference data and controls

Auto-discovery looks for training split train-*.npz under demos, runs or audits and checks a successful command trajectory by live replay. Without compatible recordings the bundled motion generates the reference. Explicit --source accepts a training-only NPZ with LEAP q[200,16] in radians or aligned tips[200,4,3] and object_pose[200,7] at 50 Hz. Use metres in the simulator world frame, index/middle/ring/thumb order and xyz plus unit wxyz quaternions. Align human keypoints to the robot workspace before import. The offline IK uses fingertip position, radial distance to the object, local contact Jacobians for penetration, joint limits, temporal differences and initial grasp regularization. It assumes the human trajectory is already aligned. Never supply evaluation data as a reference.

GPU alternatives use the same reset seeds. A trains a reference-free actor on this scene with the same SuperMimic learner. B replays kinematic commands. C replays the best validated reference. B and C are open-loop controls. D trains residual control with serial FK and eager updates. E adds batched FK and acceleration. The historical palm-up baseline remains in TRAINING.md. Compare matched fixed world and batch counts. Use multiple independent training seeds for conclusions.

```bash
bash scripts/train_hybrid.sh --variant C
bash scripts/train_hybrid.sh --ablation --num-envs 256 --model-batch 256 --actor-batch 256
bash scripts/train_hybrid.sh --task yaw --direction -1
bash scripts/train_hybrid.sh --task quarter
bash scripts/train_hybrid.sh --task continuous
bash scripts/train_hybrid.sh --task reorient
```

The latter objectives are experimental. Continuous uses a periodic exploration seed with cumulative signed progress, and reorient uses two diagonal-axis goals. No successful references have been established for those tasks. For transfer add --world-init with a compatible hybrid best.pt, optionally --freeze-world, preserving the original network width. Count the pretraining cost separately.

## Reading the results

Compare script_validation with validation, then script_test and test on the same resets. The selected checkpoint may be epoch zero. Paired_test counts gains and losses. Validation selects by success, drops, hold duration and task accuracy. Only the selected policy is scored on the test set. Do not tune from test metrics. For each run compare the short action-matched imagined and physical returns, errors against stationary prediction and directional derivative agreement on identical simulator resets. Finite differences across contacts are noisy. These diagnostics and the short horizon limit risk but do not guarantee valid action gradients.

## Local engineering results, 2026-12-28

These are bounded CPU checks on native MuJoCo. No full training or RTX 4090 validation was performed. Reproduce the small pilot with

```bash
bash scripts/train_hybrid.sh --device cpu --epochs 2 --eval-every 1 --num-envs 8 --eval-envs 16 --width 128 --pretrain 80 --wm-updates 20 --actor-updates 8 --critic-warmup 0 --seed 42
```

| Check | Observation | Interpretation |
|---|---|---|
| Three selection resets | Script 3/3, direct 0/3, inverse 0/3, two successive corrections 2/3 and 1/3 | Selection kept the script. Compensation alone did not handle loaded contacts. |
| Cold critic, validation at epochs 0, 1, 2 | 7, 8, 5 holds out of 16 | Retain the early checkpoint. Later optimization can regress. |
| Selected epoch 1 reloaded, paired test | 6/16 policy vs 2/16 script, five gained, one lost, no drops. Ten of 16 initial grasps passed stability. | Promising one-seed result. The denominator includes unstable starts. |
| 20 critic warmup updates | Validation 7, 6, 3 out of 16. Epoch zero selected, 2/16 test. | No observed validation gain. The additional training also consumed RNG draws, so this does not isolate critic initialization. |
| Cold model directional checks after 80 updates | Agreement on 4/11 usable validation perturbations | A nonzero gradient does not establish accurate local control. Check the larger run against script and stationary prediction. |
| Fixed-batch model regression | Loss 5.211 to 3.436 over 40 updates | Optimization works on that batch. Generalization is unproven. |
| CPU Warp, four worlds over 40 commands | Maximum absolute state difference 0. Ordinary 1.214 s vs captured 1.228 s in one timing. | No demonstrated speedup. The CUDA launcher checks the actual device before adoption. |

The held-out comparisons are exploratory. A single pilot and reused test bank do not establish statistical significance or transfer. Confirm on fresh seeds and new reset banks before making a performance claim.
