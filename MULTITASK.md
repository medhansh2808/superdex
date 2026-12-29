# Multi-object LEAP experiments

Run from the repository root. The multi-object checkpoints have their own schema. Keep using [the original hybrid launcher](HYBRID.md) for the calibrated +30° benchmark and its existing checkpoints.

## RTX 4090

The wrapper reuses the pinned Python and upstream setup in `scripts/train_hybrid.sh`. There is no external dataset requirement. Check the shared GPU before launching. This experiment uses one simulator per skill and steps each group in sequence. The default is **64 worlds per object**, with 128 samples per update, four-step imagination, four-step model fitting, 100 epochs and five tasks. Each task gets 200 pretraining updates, then four policy updates and 24 dynamics updates per epoch. The five-task run simulates 25,600 control transitions per collection round before validity filtering. Search, settling and evaluation are additional costs. The default reserve is 6 GiB and the PyTorch limit is at most 12 GiB. Warp allocates separately. Reduce `--num-envs` and `--batch` if needed.

```bash
cd /home/sra/medhansh/superdex
git switch main
git pull --ff-only origin main
nvidia-smi
tmux new-session -d -s dex5 'bash scripts/train_five.sh --smoke && bash scripts/train_five.sh'
tmux attach -t dex5
```

Detach with Ctrl-B then D. The smoke process trains a separate small model. The full process starts afresh only after smoke exits successfully. The GPU time for five scenes is unmeasured. For one skill use `bash scripts/train_multitask.sh --task cube_flip --native-references --report`. For a subset use `--tasks cube_flip ball_balance` in place of `--task cube_flip`. Upstream pins and storage follow the same environment variables as the +30° launcher.

```bash
cd /home/sra/medhansh/superdex
root=/mnt/data1/sra/medhansh/superdex/runs/multitask
run=$(ls -td "$root"/train-* | head -1)
echo "$run"
tail -f "$run/metrics.jsonl"
```

After stopping tail with Ctrl-C, in the same shell choose the appropriate command. Resume creates a separate directory, copies the previous best if present and continues from the saved epoch. `--epochs` is the **total** count. `best.pt` may point to epoch zero. Evaluate `latest.pt` as well to see the final learned corrections.

```bash
tmux new-session -d -s dex-resume "bash scripts/train_five.sh --resume '$run/latest.pt' --epochs 150"
```

```bash
bash scripts/evaluate_multitask.sh --checkpoint "$run/best.pt" --num-envs 128
ls -td "$root"/evaluate-* | head -1
```

To evaluate just one skill from a shared checkpoint, append `--task cube_flip` or pass a subset with `--tasks cube_flip ball_balance`. All trained encoders are restored. Evaluation writes separate script and policy videos for measured successes and failures when present. It uses the test stream. Reserve that stream for reporting after selecting a checkpoint on validation. Use `--test-seed` to specify an independent test stream. Use `--device cpu` for native MuJoCo, including when loading a CUDA checkpoint. With multiple concurrent runs use explicit paths. `--resume latest` and `--checkpoint best` pick the most recently modified matching file across all non-smoke tasks and transfer runs. Add `--smoke` to select from smoke outputs instead.

## Interpreting a run

`train_five.sh` expands to `train_multitask.sh --all --native-references --report`. This selects commands with four simultaneous native candidates and one round per skill. Selection sees nominal training grasps only. On Warp the same commands are simulated again, logging `warp_reference` before training. Only measured transitions from the collection backend enter replay. Other launchers retain backend-local search.

After training the final checkpoint is reloaded for two separate native evaluations. Open `rollouts.html` in the run directory for embedded MP4s and scores. `calibration/` contains one exact reference reset per task. Its success tests command reproduction. `heldout/` contains 16 attempted perturbed starts per task and shows successes and failures when present. Check the script, hold and policy results in each `metrics.jsonl`. On a headless machine a renderer failure logs `video_unavailable`. The scores use physical simulator states independently of rendering.

To rerun these checks on the CPU with the checkpoint identified above, use the following commands.

```bash
bash scripts/evaluate_multitask.sh --device cpu --checkpoint "$run/latest.pt" --calibration
bash scripts/evaluate_multitask.sh --device cpu --checkpoint "$run/latest.pt" --num-envs 16 --test-seed 604927
```

## What the system measures

| Task | Scene and strict native or Warp success |
|---|---|
| cube_flip | 50 mm cube launched by finger servos on a fixed palm. No palm contact throughout. Two or more fingertips at the start and at every substep of the final hold. At least 5 consecutive 20 ms intervals free of hand contact at every substep, at least 360° net integrated horizontal-axis rotation within one flight while elevated by 8 cm, then a quiet supported catch for the final 0.30 s. |
| pen_spin | Capsule, one positive revolution of the projected shaft around world Z within 15°, new fingertip, no near-vertical shaft, at least 80% support and a quiet 0.30 s final hold. |
| coin_roll | Thin cylinder, 180° rotation about its own normal within 15°, a new fingertip and a quiet 0.30 s hold. This is a proxy for rolling between fingers. It does not certify no-slip rolling. |
| ball_balance | Sphere, shift 14 mm along world X within a 6 mm 3D tolerance, then 0.50 s of quiet fingertip-only support. Multiple tips are allowed. |
| screwdriver_turn | Rounded handle and shaft, 90° axial twist within 15°, tip displacement under 20 mm and shaft direction cosine above 0.96 during the final 0.30 s quiet hold. There is no screw or threaded fixture. |

The tool scene uses contact impedance ratio 10 to stabilize Warp contact solves. Other scenes keep 100. All new tasks have a fixed palm by default. Use `--wrist-assisted` for the original cube task with a moving XYZ and pitch mount and any supported catch. Old checkpoints select that mode automatically. Finger effort, gravity and collisions remain active. No object state playback occurs during control. Quiet means linear speed below 45 mm/s and angular speed below 0.8 rad/s. Drop detection uses a workspace bound, with extra vertical clearance during flight. Invalid starts and all steps after a drop are excluded. Report valid starts alongside successes and drops. The denominator can be smaller than the number of attempts.

## Architecture and provenance

* `objects.py`, `grasps.py`, `wrist.py`, `simulator.py` and `configs/objects/*.json` define approximate rigid objects, fitted and settled grasps, wrist target limits, GPU-resident contact masks, and native CPU and mjlab Warp stepping. The fixed-size state uses 53 scalars with world-frame velocities. Quaternion sign is removed from network inputs. Controls are 16 absolute servo targets and four wrist targets masked to zero on fixed hands.
* `motions.py` uses the two-stage idea from [LeanRetarget](https://lean-retarget.github.io/). Here robot IK fits grasps and the ball shift. Simulator search ranks actual commands around bounded finger and wrist primitives. Only strict successes are retained as demonstrations. A failed candidate can still seed exploration. The best command is re-centered on each grasp. There is no action cloning loss.
* `configs/finger_flip.json` holds a settled grasp and two relative launch commands found with native simulation. `configs/*_motion.json` stores calibrated joint target knots found by simulator search for the pen, coin and tool. These are feed-forward controllers. The pen briefly leaves the fingers. The ball uses fingertip IK. The renderer adds a dark orientation marker for the pen, coin and tool without changing inertia or collisions.
* For a verified reference the learned correction is scaled by `E / (1 + E)` before action limits. E sums squared position, rotation, mean joint and linear velocity errors with respective scales 10 mm, 0.25 rad, 0.05 rad and 0.25 m/s. The same differentiable rule operates in imagination. At zero error the script alone drives the object, including in calibration videos. Compare `--no-feedback` on fresh runs for the original unrestricted residual. Legacy checkpoints retain their prior controller.
* `dynamics.py` learns one differentiable residual model. The inputs are physically scaled state, relative fingertip geometry, five current contacts, servo errors and 18 physical context values. Endpoint and interval-average velocities get separate residuals, including free-motion gravity and a hand servo prior. The model integrates orientation on SO(3) and predicts contact logits autoregressively. Task name, reward and phase stay outside the transition model.
* `multipolicy.py` uses the [pinned SuperMimic implementation](https://github.com/HybridRobotics/supermimic/tree/698ea39bc901d8fe733b3c8621df3199d241f7e4/src/supermimic). A goal encoder per skill feeds one shared residual decoder. The decoder starts at zero. Critics are separate. The upstream actor-critic learner uses BPTT through frozen dynamics, survival masking, critic bootstrap and GAE. Each skill gets equal update counts. Actor optimizer state is shared when the decoder is shared. Latent alignment and policy graph capture are disabled. For verified references the full target applies immediately. Without a successful reference the milestone goals for pen, coin and tool advance in quarters when at least 20% of valid exploratory episodes reach the current progress without a drop. Evaluation always uses full goals.
* `replay.py`, `skills.py`, `multieval.py`, and `multitask.py` retain the initial collection with successful episodes, rotate newer blocks, upweight contact changes and terminals, and save measured successors. Imagination uses soft geometric termination and predicted contact. Validation compares the policy, uncorrected script and constant grasp on matched starts. The checkpoint score averages success − 0.25 × drop rate + 0.025 × simulator return across tasks. `samples` counts valid collection transitions excluding search, reset, probes and evaluation. The model diagnostics use the same recorded actions in physical and imagined windows. The gradient probe tests finite action perturbations at reset, not global control accuracy.
* The systems approach follows [Metamorphysics](https://github.com/metamorphysics/mmp_sgs_uwlab) in batching identical topologies. This implementation keeps MuJoCo Warp physics and eager policy backward. There is no measured CUDA speedup claim.

Each run stores `config.json`, `metrics.jsonl` and `references.pt`. Training adds `progress.png`, atomic `latest.pt` and `best.pt` containing model, policy, critics, optimizer state, RNG, replay and curriculum. Inspect `success_minus_script`, `return_minus_script`, drops, `errors`, `return_mae`, `physical_plus_minus` and action saturation. If physical success stalls and predicted motion is worse than holding state fixed, inspect coverage and dynamics before extending training.

## Transfer and controls on GPU

Use identical seeds and target references. Keep the screwdriver out of pretraining for an unseen-object comparison. Run sequentially on an available GPU. The source and reference directories are captured before downstream jobs create new runs.

```bash
root=/mnt/data1/sra/medhansh/superdex/runs/multitask
bash scripts/train_multitask.sh --tasks cube_flip pen_spin coin_roll ball_balance
source_run=$(ls -td "$root"/train-* | head -1)
bash scripts/generate_references.sh --task screwdriver_turn
ref_run=$(ls -td "$root"/generate-* | head -1)
bash scripts/train_transfer.sh --mode scratch --references "$ref_run"
bash scripts/train_transfer.sh --mode frozen --checkpoint "$source_run/best.pt" --references "$ref_run"
bash scripts/train_transfer.sh --mode finetune --checkpoint "$source_run/best.pt" --references "$ref_run"
```

Scratch starts fresh. Frozen and finetune initialize dynamics only. Optional `--mode full` also loads matching policy and critic parameters. Account separately for upstream training and compare multiple seeds. `--independent` gives each task its own actor while retaining shared dynamics. For independent dynamics run one task per process. The optional `--task pen_spin --object screwdriver` tests the same objective on another geometry. This is a separate transfer condition.

## CPU verification

```bash
bash scripts/train_five.sh --device cpu --smoke
bash scripts/evaluate_multitask.sh --device cpu --smoke --checkpoint latest --num-envs 16 --test-seed 491030
bash scripts/train_multitask.sh --warp-cpu --all --smoke --no-video
CHECK_WARP=1 scripts/py -m unittest discover -s tests -v
```

The final command uses the existing pinned development environment. Warp CPU kernel compilation may be slow. See [the research log](RESEARCH_LOG.md) for measured results.
