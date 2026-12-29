# SuperDex research log (branch `research-v2`)

Legend: **[V]** verified by an experiment in this log, **[A]** established by code audit,
**[H]** hypothesis not yet tested.

## 0. Audit of the previous pipeline (commits up to b50159a)

The previous code imported the official SuperMimic `Dynamics`, `WorldModelLearner`,
`MultiEncoderAE` and `ActorCriticPolicyLearner` correctly. Most of its problems are in
the task, the data and the training budget, not in the core algorithm. Ranked by
expected impact on learning:

1. **[V] The task setting was physically fragile.** The palm was mounted sideways and the
   cube was held only by fingertip friction against gravity. Smooth random joint-target
   perturbations (OU, 3 s) drop the cube (>3 cm) in **91 % (42 mm) / 50 % (50 mm)** of
   episodes at 0.1 rad amplitude, and in **100 %** at 0.2 rad. The action range was
   ±0.35 rad, and warmup noise had a stationary std of about 0.30 rad, so replay was
   dominated by drops and slips. Under small inputs the cube also slides chaotically
   (median 70° of rotation at 0.05 rad on the 42 mm cube). A deterministic MLP world model
   cannot give useful gradients in this regime.
2. **[A] Orders of magnitude too few learner updates.** The launcher ran 32 worlds × 500
   iterations with one actor update per iteration, which is **500 actor updates** with
   batch 256 and an imagination horizon of 4 (`SUPERDEX_ACTOR_HORIZON` default). SuperMimic
   trains with thousands of worlds for 10^5+ updates at batch 4096 and horizon 32.
3. **[A] Hard `clamp` on actions inside the imagined step** (`bound_action`). Saturated
   action dimensions get exactly zero BPTT gradient. Upstream SuperMimic does not clamp.
4. **[A] Evaluation from a single deterministic reset.** Every world started from the same
   state, so a "success rate" was effectively one trial per direction.
5. **[A] Quaternion in the dynamics input.** The quaternion double-covers SO(3) and flips
   sign under full turns. That gives a discontinuous input for continuous rotation tasks.
6. **[A] Growing complexity around a non-learning core.** There were four yaw reward
   variants, demonstration reset banks, a scripted +30° witness and imitation-biased starts
   (some built from data released by a project the brief excludes), all without a
   learnable base task.

## 1. New setup

- **Palm-up LEAP Hand** (Menagerie default mount) with a 50 mm, 50 g cube resting on the
  palm and fingers in a cupped pose. Native MuJoCo, 16 threads, persistent `MjData`
  (keeps solver warmstart), ~11k control steps/s on the local CPU.
- **[V] Palm-up is well conditioned:** with OU finger noise at ±0.4 rad, the cube is lost in
  0–1 % of 5 s episodes, but the random motion still rotates it a median of 17–23° in yaw
  (max 174°), in both directions. Exploration covers the action → yaw relation.
- **Task T0: continuous cube yaw rotation**, direction goal ±1. One reward function scores
  both simulator and imagined transitions. Success means at least 90° of commanded yaw in
  5 s without losing the cube.
- **Baselines [V]** (64 fixed-seed resets): zero action gives 0.0° signed yaw, 0 %
  success, 0 % lost. Random OU (σ = 0.3) gives +0.3°, 0 %, 0 %. Random OU (σ = 0.5) gives
  +2.0°, 0 %, 4.7 % lost.
- Learning uses the official SuperMimic classes, unchanged. Intentional adaptations:
  - a 6D rotation instead of a quaternion in the representation;
  - no action clamp, with a penalty on |a| > 1 instead;
  - OU exploration noise during collection, because SuperMimic gets coverage from
    reference-state init, which this task does not have;
  - imagined starts paired with freshly sampled goals, which is valid because the
    dynamics do not depend on the goal.
- CPU only: torch's Muon runs Newton–Schulz in bf16, which is about 10× slower on CPU.
  `superdex/compat.py` runs the same iteration in fp32 on CPU tensors only.

## 2. Experiments

### E1: Does unchanged SuperMimic learn palm-up yaw? (`runs/e1-base`, CPU preset)
Upstream WM loss and representation, 128 worlds, 1 actor update per iteration, H = 16.
- **[V] No real improvement through 150 iterations:** signed yaw is 0.003° at iterations
  0, 50, 100 and 150. Actions stay tiny (mean |a| = 0.07) because at SuperMimic's
  lr = 2e-4 with elementwise gradient clipping, 100–150 updates barely move the actor.
- **[V] Diagnostics at iteration 100:** 1-step cube position error is 2.6 mm, versus
  0.12 mm for a "nothing moves" predictor. 8-step yaw R² is 0.11. WM directional
  derivatives vs simulator finite differences: correlation −0.08 (H = 8) and −0.12
  (H = 16), sign agreement 50 % (chance). **The WM gradient carried no information.**

### E2: Why is the WM inaccurate? (`runs/wm-*`, offline, fixed random-policy replay, 64k transitions)
- **[V] The integration assumption fails (oracle test).** Feeding the *true* velocity
  deltas through SuperMimic's semi-implicit GenCoord update gives a 0.15 mm 1-step
  position error, against 0.23 mm for "stationary" (joints 0.02 rad). With 10 contact
  substeps per 20 ms control step, endpoint velocities do not determine displacement, so
  no network can do much better than "no motion" through the upstream update.
- **Fix:** predict a residual on the average velocity used for the pose update. It is
  exactly upstream when the residual is zero (verified bit-exact), and has zero oracle
  error. Endpoint cube velocities get their own loss blocks.
- **[V] Bryson nominals were scaled for a humanoid.** Upstream uses 1 cm / 0.02 rad; cube
  motion is sub-mm per step. Task-scaled values are 1 mm / 0.005 rad.
  1-step position error after 1000 updates (stationary = 0.12 mm):

  | nominals \ update | upstream GenCoord | + displacement residual |
  |---|---|---|
  | upstream (1 cm, 0.02 rad) | 4.59 mm | 1.15 mm |
  | task-scaled (1 mm, 0.005 rad) | 1.41 mm | **0.74 mm** |

  At 3000 updates: displacement + scaled reaches 0.40 mm (still not below stationary at
  one step); 8-step yaw R² is about 0.2. Gradient correlation with simulator finite
  differences is now positive (+0.2 to +0.4 at H = 8/16), but noisy with 8 starts.
- **[V] Joint servo:** a 0.2 rad target step reaches 8.7 rad/s within 6 ms and settles in
  about 50 ms. It is deterministic but steep within one control step; joint velocity is
  the largest residual loss term.

### E3: Do the corrected WM's gradients improve the real policy? (frozen WM, `runs/e3-frozen-*`)
Actor trained only through the frozen 3000-update WM (displacement + scaled nominals,
random-policy data). 4 actor updates per iteration; evaluated in the simulator on 64
fixed-seed resets.
- **[V] Real-simulator improvement from WM gradients alone.** lr 2e-4: mean signed yaw
  goes 0.0° → 5.4° (iteration 50) → 9.6° (iteration 100), and the negative command reaches
  +34.7°, with 0 % loss up to iteration 75.
- **[V] Model exploitation follows.** The positive command turns the cube the wrong way
  (−46° at iteration 125–150), and loss rises to 47–62 %. lr 1e-3 reaches the same failure
  by iteration 25–50 (44–53 % lost).
- **[V] It is a model error, not a conditioning bug.** Actor outputs differ strongly by goal
  (|a⁺ − a⁻| = 0.61 vs |a| = 0.32). In imagination the positive command gives +40° world
  yaw over 32 steps; in the simulator it turns negative.

### E4: Online WM refitting (full SuperMimic loop, `runs/e4-online-lr5e-4`)
Same as E3, but the WM keeps training on replay that now includes policy data.
- **[V] Online refitting corrects the direction error:** at iteration 100 both commands
  turn the right way (positive +6.1°, negative +16.2°), compared with −46° for the positive
  command under the frozen WM.
- **[V] New failure: 50 % cube loss.** The policy becomes violent: WM joint-velocity MSE
  goes 1.9 → 21, cube angular-velocity MSE 0.06 → 4.0, and imagined return (incl.
  bootstrap) is above the achievable maximum.
  **[H]** High-frequency action chatter drives both the cube loss and the model error
  (tested in E5).

### Feasibility without any model (`superdex.feasibility`, CEM over open-loop periodic gaits)
128 candidates × 4 resets, 12 iterations, 3 s episodes; final gait evaluated on 64 held-out resets.
- **[V] Both directions are feasible:**

  | direction | held-out signed yaw (mean / median) | success ≥90° | lost |
  |---|---|---|---|
  | negative | 77° / 80° | 28 % | 39 % |
  | positive | 54° / 48° | 16 % | 5 % |

  Positive rotation is harder for this hand and pose.

### E5: Action smoothness vs cube loss (`runs/e5-*`, online loop, action-rate penalty 0.1 → 1.0)
- **[V] Loss drops as predicted:** at iterations 75–100, E5a (lr 5e-4) loses 6 % and E5b
  (lr 2e-4) 0 %, against 50 % for E4 at the same iterations.
- **[V] Clear real-simulator learning in both directions** (E5a, 64 fixed-seed resets, 5 s):

  | iteration | env steps | mean signed yaw | positive cmd | negative cmd | success ≥90° | lost |
  |---|---|---|---|---|---|---|
  | 0 | 0 | 0.0° | 0.0° | 0.0° | 0 % | 0 % |
  | 100 | 118k | 9.4° | −10.6° | 29.4° | 0 % | 6 % |
  | 175 | 195k | 37.8° | 29.4° | 46.3° | 12.5 % | 28 % |
  | 225 | 246k | **80.8°** | 32.8° | **128.9°** | 12.5 % | 72 % |

  Baselines on the same resets: zero action 0.0°, random OU 0.3° (0 % success).
- **[V] The remaining problem is the trade-off:** later iterations spin faster but lose the
  cube more often. Survival is worth 0.5 /s against up to 1.0 /s for rotation (tested in E7).

### E6: Is the positive direction blocked by goal interference? (positive-only, `runs/e6-pos-only`)
- **[V] No.** Positive-only reaches −4.5°, 0°, −7.2° and +9.9° at iterations 25–100, no
  faster than the positive command inside the two-goal run (E5a: +17° at 150). Positive is
  intrinsically harder, consistent with CEM.

### Gradient usefulness after training (E5a final checkpoint, `superdex.diagnostics --quick`)
| | E1 (upstream WM) | E5a (fixed WM, trained) |
|---|---|---|
| corr(WM directional derivative, simulator finite difference), H = 8 | −0.08 | **+0.73** |
| same, H = 16 | −0.12 | **+0.58** |
| sign agreement on random directions (H = 8 / 16) | 0.52 / 0.48 | 0.66 / 0.70 |
| step along WM gradient raises simulator return (H = 8 / 16) | 0 % / 0 % | **100 % / 88 %** (random direction: 75 % / 62 %) |

- **[V] Exploitation on policy data.** Over 32 closed-loop steps, imagination predicts 61°
  of yaw and return 0.83; the simulator gives 17° and 0.12. On policy trajectories the
  multi-step WM error is no better than "stationary" (8 steps: 13.7 mm vs 13.1 mm).
  This explains the late-training collapse.

### E7: Is the collapse a reward-weighting problem? Is learning reproducible? (`runs/e7-*`)
- **[V] Alive bonus 0.5 → 1.5 does not prevent loss:** 47 % lost at iteration 125, with
  50° signed yaw.
- **[V] Seed 1 reproduces early learning** (negative command +23° at iteration 50, +30° at
  100) **and the late collapse** (56 % lost at 125). Note: the pretrained WM was fit on
  seed-0 data. Evaluations between checkpoints are noisy.

## December 12 recovery, implementation 199d42b

The historical entries above use earlier reward and drop accounting. The previous GPU launcher left simulation and replay on CPU. The simulator clipped targets outside the actuator ranges while imagination and the stored actions could disagree. Warmup and online updates also used different batch counts with one fixed-size CUDA graph input. These are defects or deployment risks. Their individual contribution to failed policies is unknown. The new code shares action bounds, excludes terminal spin, charges loss, samples actual contiguous transitions including the final successor, and calls the learner with one batch each time.

### Matched dynamics experiment

The question was whether better integration and scales improve prediction for identical actions and starts. The initial displacement implementation regressed eight-step joint RMSE from roughly 0.18 to 0.34 rad. On native OU rollouts, least squares on target error and current joint velocity gave endpoint coefficients 23.27 and 0.037, interval mean 34.06 and 0.243. The residual model uses rounded values and body velocity scales. An angular residual scale of 0.25 reduced eight-step yaw error on development data versus 0.7. Increasing angular persistence to 0.85 helped some moving windows but increased overall orientation error, so keep 0.5.

Run `scripts/py scripts/compare_main.py`. The reference is b50159a's representation and plus30 pilot loss. Both models use the same palm-up input, 256×3 hidden network, training replay (32×192), 320 updates of 128 four-step windows and seeds 42 and 43. Evaluation uses separate native trajectories from reset seed 205 and OU seed 206. These numbers compare models, not whole policies or the original sideways scene. Windows containing drops are excluded. This split also informed the persistence check, so reserve new episodes for future confirmation.

| Horizon | Position mm main → v2 | Orientation ° | Yaw MAE ° | Joint RMSE rad |
|---|---|---|---|---|
| 1 | 2.77 → 0.39 | 0.57 → 0.53 | 0.23 → 0.21 | 0.069 → 0.020 |
| 4 | 7.15 → 1.47 | 2.83 → 2.05 | 1.40 → 0.98 | 0.156 → 0.025 |
| 8 | 10.30 → 2.70 | 4.82 → 3.50 | 2.74 → 1.95 | 0.177 → 0.028 |

At H8 the stationary predictor was stronger on aggregate position and orientation (1.79 mm, 2.60°). Only 56 of 487 valid windows had at least 2° yaw. There v2 MAE was 9.69°, main 9.57°, stationary 11.05°. Aggregate improvements do not establish improved moving-contact prediction.

### Bounded CPU control pilots

Seed 0, 34,720 training transitions each. Reproduce from a new output directory with the following command. Replace gamma with 0.99 for the original arm or append task.max_action_change=0.25 for the slew arm.

```bash
scripts/py -m superdex.learn --preset cpu --out "$(mktemp -d runs/pilot-XXXXXXXX)" --set iterations=120 num_envs=32 eval_envs=16 hand.reset_bank=128 hand.threads=4 actor.horizon=8 actor.gamma=0.94 actor.batch=128 actor.updates_per_iter=2 actor.hidden=256,128 world.hidden=256,256,256 world.batch=128 pretrain_world=320 eval_every=20
```

| Final validation | Mean directed yaw | Surviving ≥90° | Drops | Return |
|---|---:|---:|---:|---:|
| Initial policy | 0.002° | 0/16 | 0 | 2.35 |
| Gamma .99 | 0.52° | 0/16 | 0 | 1.74 |
| Gamma .94 | 29.46° | 2/16 | 0 | 1.33 |
| Gamma .94 with smooth slew bound | 8.19° | 0/16 | 0 | 1.45 |

The .99 pilot had H8 gradient sign agreement of 57% on random directions. A 0.1 step along the model gradient improved measured return on 8/8 probes, but direct action penalties also contribute. H32 closed-loop yaw was +4.33° imagined and −0.25° measured. Shorter credit assignment was tested to reduce dependence on a poorly calibrated bootstrap. On 64 fresh resets at seed 202612 the .94 actor produced 5/64 surviving 90° turns, all negative, 4 drops, no full turns, median −0.27°, positive-command mean −20.06° and negative-command mean +51.71°. Eight-step imagined return 0.145 exceeded measured 0.036. Slew limiting reduced the validation gap but also suppressed progress. Keep it optional. Gamma .94 is a provisional rotation baseline. Returns remain below the initial hold and model exploitation remains a live concern.

### Verification

Locked upstream setup with cached wheels and NVIDIA Warp download, native CPU smoke, eight tests including Warp on CPU, checkpoint restart and transfer, and two rendered 250-frame 640×480 H.264 videos passed locally. The small-batch fit failed the initial 80-update reduction threshold (8.97 to 6.87). At 400 updates the loss reached 3.12. Uninterrupted and resumed CPU weights and replay agreed exactly. No local CUDA device was available. The GPU preset increases pretraining to 1,200 updates to test a larger model against the historical E2 fit curve. Its cost, convergence, CUDA capture and device parity remain unverified.

## 2026-12-29 · five-object pilot

Development baseline 876211b. Five-task implementation 0c51349 and d5a3676. All results in this section are CPU pilot measurements. No RTX training has been run by the development agent.

* Native MuJoCo, seed 42. The calibrated wrist primitive came from a bounded search using real position servos. The initial 50 Hz flight counter missed substep contacts. The corrected score checks all ten physics steps, uses uninterrupted net rotation and requires a final quiet catch. A zero-motion cup had earned 2.21 while the original flip reference averaged 0.99 across four validation attempts. Gating catch credit on airborne rotation changed the respective returns to approximately zero and 1.17. The gate is a differentiable surrogate. The stricter physical score determines success.
* One static pen grasp slipped about 96 mm after restoring from float32 and stepping 900 physics steps. Added a passive stability check and projected shaft heading. A 14 mm shift of opposing fingertip IK targets gave a successful ball reference. Search found no strict coin, pen or screwdriver witnesses in the four-world smoke run.
* A fixed eight-window native cube batch reduced model loss from 3.48 to 1.66 over 25 updates in an early probe. A five-epoch single-skill pilot before the reward change produced 2, 1, 1, 6, 0, 1 successes out of eight validation resets at epochs 0 through 5. The instability rules out a convergence claim.
* The original compound cylinder tool passed one-step checks on Warp CPU but produced nonfinite states with search seeds 42 and 44. Rounded handle and shaft geometry removed these failures on the same probe. The four-world tool reset at seed 3000042 still produced a nonfinite world after 37 substeps. That rejected row poisoned an unmasked gradient sum. Lowering tool contact impedance ratio from 100 to 10 yielded finite states on eight-world runs at 3000042, 144 and 142. Ratios of 20 with Newton and 100 with CG failed the native grasp filter under the tested proposals. One run also exceeded Warp's 64 constraint rows. The new allocation uses 192 rows and 48 contacts per world. The probe restricts gradients to valid starts and inactive slots never supply training targets. This changes the simulated contact model and requires fresh tool references.
* Before the impedance change the native two-epoch, four-world run had 2,576 usable collection transitions. On test seed 20261229 the policy achieved 2/16 cube flips versus 3/16 scripted, 13/13 ball shifts versus 13/13 scripted, and zero pen, coin and screwdriver successes on 12, 15 and 14 valid starts respectively. A different early build on seed 491030 had 4/16 cube successes versus 2/16 scripted. The small comparisons do not establish improvement. Frozen dynamics, independent-actor fine-tuning on the screwdriver with the pen goal, checkpoint resume, and video rendering ran in CPU smoke checks. No positive transfer result has been established.

### Wrist-assisted pilot after the tool fix

Seed 42, native MuJoCo, four worlds, two epochs, 2,710 valid collection transitions. Test reset seed 271835 yielded 11/16 flips for the actor versus 3/16 scripted, 15/15 ball shifts for both, and zero policy successes on pen (13 valid), coin (14) and screwdriver (14). Four-step orientation error in degrees for model versus stationary was 13.91 / 30.79 on cube, 3.64 / 2.17 on pen, 12.48 / 8.61 on coin, 2.53 / 0.47 on ball and 12.84 / 13.42 on screwdriver. The same checkpoint on flip reset seeds 20261229 and 491030 gave 11/32 versus 12/32 and 10/32 versus 6/32. Evaluating just the flip restored the latter result. These are different resets of one training seed.

The five-task Warp CPU smoke run collected 2,002 valid transitions. A separate 32-world search identified an additional wrist trajectory. After including this proposal and reranking it in the simulator, a four-world Warp CPU flip smoke test yielded 4/4 catches with both script and actor. No improvement is established. All 21 CPU tests passed including Warp.

## 2026-12-30 · Fixed palm and five reference controllers

Implementation c179ac0, based on 5315af2. CPU only. Hypothesis: calibrating the launch and reducing corrections near the reference should preserve nominal skills. Generalization requires additional measurements with the corrective actor active.

* The original wrist script used only the mount. Removing those four joints made the old cradle unusable for a finger toss. The first default cube pinch search failed to find a stable grasp. Opposing tip IK and preload around the lower edges gave a stable reset. A native search over two 20 ms finger commands followed by a return to preload yielded 282 ms continuously airborne, 119 mm rise and 3 fingertips throughout the last 150 physics steps. No palm touches were measured in 800 steps. Peak joint speed about 39 rad/s and peak servo effort about 2.14 N·m are simulator observations. The XML lacks a hardware torque-speed envelope. This does not verify operation on a physical LEAP hand.
* The generic sine commands failed to give usable pen, coin or tool references in the earlier pilot. Bounded simulator shooting over four knots gave a coin turn and screwdriver twist. Direct pen search rotated the shaft but lost the pen. A separate launch and reception search gave a 354° heading change and final 0.42 s hold. All five commands were rechecked using the original task criteria and the new stricter fixed-palm flip. The ball reference still uses IK.
* Native ablation, seed 42, six worlds per task, two epochs, 36 warmup updates per task, two actor and eight dynamics updates per task per epoch, batch 32. Run `bash scripts/train_multitask.sh --device cpu --all --smoke --num-envs 6 --pretrain 36 --epochs 2 --actor-updates 2 --world-updates 8 --batch 32 --no-video` and append `--no-feedback` for unrestricted corrections. Feedback scaling preserved all five exact calibration starts with zero correction. On validation, final unrestricted versus scaled successes were cube 2/6 vs 1/6, pen 0/5 vs 0/5, coin 0/5 vs 0/5, ball 5/5 vs 5/5 and tool 0/5 vs 2/5. Usable transitions differed due to early drops, 4,424 vs 4,370. This is a mixed result.
* The two-epoch feedback checkpoint was tested on 16 attempts per skill with seed 604927. The constant grasp scored zero on every task. H4 is the mean geodesic prediction error in degrees on policy trajectories. The last column is the fraction of starts where a small step along the model action gradient beat a step against it in the initial training probe, with four valid starts for ball and six for other tasks.

| Skill | Policy | Script | Policy drops | H4 model / stationary | Probe |
|---|---:|---:|---:|---:|---:|
| Finger flip | 7/13 | 5/13 | 1/13 | 14.53 / 35.41 | 0/6 |
| Pen spin | 0/13 | 0/13 | 10/13 | 57.33 / 50.61 | 3/6 |
| Coin roll | 1/12 | 1/12 | 3/12 | 20.33 / 20.47 | 4/6 |
| Ball shift | 14/14 | 14/14 | 0/14 | 3.07 / 0.46 | 1/4 |
| Tool twist | 4/13 | 2/13 | 0/13 | 6.72 / 4.79 | 2/6 |

* Pen follow-up seed 604928, 128 attempts, 106 valid, zero successes for both. In a separate native first-grasp perturbation probe (32 draws per scale, NumPy seed 31), median shaft separation from nominal at 60 ms was 0.01° for joint jitter SD 0.00001 rad, 21.24° at 0.0001 rad and 22.04° at 0.0015 rad. Investigate a more robust launch before interpreting more training as a solution.
* Warp CPU reference check with native commands gave successes only for the cube and ball. Small perturbations of commands in separate 48-world searches produced 7 tool successes and one pen success. The coin had zero in three 48-world and six 36-world batches. Repeated nominal starts in these searches measure candidate feasibility only. No CUDA claim.
* `bash scripts/train_five.sh --warp-cpu --smoke` finished one epoch with 2,434 usable transitions. The reloaded checkpoint reproduced all five native calibration motions. At native test seed 2000042 the actor got 3/16 cube, 0/14 pen, 0/14 coin, 15/15 ball and 1/13 tool. The script got 1/16, 0/14, 0/14, 15/15 and 3/13. The tool regression and mixed gradient probe argue against assuming improvement. No transfer claim. All 22 tests passed with CHECK_WARP=1.
