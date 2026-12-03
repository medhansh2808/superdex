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
