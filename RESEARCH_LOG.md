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

(in progress)
