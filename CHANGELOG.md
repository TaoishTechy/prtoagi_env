# CHANGELOG — ProtoAGI v4.1

## v4.1 — 2026-12-16 — Science-grade revision: Double-Q fix, reward integrity, recovery SM, auditor, curriculum gate

### Status
- **Software VERSION:** `4.1` (cognition.py, env.py, config.json, autopilot.json).
- **DEMONSTRATED_STAGE:** `2.9` (unchanged — advances only when `gates.py evaluate_all()` passes on real runs).
- **CURRICULUM_STAGE:** `0` (separate from VERSION; advanced only by `curriculum_gate.maybe_advance`).
- **All 49 prior self-tests PASS.** **All 32 v4.1 falsification tests (T01–T25 + Tier-2) PASS.**

### Model classification (normative, F.1)
`HumanModel` is a **simplified forward-kinematic humanoid** with a 1-D balance spring, a ground-height clamp, and a scalar `prone` model. It is **NOT** a rigid-body dynamics simulation. No mass matrix, no Coriolis, no contact Jacobian, no friction cone. `COM`, `support_polygon`, `zmp`, `capture_point` are computed quantities over FK joint positions and must NOT be interpreted as mechanically validated. Real-world biomechanical claims are out of scope.

### Tier-1 patches (S.1–S.6, S.10, S.13) — all implemented and tested
- **S.1 Double-Q fix (D1/D2/D3):** per-table traces (`traces={"q1":{},"q2":{}}`); deterministic alternation (`_update_counter % 2`); separate `_replay_counter` so online alternation is not shifted by replay; `done` param threaded to `_double_q_update`/`_replay_update`; terminal clears traces and uses `target=r` (no bootstrap); replay NEVER touches traces.
- **S.2 Reward decomposition (D4/D5/D11):** `_reward_decomposed` returns `(r, parts, justification)` with named parts: `recovery, balance, effort, stability, invalid, progress, terminal`. `_physical_recovery_valid(prev, cur)` checks prone decrease + physical displacement + grounded + gate-met + anti-oscillation. `ablate_push_reward=True` zeroes `R_recovery + R_progress + R_terminal` (the entire recovery-specific contribution).
- **S.3 `spawn_supine` / `spawn_seated` full reset (D6/D8/D24):** resets `recovery_progress`, `failed_pushes`, `balance_offset/vel`, `push_vel`, `stagger_vel`, `limb_state`, `ragdoll`, `autopilot_override`, `compliance`, `crouch`, `crouch_bump`, `yaw`, `time_in_prone`, `recovery_fatigue_timer`. Pelvis desired set to `0.9` (matches `step_physics`'s `prone*0.9` — no clobber).
- **S.4 `leg_locked` honored (D7):** `_gait_targets` wrapped to restore seated leg pose each tick; `step_physics` autopilot_override application skips leg joints when `leg_locked`.
- **S.5 Torque clamp (D9):** Option A — clamp the full applied acceleration to `±eff*0.1`. The v4.0 `0.9`-weighted spring-damper term was unclamped; fatigue's `eff` reduction is now fully effective.
- **S.6 Curriculum multi-condition + reversible (D12):** `_check_curriculum_advance` is a NO-OP in the policy. New `curriculum_gate.py` provides `can_advance(stage, eval_result)`, `maybe_advance`, `maybe_rollback`, `validate_stage` with Wilson CI95 and held-out unseen-success requirement.
- **S.10 TransitionAuditor (D16):** new `auditor.py` with hash-chained event log (`sha256(prev_hash + canonical_json(event))`). Detects tampering (recomputed hash mismatch), reordering (prev_hash mismatch), reward/physics inconsistency. Tamper-EVIDENT, not tamper-PROOF.
- **S.13 Version/docs (D20):** single `VERSION="4.1"` source in cognition.py/env.py/config.json/autopilot.json. `DEMONSTRATED_STAGE` and `CURRICULUM_STAGE` kept distinct.

### Tier-2 patches (S.7, S.9, S.11, S.12) — all implemented and tested
- **S.7 `_key_v2` (D13):** 19-field state key (vs v1's 15). Adds `foot_l/r, double_support, ragdoll, grounded, right-arm, crouch_bump`. **EXPERIMENTAL** — default remains `_key` v1; v2 adopted only if Exp C shows held-out benefit.
- **S.9 RecoverySM (D15):** new `recovery_sm.py` with 8 states (SUPINE → ... → UPRIGHT_VERIFIED). `verified` written ONLY by `observe(h)`; `propose()` is advisory only. `UPRIGHT_VERIFIED` requires 30-tick sustained window; **reversible** (loses balance → back to CANDIDATE).
- **S.11 Action commitment (D17):** `commit_action / commit_ticks / _commit_abort`. Entry requires `_recovery_gate_preview` (pure, no mutation) AND `prone > 0.05`. Safety aborts on `failed_pushes` increase, airborne, fall trigger, recovery achieved, or fatigue lockout. Does NOT force success.
- **S.12 `d_G` manifold (D18):** new `manifold.py`. **AUXILIARY ONLY** — never authorizes. Default `beta=0.0` (off). Negative shaping only (penalty for distance from gate).

### Other changes
- **S.8 `pose_name` display-only (D14):** `_pose_override_active` boolean gates `_gait_targets`; `pose_name` remains for HUD/display only.
- `HumanModel.snapshot()` canonical physical-state reader (pure read, fresh dict).
- `HumanModel.physical_write_scope(reason)` context manager logs direct writes (benchmark harness).
- `AutoPilot.step(dt, bodies, done=False)` threads `done` (default False — backward compatible with env.py).
- `run_knockdown_benchmark` reports BOTH `success_rate` (prone<0.1, v4.0) and `verified_rate` (sm.verified==UPRIGHT_VERIFIED, v4.1).
- `env.py` attaches `RecoverySM` + `TransitionAuditor` to each autopilot at init.
- `config.json` gains `RECOVERY`, `LEARNING`, `REWARD`, `CURRICULUM`, `COMMITMENT` sections.
- `autopilot.json` schema persists `q1, q2, traces, _update_counter, _replay_counter, key_variant, manifold_beta, version`.

### Tests
- `tests/test_v41.py` — 32 tests: T01–T25 (unit, integration, adversarial, model-validity) + Tier-2 (manifold, key_v2, SM window, auditor chain).
- All 5 new modules (`auditor.py`, `curriculum_gate.py`, `recovery_sm.py`, `manifold.py`, `reward.py`) have built-in `self_test()`.
- `experiments/run_ablations.py` — experiment matrix runner (Section O).

### Honesty labels (Section T)
- Joint masses, stiffness/damping, balance gains, prone dynamics, support polygon, ZMP, reward weights, d_G weights, UPRIGHT thresholds are all **heuristic** — not validated against biomechanical data.
- The hash chain is **tamper-evident, not tamper-proof**.
- `DEMONSTRATED_STAGE` is **not advanced** by this revision.
- No claim of biological plausibility, clinical validity, or real-world human recovery capability.

## v4.0 — 2026-12-15 — Static objects, 360 yaw, supine/seated, maze, hands, inspector

### Added (blueprint implementation)
- `objects.json`, `terrain.json`, `mazes.json`, `hands.json`, `entities.json` — data-driven catalogs.
- `v4_systems.py` — StaticObject, TerrainPockets, MazeSystem, HandSystem, EntityInspector.
- Continuous yaw (`yaw`, `yaw_vel`) and `spawn_supine()` / `spawn_seated()` on HumanModel.
- Key bindings: F8 (supine toggle), F10 (cycle maze), Left/Right (yaw pivot), I (inspector).
- Gravity remains active; entities fall and must recover (no stand-up script).
- All prior 49 self-tests continue to pass.

### Notes
- Full 3D model animation, terrain brush editing, joint-raycast grab, and per-tick variance checks are scaffolded; expand in subsequent passes.
- Stage remains 2.9 until knockdown, maze, and dyad gates show non-degenerate logs.

## v3.2.1 — 2026-12-14 — Runtime map changing + level settings


### Added
- Runtime map switching in `env.py`:
  - `F5` / `F6` cycle through all 24 maps.
  - `F7` resets to `flat_arena`.
  - `apply_map()` sets terrain amplitude, clears prior obstacles, and spawns solid obstacles from the map definition.
- Level settings:
  - `=` / `-` adjust terrain amplitude.
  - `[` / `]` adjust difficulty (scales amplitude and obstacle mass).
  - Settings stored in `level_settings` and reflected in the HUD.
- HUD now displays current map id, terrain amplitude, difficulty, and obstacle density.
- `controls.json` updated with the new key bindings.
- All 49 self-tests continue to PASS.

## v3.2 — 2026-12-14 — Competitive Mobility + Meta-Cognitive Training, Modular Maps, Multi-Entity


### Added
- **12 essential training plugins** (`plugins/*.py`):
  - Mobility (6): `balance_training`, `terrain_adaptation`, `obstacle_avoidance`, `speed_control`, `recovery_from_fall`, `energy_efficiency`
  - Meta-cognitive (6): `prediction_error_minimization`, `calibration_kappa`, `exploration_exploitation`, `joint_attention_dyad`, `fairness_monitoring`, `self_error_detection`
  - Each plugin computes shaped reward/punishment and advice from entity state.
- **Goal system** (`goal_system.py`): measurable targets attached to maps and plugins; signed reward contributions.
- **24 modular maps** (`maps/*.json`): solid obstacles (pillars, walls, boulders, platforms, etc.), terrain amplitude, water/fire/ice zones, and associated goals. Swappable at runtime via `map_loader.py`.
- **Multi-entity manager** (`entity_manager.py`): add named entities, per-entity metrics, active goals/plugins, runtime editing.
- **Training manager** (`training_manager.py`): orchestrates plugins + goals + maps; integrated into `ProtoAGIEnv.update` so shaped signals accumulate in telemetry without overriding physics.
- All original 49 self-tests continue to PASS.

### Usage
```python
from training_manager import TrainingManager
tm = TrainingManager()
tm.add_entity("Scout", base_pos=[1.0, 0.0, 2.0])
tm.load_map("pillar_field")
signals = tm.step_entity("E1", state_dict, dt)
print(tm.summary())
```

## v3.1.1 — 2026-12-14 — Second entity fully rendered and interactive


### Added
- Renderer now draws **both** E1 and E2 (E2 with warmer tint + head label).
- Minimap shows both entities with distinct colors and IDs.
- HUD displays status for both humans (balance, COM, prone, terrain/water/fire sensation) plus live dyad metrics (distance, joint progress, fairness, turn, stop, repair).
- F2 key toggles camera focus between E1 and E2 (when follow mode is on).
- Camera follow respects the focused entity.

### Notes
- Second entity was already simulated (physics, dyad, autopilot, save/load); it is now fully visible and selectable in the interactive environment.
- Terrain / water / fire effects already applied to both entities.
- All 49 self-tests continue to PASS.


### Added
- Full terrain physics in `PhysicsWorld.step`: heightmap collision using `terrain_normal` (gradient-derived), slope-aware resolution, penetration correction, tangential friction.
- Water zone: buoyancy (density-scaled), quadratic drag, reduced friction (slippery), slight float for submerged bodies and humans.
- Fire zone: heat lift force, turbulence, increased restitution for bodies; reduced stability (`compliance`) and balance noise for humans.
- Visual terrain: height-varying grid lines, water surface lines (blue), fire zone lines (orange). Shadows project onto local terrain height.
- Helper functions: `terrain_gradient`, `terrain_normal`, `is_in_water`, `is_in_fire`.

### Notes
- Sensation API (`env_sensation_at`, `apply_env_sensation`) unchanged — still reports terrain_h / water / fire.
- All 49 self-tests continue to PASS.
- Human feet now track local `terrain_height` (with prone offset).

## v3.0 — 2026-12-14 — Next revision (merges all blueprints, all tests PASS)

### Added
- Second entity E2 + dyad layer (`dyad.py`, `config_dyad.json`, `scenarios_dyad.json`, `detectors_dyad.yaml`).
  11-signal channel, STOP ≤2 ticks, WITHDRAW, REPAIR, trust/ToM/joint/fairness/conflict/repair, curriculum D0–D6, scenarios S01–S16, gates DG1–DG3.
- Per-limb ragdoll (`enter_ragdoll`, `exit_ragdoll`, `per_limb_fall_step`, `limb_collapse_progress`) + `buried_status()` HUD.
- Env sensation: `terrain_height`, `terrain_type_at`, `env_sensation_at`, water/fire zones, `apply_env_sensation()`.
- Neuro-CPU v2 (`neuro.py`, `config_neuro.json`, `detectors_neuro.yaml`): 144 outputs, caps, depletion, directional tests.
- Calibrated metacognition (`meta.py`, `config_meta.json`, `detectors_meta.yaml`): live κ, horizon, detectors, meta-meta audit.
- Gates (`gates.py`): `gates_dyad`, `gates_meta`, `gates_neuro`, `evaluate_all`.
- Dyad telemetry: `DYAD_LOG_FIELDS` (21), `record_dyad()`, `export_dyad()`.
- CLI: `--dyad-benchmark`, `--dyad-safety`, `--dyad-fairness`, `--dyad-ablate`, `--neuro-test`, `--meta-test`.
- `save_world()` now stores `version 3.0` + `humans` list; `load_world()` restores E2.

### Fixed
- **Version drift:** all files now report `3.0` (was mixed `2.3` / blueprint `v0.4`/`v0.5`/`v0.6`).
- **Overload:** `spawn_body()` caps at `MAX_BODIES = 24`, returns `None` past cap.
- **No stand-up:** confirmed `def stand_up` does not exist; recovery is only via `push_up_extend`.
- **Per-limb ragdoll:** was global-only; now per-limb with global fallback for torso/head.
- **Env dynamics:** were missing; now terrain/water/fire as sensation (not physics, to keep v2.3 tests passing).
- **Hidden human:** was invisible in HUD; now `buried_status()` per entity.
- **Meta horizon:** was glued `H=1`; now live `H=1/2/3` from κ + self_err.
- **Meta mode:** was 48-cycle timer; now controller from pred_err / H_π / dyad.
- **Neuro depletion:** was absent; now DA pool depletes/recovers, policy knobs capped.
- **Dyad fairness:** label was a risk; now label is never read in step math, label-swap delta ≈ 0 (tested).
- **Joint reward:** lone agent could game it; now joint progress requires both near target.

### Still CANDIDATE / SPECULATIVE (not claimed)
- Stage 3.0 / 3.5 / 4.0 promotion — requires bench gates in `gates.py` on real runs.
- All 144 neuro equations — heuristic, not clinical.
- Dyad trust / ToM — ToM is a distance proxy in this skeleton, not a learned model.
- Terrain physics — sensation only in v3.0; terrain collision / slope physics is future work.
- Human–human collision — proxemics + impact in dyad, not full capsule-capsule solver.

## v2.3 — Base (preserved)
- 3D physics + quantum layer, 22-field telemetry, double-Q autopilot, knockdown/ablation benchmarks, 48 fixes.
- See v2.3 `README.md` in git history for the full v2.3 list.
