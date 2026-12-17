# ProtoAGI v4.1 — Build Manifest

**Built:** 2026-12-16
**Source blueprint:** `protoagi_v4.0_directory_consolidated.md` (v4.0 source) + `Pasted Content_1797384624292.txt` (v4.1 blueprint)
**Software VERSION:** `4.1`
**DEMONSTRATED_STAGE:** `2.9` (unchanged)
**CURRICULUM_STAGE:** `0` (separate from VERSION)

## Verification status

| Suite | Result |
|---|---|
| v4.0 49 self-tests (`env.py --test`) | **49/49 PASS** |
| v4.1 T01–T25 + Tier-2 (`tests/test_v41.py`) | **32/32 PASS** |
| New module self-tests (auditor, curriculum_gate, recovery_sm, manifold, reward) | **5/5 PASS** |
| Knockdown benchmark smoke test | **PASS** (runs without crash) |

Run all four: `bash run_all_tests.sh`

## Files modified from v4.0

| File | Change | Patch IDs |
|---|---|---|
| `cognition.py` | Major: HumanModel + AutoPilot v4.1 patches | S.1–S.13 |
| `env.py` | VERSION bump; attach RecoverySM + TransitionAuditor to each autopilot | S.9, S.10, S.13 |
| `config.json` | VERSION=4.1; add RECOVERY/LEARNING/REWARD/CURRICULUM/COMMITMENT/MANIFOLD/AUDIT sections | S.13 |
| `config_dyad.json`, `config_meta.json`, `config_neuro.json` | VERSION=4.1 | S.13 |
| `CHANGELOG.md` | v4.1 entry prepended | S.13 |
| `README.md` | v4.1 section prepended; model classification label | S.13 |
| `autopilot.json` | v4.1 schema stub (q1/q2/traces/_update_counter/key_variant/manifold_beta) | S.13 |

## New files (v4.1)

| File | Purpose | Patch |
|---|---|---|
| `auditor.py` | `TransitionAuditor` — hash-chained event log; tamper-evident | S.10 |
| `curriculum_gate.py` | `can_advance` / `maybe_advance` / `maybe_rollback` / `validate_stage`; Wilson CI95 | S.6 |
| `recovery_sm.py` | `RecoverySM` — 8-state machine; `UPRIGHT_VERIFIED` requires 30-tick sustained window; reversible | S.9 |
| `manifold.py` | `compute_dG` — auxiliary recovery-manifold distance; never authorizes | S.12 |
| `reward.py` | `physical_recovery_valid`, `compute_reward_parts`, `detect_oscillation`, `gate_predicates`, `snapshot_from_human` | S.2 |
| `tests/__init__.py` | tests package marker | — |
| `tests/test_v41.py` | T01–T25 + Tier-2 falsification suite (32 tests) | Section P |
| `experiments/run_ablations.py` | Experiment matrix runner (Section O) | Section O |
| `run_all_tests.sh` | Full verification suite runner | — |
| `V4_1_MANIFEST.md` | This file | — |

## Patch summary (S.1–S.13)

| ID | Patch | Status |
|---|---|---|
| S.1 | Double-Q: per-table traces, deterministic alternation, `done`, replay no-trace | ✅ implemented + tested (T13, T21, T22) |
| S.2 | Reward decomposition + validity + anti-oscillation + full ablation | ✅ implemented + tested (T04, T12, T17) |
| S.3 | `spawn_supine` / `spawn_seated` full reset | ✅ implemented + tested (T19) |
| S.4 | `leg_locked` honored in `_gait_targets` + `step_physics` override | ✅ implemented |
| S.5 | Torque clamp (Option A: ±`eff*0.1`) | ✅ implemented + tested (T08) |
| S.6 | Curriculum multi-condition + reversible (external gate) | ✅ implemented + tested (T11) |
| S.7 | `_key_v2` (19-field; EXPERIMENTAL, default v1) | ✅ implemented + tested (key_v2_smoke) |
| S.8 | `pose_name` display-only; `_pose_override_active` gates gait | ✅ implemented + tested (T06) |
| S.9 | `RecoverySM` — 8-state, sustained window, reversible | ✅ implemented + tested (T16, T24, sm_sustained_window) |
| S.10 | `TransitionAuditor` — hash-chained, tamper-evident | ✅ implemented + tested (T14, T25, auditor_chain_consistency) |
| S.11 | Action commitment — bounded, safety aborts, no forced success | ✅ implemented + tested (T23) |
| S.12 | `d_G` manifold — auxiliary only, default beta=0.0 | ✅ implemented + tested (MAN_01) |
| S.13 | VERSION=4.1; docs; autopilot.json schema | ✅ implemented + tested (version_is_4_1) |

## Defect register closure (D1–D24)

| ID | Defect | Resolution |
|---|---|---|
| D1 | Shared eligibility traces | S.1: per-table `traces={"q1":{},"q2":{}}` |
| D2 | Replay double-decays traces | S.1: `_replay_update` separate routine, no trace access |
| D3 | No terminal flag | S.1: `done` param; `target=r` if done; traces cleared |
| D4 | Single-scalar reward | S.2: `_reward_decomposed` with 7 named parts |
| D5 | `+1.2` fires on any prone drop | S.2: `_physical_recovery_valid` 5-condition gate |
| D6 | `spawn_supine` incomplete reset | S.3: full reset of 16+ fields |
| D7 | `leg_locked` inert | S.4: honored in `_gait_targets` + override |
| D8 | Pelvis desired clobber | S.3: set to 0.9 (match `step_physics`) |
| D9 | Torque clamp partial | S.5: Option A clamp full acceleration |
| D10 | `centred` not COM-over-support | Documented (T20); research variant deferred |
| D11 | `ablate_push_reward` incomplete | S.2: zeroes recovery + progress + terminal |
| D12 | Curriculum single-max, irreversible | S.6: external gate, multi-condition, reversible |
| D13 | `_key` omissions | S.7: `_key_v2` experimental; default v1 |
| D14 | `pose_name` gates gait | S.8: `_pose_override_active` boolean |
| D15 | No recovery state machine | S.9: `RecoverySM` |
| D16 | No transition auditor | S.10: `TransitionAuditor` |
| D17 | No action commitment | S.11: bounded commitment |
| D18 | No manifold distance | S.12: `d_G` auxiliary |
| D19 | Benchmark direct writes | S.10: `physical_write_scope` context manager |
| D20 | Version drift | S.13: single VERSION=4.1 source |
| D21 | Missing files | All v4.0 files extracted from consolidation |
| D22 | Kinematic not rigid-body | Labeled in README + cognition.py docstring |
| D23 | `centred` gate weaker than appears | Documented (T20); same as D10 |
| D24 | `recovery_progress` plain attribute | S.3 reset; authority boundary documented |

## How to run

```bash
# Unzip
unzip protoagi_v4.1.zip
cd protoagi_v4.1

# Install pygame (headless rendering)
pip install pygame-ce

# Full verification
bash run_all_tests.sh

# Individual suites
SDL_VIDEODRIVER=dummy python env.py --test          # 49 v4.0 self-tests
python tests/test_v41.py                             # 32 v4.1 tests
python auditor.py && python curriculum_gate.py \
  && python recovery_sm.py && python manifold.py \
  && python reward.py                                # 5 module self-tests

# Benchmarks
SDL_VIDEODRIVER=dummy python env.py --knockdown 20   # knockdown (both rates)
SDL_VIDEODRIVER=dummy python env.py --ablate         # ablation matrix
python experiments/run_ablations.py --n 50 --seeds 42 43 44  # full experiment matrix
```

## Honesty labels

- **Model:** simplified forward-kinematic humanoid (NOT rigid-body).
- **Hash chain:** tamper-evident, NOT tamper-proof.
- **Heuristics:** joint masses, stiffness/damping, balance gains, prone dynamics, support polygon, ZMP, reward weights, d_G weights, UPRIGHT thresholds — all heuristic, not biomechanically validated.
- **DEMONSTRATED_STAGE:** 2.9 (NOT advanced by this revision).
- **No claim** of biological plausibility, clinical validity, or real-world human recovery capability.
