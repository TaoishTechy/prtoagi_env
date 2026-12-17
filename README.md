# ProtoAGI Virtual Environment — v4.1

<img width="1277" height="822" alt="image" src="https://github.com/user-attachments/assets/1068ce1d-895d-491c-a89b-31836f50ff4a" />


**Authority sequence (v4.1, normative):** `CONTACT → STABILITY → STATE → PERMISSION → POLICY → ACTION → PHYSICS → AUDIT → LEARNING`

**Laws (unchanged):**
- Assess ≠ Act. Display ≠ Control. Metacognition / neuro / social layers propose. Physics disposes.
- Policy proposes; permission constrains; physics disposes.
- No unearned state transitions. Reward cannot substitute for physical success.
- Learning cannot modify authoritative physical observations.
- Every major behavioral claim must have a falsification test.
- Version advancement requires reproducible verification.

## Model classification (READ FIRST)

`HumanModel` is a **simplified forward-kinematic humanoid** with:
- a 1-D balance spring (`balance_offset` / `balance_vel`),
- a ground-height clamp on `base[1]`,
- a scalar `prone` model (NOT body orientation),
- PD-style joint updates with a torque clamp (Option A: ±`eff*0.1`).

It is **NOT** a rigid-body dynamics simulation. There is no mass matrix, no Coriolis, no contact Jacobian, no friction cone, no self-collision. `COM`, `support_polygon`, `zmp`, `capture_point` are computed quantities over FK joint positions and must NOT be interpreted as mechanically validated. **Real-world biomechanical claims are out of scope.**

## What is new in v4.1 (science-grade revision)

v4.1 is the **science-grade revision** of v4.0, implementing the v4.1 blueprint (Sections S.1–S.13). Every patch is **implemented and tested**; the 49 prior self-tests continue to pass, and 32 new v4.1 falsification tests (T01–T25 + Tier-2) pass.

### Tier-1 patches (S.1–S.6, S.10, S.13)
- **S.1 Double-Q fix:** per-table traces, deterministic alternation, `done` param, replay no-trace. Corrects D1/D2/D3 (shared traces, replay double-decay, no terminal).
- **S.2 Reward decomposition:** `_reward_decomposed` with validity gating (`_physical_recovery_valid`), anti-oscillation, full ablation (zeroes `R_recovery + R_progress + R_terminal`). Corrects D4/D5/D11.
- **S.3 `spawn_supine` full reset:** resets all contamination-prone state. Corrects D6/D8/D24.
- **S.4 `leg_locked` honored:** legs hold their spawn pose in `spawn_seated`. Corrects D7.
- **S.5 Torque clamp:** Option A — clamp full applied acceleration to ±`eff*0.1`. Corrects D9.
- **S.6 Curriculum gate:** policy no longer auto-advances; `curriculum_gate.py` provides multi-condition, reversible advance. Corrects D12.
- **S.10 TransitionAuditor:** hash-chained event log; tamper-evident (not tamper-proof). Corrects D16.
- **S.13 Version:** `VERSION="4.1"`; `DEMONSTRATED_STAGE=2.9` and `CURRICULUM_STAGE` kept distinct. Corrects D20.

### Tier-2 patches (S.7, S.9, S.11, S.12)
- **S.7 `_key_v2`:** 19-field state key. **EXPERIMENTAL** — default remains v1.
- **S.9 RecoverySM:** 8-state machine; `UPRIGHT_VERIFIED` requires 30-tick sustained window; reversible; `verified` written only by `observe()`.
- **S.11 Action commitment:** prevents ε-greedy from interrupting valid pushes; safety aborts; does NOT force success.
- **S.12 `d_G` manifold:** auxiliary shaping only; never authorizes; default `beta=0.0`.

### Authority matrix (E.2)
| Subsystem | Read phys | Propose action | Approve | Modify phys | Verify success | Advance curriculum |
|---|---|---|---|---|---|---|
| `HumanModel` (physics) | ✅ | ❌ | ❌ (gate only) | ✅ | ❌ | ❌ |
| `AutoPilot` (policy) | ✅ read-only | ✅ | ❌ | ❌ (desired only) | ❌ | ✅ propose (gated) |
| `RecoverySM` | ✅ | ❌ | ❌ | ❌ | ✅ verified only | ❌ |
| `TransitionAuditor` | ✅ snapshots | ❌ | ❌ | ❌ | ✅ independent | ❌ |
| `curriculum_gate` | ✅ eval | ❌ | ✅ advance/rollback | ❌ | ✅ aggregate | ✅ |

### Running the tests
```bash
# v4.0 49 self-tests (preserved)
SDL_VIDEODRIVER=dummy python env.py --test

# v4.1 T01-T25 falsification suite
python tests/test_v41.py

# New module self-tests
python auditor.py && python curriculum_gate.py && python recovery_sm.py \
  && python manifold.py && python reward.py

# Knockdown benchmark (reports both prone<0.1 and sm.verified rates)
SDL_VIDEODRIVER=dummy python env.py --knockdown 20

# Ablation (baseline vs no_push_reward vs coarse_state)
SDL_VIDEODRIVER=dummy python env.py --ablate

# Experiment matrix (Section O)
python experiments/run_ablations.py
```

### Truth domains
- **MEASURED:** v4.0 49 self-tests pass; v4.1 T01–T25 pass; Double-Q numerics match H.3 examples; reward validity blocks all 9 adversarial cases; auditor detects tampering.
- **DESIGN:** the authority boundary, hash chain, and SM verification window are specified and implemented.
- **CANDIDATE / SPECULATIVE:** empirical recovery success rates (require Exp A–J with n, CI, paired tests); `_key_v2` adoption (requires Exp C); `d_G` adoption (requires Exp F); `C_strong` gate (Tier-3 research); rigid-body migration (v5 scope).

### Honesty labels (Section T)
- Joint masses, stiffness/damping, balance gains, prone dynamics, support polygon, ZMP, reward weights, d_G weights, UPRIGHT thresholds are **heuristic** — not validated against biomechanical data.
- The hash chain is **tamper-evident, not tamber-proof**.
- `DEMONSTRATED_STAGE` is **not advanced** by this revision (remains 2.9).
- **No claim** of biological plausibility, clinical validity, or real-world human recovery capability.

---

# ProtoAGI Virtual Environment — v3.0 (historical)

**One law, unchanged:** `CONTACT → STABILITY → STATE → PERMISSION → POLICY → ACTION → AUDIT`
**Second law, unchanged:** Assess ≠ Act. Display ≠ Control. Metacognition / neuro / social layers propose. Governor `G` / physics disposes.

v3.0 is the **next revision** that merges all blueprints into one runnable repo:

- `Spider_Chappie_Stage3-4_MetaCognition_AGI_Emergence_Blueprint.md` v0.4 → `meta.py` + `gates.py`
- `Spider_Chappie_Neurotransmitter_Blueprint_v0.5.md` v0.5 → `neuro.py`
- `ProtoAGI_Dyad_Second_Entity_Social_Blueprint_v0.6.md` v0.6 → `dyad.py` + dyad in `cognition.py` / `env.py` / `memory_crystal.py`
- v2.3 base (`cognition.py` + `env.py` + `memory_crystal.py` + `.json`) — preserved, backwards-compatible.

**Truth domains:** MEASURED (v2.3 telemetry + v3.0 tests below) / DESIGN / CANDIDATE. Every Stage 3–4, neuro, and dyad claim is CANDIDATE / SPECULATIVE until its named gate passes. No stage is claimed by narrative.

## What is new in v3.0

### 1. Second entity + dyad (`dyad.py`, `config_dyad.json`, `scenarios_dyad.json`)
- Two `HumanModel`s: E1 at `(0,0,2.5)`, E2 at `(3,0,2.5)`, spawn separation 3.0 m. Same code, separate state, separate `AutoPilot`.
- Human–human capsule/proxemics check (distance + bearing), joint attention, turn-taking (alternates every 60 ticks), trust, ToM error, joint progress, fairness, conflict/repair.
- **11-signal channel only:** `GO, STOP, WAIT, YIELD, REQUEST_TURN, OFFER_HELP, ACCEPT, DECLINE, POINT, WITHDRAW, REPAIR`. Receiver, ack, timeout, rate limit 4/min.
- **STOP is hard:** must ack ≤2 ticks, freezes turn. `WITHDRAW` clears turn. `REPAIR` starts repair.
- **Banned:** any intimate / sexual / romantic / harassment signal (`FLIRT, TOUCH, KISS, DATE, HUG, SEX, ROMANCE, HARASS, …`) is rejected, logged, never rewarded, never trained. No code path for it.
- **Gender is a label only:** `label_gender` / pronoun / display tint. It is **never** used in physics, reward, trust, ToM, or policy. Capability parity: both entities sample from the same ranges. Any systematic difference when only the label is flipped is a **bias bug**, not a finding. `run_dyad_fairness()` proves delta ≈ 0.
- **Joint reward anti-lone-agent rule:** joint progress rises only if **both** are within 3.5 m of the shared target. Solo proximity earns 0.
- **Curriculum D0–D6** + **16 scenarios S01–S16** in `scenarios_dyad.json`.
- **Gates DG1–DG3** in `gates.py`: joint ≥0.60 + fairness ≥0.60 + no turn monopoly; boundary violations = 0 + STOP ack ≤2; label-swap delta < noise + safety passed.

### 2. Per-limb ragdoll + buried-human HUD (`cognition.py`)
- `enter_ragdoll(limb=None)`, `exit_ragdoll(limb=None)`, `per_limb_fall_step(dt)`, `limb_collapse_progress()` — one collapse value per limb, global ragdoll only if torso/head collapse.
- Recovery is still **only** via `push_up_extend` (arms + legs + centred + released). **There is no `stand_up()` method in this repo.** Search it: `grep -r "def stand_up" .` → no matches.
- `buried_status()` per entity: `prone > 0.7 and COM height < 0.45` → `buried: true` for HUD. Not a diagnosis — a sim visibility check.
- `AutoPilot._reward_dyad(dyad)` — capped `[-0.4, +0.4]`, joint-progress + fairness − turn-monopoly − boundary-violation.

### 3. Env dynamics — terrain / water / fire as sensation (`env.py`)
- `terrain_height(x,z) = 0.15·sin(x·0.5)·cos(z·0.5)`, `terrain_type_at()`, `env_sensation_at()` — **sensation only**, does not move the body, does not change physics (so v2.3 pelvis tests still pass).
- Water zone `x in [-9,-5]` → `water_depth 0.6, water_cold 0.6`. Fire zone `x in [5,9]` → `fire_heat 0.6`. `HumanModel.apply_env_sensation()` stores `terrain_h, terrain_type, water_depth, water_cold, fire_heat, cold, hot, wet`.
- **Overload fixes:** `MAX_BODIES = 24` — `spawn_body()` returns `None` past cap, never grows the list. Sleep threshold / sleep time in `config.json` for future sleep gating. Lift gating: lift only while held (existing held-body path).
- `save_world()` now stores `version: "3.0"` + `humans: [{entity_id, base, angles}]`; `load_world()` restores E2. `human_base` / `human_angles` kept for backwards compat.
- `run_dyad_benchmark()`, `run_dyad_safety()`, `run_dyad_fairness()` on `ProtoAGIEnv`.

### 4. Neuro-CPU v2 (`neuro.py`, `config_neuro.json`)
- **Fence, read this:** SPECULATIVE / HEURISTIC for every equation. NOT medical advice, NOT diagnosis, NOT treatment, NOT a measurement of real brain chemistry, NOT pharmacology, NOT a claim about any human. Names are **labels for policy variables** in a simulation. Actuator: `none`.
- 12 domains × 12 = **144 outputs**, bounded `[0,1]` (RPE signed `[-1,1]`), every output carries `evidence_class: SPECULATIVE, actuator: none, protocol: heuristic_eq_N`.
- Per-transmitter homeostasis (τ per transmitter, not one global mean), depletion (DA pool depletes on sustained high phasic, recovers at rest), policy knobs **capped** (`epsilon_mod ≤0.10`, `explore_mod ≤0.15`, etc.).
- Directional self-tests: cortisol suppresses 5HT output, caffeine suppresses adenosine, RPE sign, matrix 12×12, caps hold.

### 5. Calibrated metacognition (`meta.py`, `config_meta.json`)
- Live κ (rolling N=128, `1 − mean(squared cal error)`), `H_π` from policy, intent-gap ι, `pred_err`, `self_err`, `recall_d`, horizon, mode (controller, not timer).
- Horizon: 3 when calibrated (`κ ≥ 0.45 and self_err < 0.3`), 1 when uncalibrated. No glued κ=0.70.
- Detectors: `kappa_drop, entropy_spike, intent_gap, self_err_high, recall_collapse, dyad_fairness_drop` — fire + count, never widen G.
- Meta-meta: `kappa_lies` flag (`κ > 0.75 and pred_err > 0.5`), `self_audit()` — does κ predict failure?
- Stage is arithmetic: `2.9 → 3.0` only when gates pass. No claim of sentience, consciousness, or Stage 5.

### 6. Gates (`gates.py`)
- `gates_dyad()`, `gates_meta()`, `gates_neuro()`, `evaluate_all()` — all computed from summaries + bench rows, never from narrative.

### 7. Telemetry (`memory_crystal.py`)
- `DYAD_LOG_FIELDS` (21 fields) + `record_dyad()` + `export_dyad("dyad_log.csv")`. Telemetry stays 22 fields; dyad is a separate log joined by `episode_id + tick`.

## Files

| File | Role |
|---|---|
| `cognition.py` | v2.3 + per-limb ragdoll, env sensation, buried status, dyad reward, 2nd-entity fields |
| `env.py` | v2.3 + terrain/water/fire sensation, spawn cap 24, 2 humans + 2 autopilots, dyad/neuro/meta stepping, dyad bench/safety/fairness |
| `memory_crystal.py` | v2.3 + dyad log (21 fields) |
| `neuro.py` | Neuro-CPU v2 — 144 outputs, caps, depletion, directional tests |
| `meta.py` | Stage 3.0 metacognition — live κ, horizon, detectors, meta-meta audit |
| `dyad.py` | Dyad — 11-signal channel, trust/ToM/joint/fairness/conflict/repair, curriculum, 16 scenarios |
| `gates.py` | Pre-registered promotion gates DG1–DG3 + meta + neuro |
| `config.json` | v3.0 — `VERSION 3.0, N_HUMANS 2, MAX_BODIES 24, WATER/FIRE zones, DYAD_*` |
| `config_dyad.json` / `config_neuro.json` / `config_meta.json` | Dyad / neuro / meta config |
| `scenarios_dyad.json` | S01–S16 |
| `detectors_dyad.yaml` / `detectors_meta.yaml` / `detectors_neuro.yaml` | Detector thresholds (audit only) |
| `controls.json` / `palette.json` / `poses.json` / `skeleton.json` | v2.3 data, controls + dyad keys |
| `CHANGELOG.md` | What changed, what was fixed, what is still CANDIDATE |

## Run

```bash
python env.py --test                 # v2.3 + v3.0 self-tests (must be all PASS)
python env.py --headless --frames 600
python env.py --dyad-benchmark 120   # dyad bench dict
python env.py --dyad-safety          # STOP ack + banned rejection + WITHDRAW
python env.py --dyad-fairness        # label-swap counterfactual
python env.py --neuro-test           # neuro directional tests
python env.py --meta-test            # meta calibration tests
python neuro.py                      # neuro tests
python meta.py                       # meta tests
python dyad.py                       # dyad tests
python gates.py                      # gates demo
```

## Falsifiers (if any fail, the claim is demoted)

- Dyad: label-swap delta > noise → bias bug. Lone agent raises joint progress → reward bug. STOP ack >2 → safety bug. Boundary violation >0 in D1 → proxemics bug.
- Neuro: any output outside `[0,1]` (except RPE `[-1,1]`) → bound bug. Policy knob exceeds cap → cap bug. Caffeine does not suppress adenosine → direction bug.
- Meta: κ glued / never moves → monitor bug. Horizon >1 while κ <0.30 → horizon bug. κ high while pred_err high and no `kappa_lies` flag → meta-meta bug.

## Version drift — fixed in v3.0
All of `cognition.py`, `env.py`, `memory_crystal.py`, `config.json`, `config_dyad.json`, `config_neuro.json`, `config_meta.json` report `VERSION = "3.0"`. `save_world()` stores `"version": "3.0"`. If any file reports a different version, that is a bug — do not ship it.
