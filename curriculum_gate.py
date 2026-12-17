#!/usr/bin/env python3
"""curriculum_gate.py - Multi-condition, reversible curriculum gate (v4.1 S.6)

The v4.0 `_check_curriculum_advance` advanced on a single optimistic Q-value
(`max_k Q[k][push_up_extend] >= 8.0`) and was irreversible. v4.1 replaces it
with a multi-condition gate that takes an `eval_result` produced by a
benchmark runner, not by the policy. Stages are reversible: if a later
evaluation fails to re-validate the current stage, the gate rolls back.

Authority (v4.1 Section E.2):
- `curriculum_gate.can_advance(stage, eval_result)` is PURE.
- `maybe_advance(ap, eval_result)` mutates `ap.curriculum_stage` (upward).
- `maybe_rollback(ap, eval_result)` mutates `ap.curriculum_stage` (downward).
- The policy NEVER writes `curriculum_stage` directly.

`VERSION` (software) and `DEMONSTRATED_STAGE` (gates.py) are SEPARATE from
`curriculum_stage` and are not touched by this module.

Dependencies: standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

# Default thresholds (Section N.1). Override via `can_advance(..., **opts)`.
DEFAULTS = {
    "min_episodes": 50,
    "min_success": 0.6,
    "max_balance_violations_rate": 0.02,
    "max_failed_push_rate": 0.5,
    "ci_lower_bound": 0.6,           # Wilson CI95 lower bound must clear this
    "require_unseen": True,
    "min_unseen_success": 0.6,
}


def wilson_ci95(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation for small n (it is bounded in
    [0, 1] and behaves well near 0 and 1). Returns (low, high).
    """
    if n <= 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return lo, hi


def can_advance(stage: int, eval_result: Dict[str, Any], **opts: Any) -> Tuple[bool, str]:
    """Multi-condition gate. Returns (ok, reason).

    `eval_result` must contain:
        episodes (int), success_rate (float), success_rate_ci95 ([lo, hi]),
        unseen_success_rate (float, on held-out initial conditions),
        balance_violations_rate (float, per tick),
        failed_push_rate (float, per episode),
        ablation_success_rate (float, under ablate_push_reward=True),
        seeds (list of ints).

    All "rate" fields default to 0.0 if missing; `episodes` defaults to 0.
    """
    cfg = dict(DEFAULTS)
    cfg.update(opts)
    episodes = int(eval_result.get("episodes", 0))
    if episodes < cfg["min_episodes"]:
        return False, "insufficient_episodes"
    sr = float(eval_result.get("success_rate", 0.0))
    if sr < cfg["min_success"]:
        return False, "success_rate_below_threshold"
    bv = float(eval_result.get("balance_violations_rate", 0.0))
    if bv > cfg["max_balance_violations_rate"]:
        return False, "balance_violations_too_high"
    fp = float(eval_result.get("failed_push_rate", 0.0))
    if fp > cfg["max_failed_push_rate"]:
        return False, "failed_push_rate_too_high"
    if cfg["require_unseen"]:
        usr = float(eval_result.get("unseen_success_rate", 0.0))
        if usr < cfg["min_unseen_success"]:
            return False, "unseen_init_conditions_below_threshold"
    ci = eval_result.get("success_rate_ci95")
    if ci is None:
        # Compute Wilson CI from raw successes if provided.
        succ = int(eval_result.get("successes", 0))
        ci = wilson_ci95(succ, episodes)
    try:
        lo = float(ci[0])
    except (TypeError, ValueError, IndexError):
        lo = 0.0
    if lo < cfg["ci_lower_bound"]:
        return False, "ci_below_threshold"
    # Sanity: ablation must still be > 0 (policy is not purely reward-farming)
    # but lower than baseline (reward is doing work). The expected direction
    # is `ablation_success_rate < success_rate`. If ablation >= baseline, the
    # reward is doing no work - flag as a confound.
    abl = float(eval_result.get("ablation_success_rate", 0.0))
    if abl <= 0.0 and sr > 0.0:
        return False, "ablation_zero_suggests_reward_farming"
    if abl >= sr and sr > 0.0:
        return False, "ablation_not_lower_than_baseline"
    return True, "ok"


def validate_stage(stage: int, eval_result: Dict[str, Any], **opts: Any) -> Tuple[bool, str]:
    """Re-validate the CURRENT stage (used by `maybe_rollback`).

    Confirms that the stage below the current one still meets its threshold.
    """
    ok, why = can_advance(stage - 1, eval_result, **opts)
    if not ok:
        return False, why
    return True, "ok"


def maybe_advance(ap: Any, eval_result: Dict[str, Any], **opts: Any) -> Tuple[bool, str]:
    """Advance `ap.curriculum_stage` by 1 if `can_advance` passes."""
    ok, why = can_advance(ap.curriculum_stage, eval_result, **opts)
    if ok:
        ap.curriculum_stage = int(ap.curriculum_stage) + 1
        return True, why
    return False, why


def maybe_rollback(ap: Any, eval_result: Dict[str, Any], **opts: Any) -> Tuple[bool, str]:
    """Roll `ap.curriculum_stage` back by 1 if the current stage no longer
    re-validates. Stage 0 is the floor (cannot roll below)."""
    if ap.curriculum_stage <= 0:
        return False, "at_floor"
    ok, why = validate_stage(ap.curriculum_stage, eval_result, **opts)
    if not ok:
        ap.curriculum_stage = int(ap.curriculum_stage) - 1
        return True, why
    return False, "still_valid"


# Stage names: recovery-relevant, not v4.0's misleading perturbation names.
# (v4.0 used ["centred","offbalance","crouched","moving"] which describe
# perturbation conditions, not recovery competence.)
STAGE_NAMES = [
    "no_recovery_demonstrated",
    "recovery_under_centred",
    "recovery_under_offbalance",
    "recovery_under_moving",
]


def stage_name(stage: int) -> str:
    if 0 <= stage < len(STAGE_NAMES):
        return STAGE_NAMES[stage]
    return "unknown"


def self_test() -> int:
    # T11: insufficient episodes -> cannot advance
    ok, why = can_advance(0, {"episodes": 1, "success_rate": 1.0, "success_rate_ci95": [0.9, 1.0],
                              "unseen_success_rate": 1.0, "balance_violations_rate": 0.0,
                              "failed_push_rate": 0.0, "ablation_success_rate": 0.5})
    assert not ok and why == "insufficient_episodes", (ok, why)
    # T15: unseen below threshold
    ok, why = can_advance(0, {"episodes": 100, "success_rate": 0.9, "success_rate_ci95": [0.8, 0.95],
                              "unseen_success_rate": 0.3, "balance_violations_rate": 0.0,
                              "failed_push_rate": 0.0, "ablation_success_rate": 0.5})
    assert not ok and why == "unseen_init_conditions_below_threshold", (ok, why)
    # Happy path
    ok, why = can_advance(0, {"episodes": 100, "success_rate": 0.9, "success_rate_ci95": [0.8, 0.95],
                              "unseen_success_rate": 0.85, "balance_violations_rate": 0.0,
                              "failed_push_rate": 0.1, "ablation_success_rate": 0.5})
    assert ok and why == "ok", (ok, why)
    # Reversibility
    class _AP:
        curriculum_stage = 2
    ap = _AP()
    ok, why = maybe_rollback(ap, {"episodes": 10, "success_rate": 0.1, "success_rate_ci95": [0.0, 0.3],
                                  "unseen_success_rate": 0.1, "balance_violations_rate": 0.5,
                                  "failed_push_rate": 0.9, "ablation_success_rate": 0.0})
    assert ok and ap.curriculum_stage == 1, (ok, why, ap.curriculum_stage)
    # Wilson CI sanity
    lo, hi = wilson_ci95(45, 50)
    assert 0.75 < lo < 0.85 and 0.93 < hi < 0.99, (lo, hi)
    print("curriculum_gate.self_test: PASS")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
