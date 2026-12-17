#!/usr/bin/env python3
"""manifold.py - Recovery manifold distance d_G (v4.1 S.12)

AUXILIARY ONLY. `d_G` is a weighted average of normalized feature violations
against the recovery-gate bands. It is a *shaping signal*, never an authorizer.

Invariant (Section G.3):
    d_G(x) > 0  does NOT imply recovery is permitted.
    d_G(x) = 0  does NOT imply recovery is permitted (fatigue / double_support
                can be in the distance but not in the gate).

Usage in learning (Section G.3, normative):
- Provided as an additional feature in `_key_v2` (optional, Exp F).
- As a shaping term: `R_progress += -beta * d_G` for `beta in [0, 0.1]`.
  NEGATIVE only (penalty for distance), never positive for proximity, to
  avoid rewarding loitering near the gate.
- Default `beta = 0.0` (off) until Exp F shows benefit.

This is a weighted L1 average of normalized feature violations, NOT a true
inf_{y in G} ||x - y||_W. The true infimum is expensive and not needed for
an auxiliary shaping signal. State this simplification explicitly.

Dependencies: standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

# Feature bands (Section G.2). Each entry: (getter, inside_band_fn, normalizer, weight)
# inside_band_fn(value) -> True if value is inside the band (delta = 0)
# normalizer is the band width used to scale the violation to [0, 1]

def _band_violation(value: float, lo: float, hi: float, normalizer: float) -> float:
    """Distance from [lo, hi] band, normalized to [0, 1]."""
    if lo <= value <= hi:
        return 0.0
    if value < lo:
        delta = lo - value
    else:
        delta = value - hi
    n = abs(normalizer)
    if n < 1e-12:
        return 1.0 if delta > 0 else 0.0
    return min(1.0, delta / n)

def _disj_violation(value: float, target: float, half_width: float, normalizer: float) -> float:
    """For disjunctive arm conditions: delta=0 iff |value - target| > half_width."""
    diff = abs(value - target)
    if diff >= half_width:
        return 0.0
    n = abs(normalizer)
    if n < 1e-12:
        return 1.0
    return min(1.0, (half_width - diff) / n)


def compute_dG(h: Any) -> Tuple[float, Dict[str, float]]:
    """Compute the manifold distance d_G(x) for a HumanModel `h`.

    Returns (dG, per_feature_deltas). Each delta is in [0, 1]. dG is the
    weighted average of deltas over all features.
    """
    try:
        sh_l = float(h.joints["shoulder_l"].desired_angle)
        sh_r = float(h.joints["shoulder_r"].desired_angle)
        el_l = float(h.joints["elbow_l"].desired_angle)
        el_r = float(h.joints["elbow_r"].desired_angle)
        knee_l = float(h.joints["knee_l"].desired_angle)
        knee_r = float(h.joints["knee_r"].desired_angle)
    except Exception:
        return 0.0, {}

    bal = float(getattr(h, "balance_offset", 0.0))
    bvel = float(getattr(h, "balance_vel", 0.0))
    crouch = float(getattr(h, "crouch", 0.0))
    crouch_bump = float(getattr(h, "crouch_bump", 0.0))
    grounded = bool(getattr(h, "grounded", True))
    try:
        fsl = float(h.joints["shoulder_l"].fatigue)
        fsr = float(h.joints["shoulder_r"].fatigue)
        fel = float(h.joints["elbow_l"].fatigue)
        fer = float(h.joints["elbow_r"].fatigue)
    except Exception:
        fsl = fsr = fel = fer = 0.0
    try:
        double_support = bool(h.double_support)
    except Exception:
        double_support = True

    deltas: Dict[str, float] = {}
    deltas["balance_offset"] = _band_violation(bal, -0.12, 0.12, 0.12)
    deltas["balance_vel"] = _band_violation(bvel, -0.8, 0.8, 0.8)
    # Disjunctive arm: shoulder_l vs 1.4 (|·|>0.7), elbow_l vs -0.3 (|·|>0.6) - soft AND
    arm_l = 0.5 * (_disj_violation(sh_l, 1.4, 0.7, 0.7) + _disj_violation(el_l, -0.3, 0.6, 0.6))
    arm_r = 0.5 * (_disj_violation(sh_r, -1.4, 0.7, 0.7) + _disj_violation(el_r, 0.3, 0.6, 0.6))
    deltas["arm_l"] = arm_l
    deltas["arm_r"] = arm_r
    deltas["knee_l"] = _band_violation(knee_l, 0.35, 1.5, 1.0)
    deltas["knee_r"] = _band_violation(knee_r, 0.35, 1.5, 1.0)
    deltas["crouch"] = _band_violation(crouch, -0.01, 0.49, 0.5)
    deltas["crouch_bump"] = _band_violation(crouch_bump, -0.01, 0.24, 0.25)
    deltas["grounded"] = 0.0 if grounded else 1.0
    deltas["fatigue_shoulder_l"] = _band_violation(fsl, 0.0, 0.5, 0.5)
    deltas["fatigue_shoulder_r"] = _band_violation(fsr, 0.0, 0.5, 0.5)
    deltas["fatigue_elbow_l"] = _band_violation(fel, 0.0, 0.5, 0.5)
    deltas["fatigue_elbow_r"] = _band_violation(fer, 0.0, 0.5, 0.5)
    deltas["double_support"] = 0.0 if double_support else 1.0

    weights: Dict[str, float] = {
        "balance_offset": 1.0, "balance_vel": 1.0,
        "arm_l": 1.0, "arm_r": 1.0,
        "knee_l": 1.0, "knee_r": 1.0,
        "crouch": 1.0, "crouch_bump": 1.0,
        "grounded": 1.0,
        "fatigue_shoulder_l": 0.5, "fatigue_shoulder_r": 0.5,
        "fatigue_elbow_l": 0.5, "fatigue_elbow_r": 0.5,
        "double_support": 0.5,
    }
    num = 0.0
    den = 0.0
    for k, w in weights.items():
        d = deltas.get(k, 0.0)
        num += w * d
        den += w
    dG = num / den if den > 1e-12 else 0.0
    # Clamp to [0, 1]
    dG = max(0.0, min(1.0, dG))
    return dG, deltas


def self_test() -> int:
    class _J:
        def __init__(self, d, f=0.0):
            self.desired_angle = d
            self.fatigue = f
    class _H:
        def __init__(self):
            # Arms in the gate-push configuration (not rest): shoulder far
            # from 1.4 / -1.4, elbow far from -0.3 / 0.3. Knees bent > 0.35.
            self.joints = {
                "shoulder_l": _J(0.5), "shoulder_r": _J(-0.5),
                "elbow_l": _J(-1.0), "elbow_r": _J(1.0),
                "knee_l": _J(0.5), "knee_r": _J(0.5),
            }
            self.balance_offset = 0.0
            self.balance_vel = 0.0
            self.crouch = 0.0
            self.crouch_bump = 0.0
            self.grounded = True
            self.double_support = True
    h = _H()
    dG, deltas = compute_dG(h)
    assert dG == 0.0, (dG, deltas)  # all features in band
    # TEST-MAN-01: d_G > 0 does not authorize recovery (verified by caller,
    # but here we confirm d_G > 0 when balance_offset out of band)
    h.balance_offset = 0.3
    dG, _ = compute_dG(h)
    assert dG > 0.0, dG
    print("manifold.self_test: PASS")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
