#!/usr/bin/env python3
"""reward.py - Reward decomposition helpers (v4.1 S.2)

Standalone helpers used by `AutoPilot._reward_decomposed`:
- `physical_recovery_valid(prev, cur)` -> (valid, reasons)
- `detect_oscillation(prone_hist)` -> (bool, flips)
- `gate_predicates(snapshot)` -> {C, A, L, R, granted}
- `snapshot_from_human(h)` -> dict (the canonical snapshot schema)
- `compute_reward_parts(prev, cur, prone_hist, sm_verified, ablate, cfg)` -> (r, parts, justification)

The reward decomposition is (Section I.1):
    R = R_recovery + R_balance + R_effort + R_stability + R_invalid
        + R_progress + R_terminal

Authority (Section E.2): reward is computed ONLY here, reading prev/cur
snapshots (fresh copies of physical fields) and the auditor/SM verdicts.
The policy cannot inject reward parts.

`ablate_push_reward=True` zeroes R_recovery, R_progress, and R_terminal
(the recovery-specific contributions). It does NOT zero R_balance, R_effort,
R_stability, or R_invalid. This corrects v4.0's D11 (confounded ablation).

Dependencies: standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# Reward weights (Section I.1 / R.4). Heuristic - not validated.
DEFAULT_CFG = {
    "R_recovery": 1.2,
    "R_balance": 0.3,
    "R_effort": 0.08,
    "R_stability": 0.55,
    "R_invalid": -0.5,
    "R_progress": 0.6,
    "R_terminal": 2.0,
    "oscillation_window": 10,
    "oscillation_flips": 3,
    "prone_drop_threshold": 1e-4,
    "displacement_threshold": 1e-4,
    "joint_delta_threshold": 1e-3,
}

# Recovery-critical joints for displacement check
RECOVERY_JOINTS = ("knee_l", "knee_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r")


def snapshot_from_human(h: Any) -> Dict[str, Any]:
    """Build a canonical physical-state snapshot. Pure read, no side effects."""
    try:
        com = h.com()
        com_h = float(com[1]) if com else 0.0
    except Exception:
        com_h = 0.0
    joints = {}
    try:
        for name in ("knee_l", "knee_r", "shoulder_l", "shoulder_r",
                     "elbow_l", "elbow_r", "hip_l", "hip_r", "ankle_l", "ankle_r",
                     "spine", "chest", "neck", "pelvis", "wrist_l", "wrist_r", "head"):
            if name in h.joints:
                j = h.joints[name]
                joints[name] = float(j.desired_angle)
    except Exception:
        pass
    try:
        omega_sum = sum(abs(float(j.angular_velocity)) for j in h.joints.values())
    except Exception:
        omega_sum = 0.0
    return {
        "prone": float(getattr(h, "prone", 0.0)),
        "recovery_progress": float(getattr(h, "recovery_progress", 0.0)),
        "com_h": com_h,
        "balance_offset": float(getattr(h, "balance_offset", 0.0)),
        "balance_vel": float(getattr(h, "balance_vel", 0.0)),
        "foot_l": bool(getattr(h, "foot_l_contact", True)),
        "foot_r": bool(getattr(h, "foot_r_contact", True)),
        "double_support": bool(getattr(h, "double_support", True)),
        "grounded": bool(getattr(h, "grounded", True)),
        "base": list(getattr(h, "base", [0.0, 0.0, 0.0])),
        "crouch": float(getattr(h, "crouch", 0.0)),
        "crouch_bump": float(getattr(h, "crouch_bump", 0.0)),
        "joints": joints,
        "omega_sum": omega_sum,
    }


def gate_predicates(snap: Dict[str, Any]) -> Dict[str, bool]:
    """Compute the v4.0 gate predicates C/A/L/R from a snapshot.

    These read DESIRED joint angles (matching v4.0's step_physics), so the
    validity check uses the SAME source of truth as the permission gate
    (Section I.2, condition 4).
    """
    j = snap.get("joints", {})
    bal = float(snap.get("balance_offset", 0.0))
    bvel = float(snap.get("balance_vel", 0.0))
    crouch = float(snap.get("crouch", 0.0))
    crouch_bump = float(snap.get("crouch_bump", 0.0))
    try:
        sh_l = float(j.get("shoulder_l", 0.0))
        sh_r = float(j.get("shoulder_r", 0.0))
        el_l = float(j.get("elbow_l", 0.0))
        el_r = float(j.get("elbow_r", 0.0))
        kn_l = float(j.get("knee_l", 0.0))
        kn_r = float(j.get("knee_r", 0.0))
    except Exception:
        return {"C": False, "A": False, "L": False, "R": False, "granted": False}
    C = abs(bal) < 0.12 and abs(bvel) < 0.8
    lp = abs(sh_l - 1.4) > 0.7 and abs(el_l + 0.3) > 0.6
    rp = abs(sh_r + 1.4) > 0.7 and abs(el_r - 0.3) > 0.6
    A = lp and rp
    L = kn_l > 0.35 and kn_r > 0.35
    R = crouch_bump < 0.25 and crouch < 0.5
    return {"C": C, "A": A, "L": L, "R": R, "granted": bool(C and A and L and R)}


def detect_oscillation(prone_hist: List[float], window: int = 10,
                       min_flips: int = 3) -> Tuple[bool, int]:
    """Return (oscillating, sign_flip_count). A flip is a reversal in the
    sign of consecutive deltas, both deltas exceeding 1e-4 in magnitude."""
    if len(prone_hist) < 3:
        return False, 0
    recent = prone_hist[-window:]
    diffs = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
    flips = 0
    for i in range(len(diffs) - 1):
        a, b = diffs[i], diffs[i + 1]
        if abs(a) > 1e-4 and abs(b) > 1e-4:
            if (a > 0) != (b > 0):
                flips += 1
    return flips >= min_flips, flips


def physical_recovery_valid(prev: Optional[Dict[str, Any]],
                            cur: Dict[str, Any],
                            prone_hist: Optional[List[float]] = None,
                            cfg: Optional[Dict[str, Any]] = None) -> Tuple[bool, List[str]]:
    """v4.1 reward-validity check (Section I.2).

    Conditions:
    1. prev must exist (no prev -> no recovery reward).
    2. prone must DECREASE by > prone_drop_threshold.
    3. There must be observable physical displacement (base OR joint delta).
    4. Must be grounded (not airborne).
    5. Gate must have been met at prev OR cur (C/A/L/R any satisfied at either).
    6. Anti-oscillation: if prone has flipped >=3 times in last 10 samples, invalid.

    d_base alone is NOT sufficient (directive section 7: "Do not assume
    displacement alone proves legitimate recovery").
    """
    cfg = cfg or DEFAULT_CFG
    if prev is None:
        return False, ["no_prev_snapshot"]
    reasons: List[str] = []
    d_prone = float(prev.get("prone", 0.0)) - float(cur.get("prone", 0.0))
    if d_prone <= float(cfg.get("prone_drop_threshold", 1e-4)):
        reasons.append("no_prone_decrease")
    d_base = _norm3(_sub3(cur.get("base", [0, 0, 0]), prev.get("base", [0, 0, 0])))
    joint_delta = _joint_delta(prev.get("joints", {}), cur.get("joints", {}))
    if d_base < float(cfg.get("displacement_threshold", 1e-4)) and \
            joint_delta < float(cfg.get("joint_delta_threshold", 1e-3)):
        reasons.append("no_physical_displacement")
    if not bool(cur.get("grounded", True)):
        reasons.append("airborne")
    gp_prev = gate_predicates(prev)
    gp_cur = gate_predicates(cur)
    # Section I.2 condition 4: gate met at prev OR cur
    gate_met = (
        (gp_prev["C"] or gp_cur["C"])
        and (gp_prev["A"] or gp_cur["A"])
        and (gp_prev["L"] or gp_cur["L"])
        and (gp_prev["R"] or gp_cur["R"])
    )
    if not gate_met:
        reasons.append("gate_not_met")
    if prone_hist is not None:
        osc, _ = detect_oscillation(prone_hist,
                                    window=int(cfg.get("oscillation_window", 10)),
                                    min_flips=int(cfg.get("oscillation_flips", 3)))
        if osc:
            reasons.append("oscillation")
    return (len(reasons) == 0), reasons


def compute_reward_parts(
    prev: Optional[Dict[str, Any]],
    cur: Dict[str, Any],
    prone_hist: Optional[List[float]],
    sm_verified: str,
    ablate_push_reward: bool,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[str, float], Dict[str, Any]]:
    """Compute decomposed reward. Returns (total, parts, justification).

    parts keys: recovery, balance, effort, stability, invalid, progress, terminal.
    justification: {valid_recovery: bool, reasons: list[str], oscillating: bool}.
    """
    cfg = cfg or DEFAULT_CFG
    parts = {k: 0.0 for k in ("recovery", "balance", "effort", "stability",
                              "invalid", "progress", "terminal")}

    valid, reasons = physical_recovery_valid(prev, cur, prone_hist, cfg)
    osc, _ = detect_oscillation(prone_hist or [],
                                window=int(cfg.get("oscillation_window", 10)),
                                min_flips=int(cfg.get("oscillation_flips", 3)))

    # R_balance: +0.3 * max(0, |prev_bal| - |cur_bal|)
    if prev is not None:
        parts["balance"] = float(cfg["R_balance"]) * max(
            0.0, abs(float(prev.get("balance_offset", 0.0))) - abs(float(cur.get("balance_offset", 0.0)))
        )
    # R_effort: -0.08 * sum|omega|
    parts["effort"] = -float(cfg["R_effort"]) * float(cur.get("omega_sum", 0.0))
    # R_stability: +0.55 * (1 - prone) * (1 - |bal|/0.4)
    prone = float(cur.get("prone", 0.0))
    bal_abs = abs(float(cur.get("balance_offset", 0.0)))
    parts["stability"] = float(cfg["R_stability"]) * (1.0 - prone) * (1.0 - min(1.0, bal_abs / 0.4))

    # R_invalid: -0.5 if oscillating
    if osc:
        parts["invalid"] = float(cfg["R_invalid"])

    # Recovery-specific terms (zeroed entirely if ablate_push_reward)
    if not ablate_push_reward:
        if valid and not osc:
            parts["recovery"] = float(cfg["R_recovery"])
            parts["progress"] = float(cfg["R_progress"]) * float(cur.get("recovery_progress", 0.0))
        # else: recovery and progress stay 0
        # R_terminal: +2.0 if SM verified UPRIGHT_VERIFIED
        if sm_verified == "UPRIGHT_VERIFIED":
            parts["terminal"] = float(cfg["R_terminal"])
    # If ablate_push_reward: all three recovery-specific terms stay 0.

    total = sum(parts.values())
    justification = {
        "valid_recovery": valid,
        "reasons": reasons,
        "oscillating": osc,
        "ablate_push_reward": bool(ablate_push_reward),
    }
    return total, parts, justification


# ---------- helpers ----------
def _norm3(v: List[float]) -> float:
    return float(math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))

def _sub3(a: List[float], b: List[float]) -> List[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]

def _joint_delta(prev_j: Dict[str, Any], cur_j: Dict[str, Any]) -> float:
    s = 0.0
    for k in RECOVERY_JOINTS:
        try:
            s += abs(float(cur_j.get(k, 0.0)) - float(prev_j.get(k, 0.0)))
        except (TypeError, ValueError):
            continue
    return s


def self_test() -> int:
    # T04 / adversarial case 1: prone=0.9 directly with no displacement -> invalid
    prev = snapshot_dict_placeholder(prone=1.0, base=[0, 0.15, 0], grounded=True,
                                     joints={"knee_l": 0.1, "knee_r": 0.1,
                                             "shoulder_l": 1.4, "shoulder_r": -1.4,
                                             "elbow_l": -0.3, "elbow_r": 0.3})
    cur = snapshot_dict_placeholder(prone=0.9, base=[0, 0.15, 0], grounded=True,
                                    joints={"knee_l": 0.1, "knee_r": 0.1,
                                            "shoulder_l": 1.4, "shoulder_r": -1.4,
                                            "elbow_l": -0.3, "elbow_r": 0.3})
    valid, reasons = physical_recovery_valid(prev, cur)
    assert not valid, reasons
    assert "no_physical_displacement" in reasons, reasons
    # T12: ablate zeroes recovery, progress, terminal
    _, parts, _ = compute_reward_parts(prev, cur, [], "UPRIGHT_VERIFIED", True)
    assert parts["recovery"] == 0.0, parts
    assert parts["progress"] == 0.0, parts
    assert parts["terminal"] == 0.0, parts
    # Anti-oscillation
    hist = [0.5, 0.4, 0.5, 0.4, 0.5, 0.4, 0.5, 0.4, 0.5, 0.4]
    osc, flips = detect_oscillation(hist)
    assert osc and flips >= 3, (osc, flips)
    print("reward.self_test: PASS")
    return 0


def snapshot_dict_placeholder(prone=0.0, recovery_progress=0.0, com_h=0.4,
                              balance_offset=0.0, balance_vel=0.0,
                              foot_l=True, foot_r=True, double_support=True,
                              grounded=True, base=None, crouch=0.0,
                              crouch_bump=0.0, joints=None, omega_sum=0.0):
    """Helper to build a snapshot dict directly (for tests)."""
    return {
        "prone": prone, "recovery_progress": recovery_progress, "com_h": com_h,
        "balance_offset": balance_offset, "balance_vel": balance_vel,
        "foot_l": foot_l, "foot_r": foot_r, "double_support": double_support,
        "grounded": grounded, "base": base or [0.0, 0.0, 0.0],
        "crouch": crouch, "crouch_bump": crouch_bump,
        "joints": joints or {}, "omega_sum": omega_sum,
    }


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
