#!/usr/bin/env python3
"""recovery_sm.py - Recovery state machine (v4.1 S.9)

A verification layer on top of the v4.0 hard permission gate. The gate in
`HumanModel.step_physics` (C/A/L/R predicates) remains the SOLE authorizer of
`recovery_progress`. The state machine reads OBSERVED physical state and
classifies the recovery into one of eight named states, with `UPRIGHT_VERIFIED`
requiring a sustained 30-tick window of stability.

Proposed / observed / verified split (Section J.3):
- `proposed`   - advisory intent from policy (sm.propose). NEVER grants state.
- `observed`   - per-tick physical classification (sm.observe).
- `verified`   - only `UPRIGHT_VERIFIED`, set ONLY by observe() after the
                 sustained window. Policy cannot set it.

Reversibility (Section J.2): `UPRIGHT_VERIFIED` is reversible. If the body
loses balance, it returns to `UPRIGHT_CANDIDATE` and may re-verify. No single
lucky window is a permanent claim.

The state-machine predicates read ACTUAL state (joint angles, com height),
not desired angles - this is the key fix vs the v4.0 gate which reads desired.
The state machine is a VERIFICATION layer; the permission gate remains
authoritative for `recovery_progress`.

Dependencies: standard library only. Reads `HumanModel` via duck typing:
`h.prone`, `h.recovery_progress`, `h.grounded`, `h.com()`, `h.balance_offset`,
`h.balance_vel`, `h.joints['knee_l'].angle`, etc.
"""
from __future__ import annotations

from typing import Any, Optional

# State labels (Section J.1)
SUPINE = "SUPINE"
CONTACT_CONFIRMED = "CONTACT_CONFIRMED"
STABILIZATION = "STABILIZATION"
PUSH_INITIATED = "PUSH_INITIATED"
PARTIAL_ELEVATION = "PARTIAL_ELEVATION"
KNEELING_OR_SUPPORTED = "KNEELING_OR_SUPPORTED"
UPRIGHT_CANDIDATE = "UPRIGHT_CANDIDATE"
UPRIGHT_VERIFIED = "UPRIGHT_VERIFIED"

ALL_STATES = (
    SUPINE, CONTACT_CONFIRMED, STABILIZATION, PUSH_INITIATED,
    PARTIAL_ELEVATION, KNEELING_OR_SUPPORTED, UPRIGHT_CANDIDATE, UPRIGHT_VERIFIED,
)

# Tunables (Section J.4). Heuristic - not biomechanically validated.
UPRIGHT_WINDOW_TICKS = 30
UPRIGHT_COM_MIN = 1.2
UPRIGHT_BAL_BAND = 0.12
UPRIGHT_BALVEL_BAND = 0.8
UPRIGHT_PRONE_MAX = 0.05

# Per-state timeouts (ticks; Section J.2). 0 = no timeout.
TIMEOUTS = {
    SUPINE: 0,
    CONTACT_CONFIRMED: 300,
    STABILIZATION: 600,
    PUSH_INITIATED: 600,
    PARTIAL_ELEVATION: 600,
    KNEELING_OR_SUPPORTED: 600,
    UPRIGHT_CANDIDATE: 60,
    UPRIGHT_VERIFIED: 0,
}
# On timeout, fall back to:
TIMEOUT_FALLBACK = {
    CONTACT_CONFIRMED: SUPINE,
    STABILIZATION: CONTACT_CONFIRMED,
    PUSH_INITIATED: STABILIZATION,
    PARTIAL_ELEVATION: PUSH_INITIATED,
    KNEELING_OR_SUPPORTED: PARTIAL_ELEVATION,
    UPRIGHT_CANDIDATE: KNEELING_OR_SUPPORTED,
}


class RecoverySM:
    """Recovery state machine: proposed / observed / verified.

    The SM is constructed per-entity and persists across ticks. Call
    `observe(h)` once per tick after `step_physics` to update `observed`
    and (if applicable) `verified`. `propose()` is advisory only.
    """

    def __init__(self, window_ticks: int = UPRIGHT_WINDOW_TICKS,
                 com_min: float = UPRIGHT_COM_MIN):
        self.observed: str = SUPINE
        self.verified: str = SUPINE
        self.proposed: str = SUPINE
        self._upright_streak: int = 0
        self._ticks_in_state: int = 0
        self.window_ticks = int(window_ticks)
        self.com_min = float(com_min)
        # Snapshot of last classification inputs, for HUD/audit
        self.last_inputs: dict = {}

    # ---------- public API ----------
    def propose(self, state: str) -> None:
        """Advisory only. NEVER affects `observed` or `verified`."""
        if state in ALL_STATES:
            self.proposed = state

    def observe(self, h: Any) -> str:
        """Classify the current physical state of `h`. Updates `observed` and
        (only for UPRIGHT_VERIFIED) `verified`. Returns `verified`."""
        inputs = self._read(h)
        self.last_inputs = inputs
        target = self._classify(inputs)
        window_ok = self._upright_window_satisfied(inputs)

        # Track state duration for timeout fallback
        if target == self.observed:
            self._ticks_in_state += 1
        else:
            self.observed = target
            self._ticks_in_state = 1

        # Upright streak: increments only while the window is satisfied.
        if window_ok:
            self._upright_streak += 1
        else:
            self._upright_streak = 0

        # Promote CANDIDATE -> VERIFIED after sustained window
        if target == UPRIGHT_CANDIDATE and self._upright_streak >= self.window_ticks:
            self.verified = UPRIGHT_VERIFIED
            self.observed = UPRIGHT_VERIFIED
        # Revert VERIFIED -> CANDIDATE if the window fails (reversibility)
        elif self.verified == UPRIGHT_VERIFIED and not window_ok:
            self.verified = UPRIGHT_CANDIDATE
            self.observed = UPRIGHT_CANDIDATE
            self._upright_streak = 0
        # While verified and window holds, keep observed at VERIFIED
        elif self.verified == UPRIGHT_VERIFIED and window_ok:
            self.observed = UPRIGHT_VERIFIED
        # Otherwise, verified tracks observed (when not VERIFIED)
        elif self.verified != UPRIGHT_VERIFIED:
            self.verified = self.observed

        # Timeout fallback (reversibility for intermediate states)
        tmo = TIMEOUTS.get(self.observed, 0)
        if tmo > 0 and self._ticks_in_state >= tmo:
            fallback = TIMEOUT_FALLBACK.get(self.observed, SUPINE)
            if fallback != self.observed:
                self.observed = fallback
                self._ticks_in_state = 1
                if self.verified != UPRIGHT_VERIFIED:
                    self.verified = fallback

        return self.verified

    def reset(self) -> None:
        """Reset to SUPINE. Used by spawn_supine."""
        self.observed = SUPINE
        self.verified = SUPINE
        self.proposed = SUPINE
        self._upright_streak = 0
        self._ticks_in_state = 0

    def state_dict(self) -> dict:
        return {
            "proposed": self.proposed,
            "observed": self.observed,
            "verified": self.verified,
            "upright_streak": self._upright_streak,
            "ticks_in_state": self._ticks_in_state,
        }

    # ---------- internals ----------
    @staticmethod
    def _read(h: Any) -> dict:
        com = h.com() if hasattr(h, "com") else [0.0, 0.0, 0.0]
        try:
            knee_l = float(h.joints["knee_l"].angle)
        except Exception:
            knee_l = 0.0
        try:
            knee_r = float(h.joints["knee_r"].angle)
        except Exception:
            knee_r = 0.0
        try:
            foot_l = bool(getattr(h, "foot_l_contact", True))
            foot_r = bool(getattr(h, "foot_r_contact", True))
        except Exception:
            foot_l = foot_r = True
        return {
            "prone": float(getattr(h, "prone", 0.0)),
            "recovery_progress": float(getattr(h, "recovery_progress", 0.0)),
            "grounded": bool(getattr(h, "grounded", True)),
            "com_h": float(com[1]) if com else 0.0,
            "balance_offset": float(getattr(h, "balance_offset", 0.0)),
            "balance_vel": float(getattr(h, "balance_vel", 0.0)),
            "knee_l_actual": knee_l,
            "knee_r_actual": knee_r,
            "foot_l": foot_l,
            "foot_r": foot_r,
            "double_support": foot_l and foot_r,
        }

    def _classify(self, x: dict) -> str:
        prone = x["prone"]
        rec = x["recovery_progress"]
        grounded = x["grounded"]
        com_h = x["com_h"]
        bal = abs(x["balance_offset"])
        bvel = abs(x["balance_vel"])
        knee = max(x["knee_l_actual"], x["knee_r_actual"])
        foot_any = x["foot_l"] or x["foot_r"]

        # UPRIGHT_CANDIDATE / UPRIGHT_VERIFIED are physical (com_h, prone, bal)
        if com_h > self.com_min and prone < UPRIGHT_PRONE_MAX and grounded \
                and bal < UPRIGHT_BAL_BAND and bvel < UPRIGHT_BALVEL_BAND:
            return UPRIGHT_CANDIDATE
        # KNEELING_OR_SUPPORTED: com high enough to be kneeling, prone low
        if rec > 0.7 and prone < 0.05 and com_h > 0.9 and grounded:
            return KNEELING_OR_SUPPORTED
        # PARTIAL_ELEVATION: meaningfully off the ground but still prone
        if rec > 0.5 and prone < 0.15 and com_h > 0.6 and grounded:
            return PARTIAL_ELEVATION
        # PUSH_INITIATED: knees bent, beginning to push
        if rec > 0.3 and prone < 0.3 and grounded and knee > 0.2:
            return PUSH_INITIATED
        # STABILIZATION: grounded, double-support or partial elevation
        if rec > 0.1 and prone < 0.5 and grounded and (x["double_support"] or com_h > 0.45):
            return STABILIZATION
        # CONTACT_CONFIRMED: any foot on ground, some progress
        if prone > 0.7 and rec > 0.05 and grounded and foot_any:
            return CONTACT_CONFIRMED
        # Default: SUPINE
        return SUPINE

    def _upright_window_satisfied(self, x: dict) -> bool:
        return (
            x["prone"] < UPRIGHT_PRONE_MAX
            and x["grounded"]
            and abs(x["balance_offset"]) < UPRIGHT_BAL_BAND
            and abs(x["balance_vel"]) < UPRIGHT_BALVEL_BAND
            and x["com_h"] > self.com_min
        )


def self_test() -> int:
    class _FakeJoint:
        def __init__(self, angle): self.angle = angle
    class _FakeHuman:
        def __init__(self, **kw):
            for k, v in kw.items(): setattr(self, k, v)
            self.joints = {"knee_l": _FakeJoint(kw.get("knee_l", 0.0)),
                           "knee_r": _FakeJoint(kw.get("knee_r", 0.0))}
        def com(self): return [0.0, getattr(self, "_com_h", 0.4), 0.0]

    sm = RecoverySM()
    # T16: policy proposes UPRIGHT_VERIFIED while prone=0.5 -> verified stays SUPINE
    h = _FakeHuman(prone=0.5, recovery_progress=0.0, grounded=True,
                   balance_offset=0.0, balance_vel=0.0, _com_h=0.4,
                   foot_l_contact=True, foot_r_contact=True)
    sm.propose(UPRIGHT_VERIFIED)
    sm.observe(h)
    assert sm.verified != UPRIGHT_VERIFIED, sm.state_dict()
    # T24: SM reversibility - verified then loses balance
    h2 = _FakeHuman(prone=0.0, recovery_progress=1.0, grounded=True,
                    balance_offset=0.0, balance_vel=0.0, _com_h=1.4,
                    foot_l_contact=True, foot_r_contact=True)
    for _ in range(35):
        sm.observe(h2)
    assert sm.verified == UPRIGHT_VERIFIED, sm.state_dict()
    h3 = _FakeHuman(prone=0.1, recovery_progress=1.0, grounded=True,
                    balance_offset=0.2, balance_vel=0.0, _com_h=1.4,
                    foot_l_contact=True, foot_r_contact=True)
    sm.observe(h3)
    assert sm.verified != UPRIGHT_VERIFIED, sm.state_dict()
    print("recovery_sm.self_test: PASS")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
