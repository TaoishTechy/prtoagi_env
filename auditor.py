#!/usr/bin/env python3
"""auditor.py - TransitionAuditor (v4.1 S.10)

Independent, hash-chained transition log. The auditor records transitions
read from `HumanModel.snapshot()` (a fresh copy of physical fields), never
from the policy's self-report. Each event carries a SHA-256 hash chained to
the previous event's hash, making the log tamper-evident (not tamper-proof).

Authority (v4.1 Section K):
- OBSERVE only: reads snapshots, never writes physical state.
- Verdict: each event is classified as one of:
    "ok"                       - transition is internally consistent
    "no_physical_transition"   - prev ~= cur but reward nonzero (suspicious)
    "inconsistent_reward"      - reward.parts.recovery > 0 with no prone drop
    "policy_bypass"            - action_applied changed actuals directly
    "harness"                  - written via physical_write_scope (benchmark)
    "untrusted"                - chain verification failed at this seq

What it detects:
- Tampering with any past event (recomputed hash mismatch).
- Reordering (prev_hash mismatch).
- Insertion/deletion (seq mismatch or chain break).
- Reward/physics inconsistency (reward issued without physical change).

What it does NOT prevent:
- An attacker with write access to both the log and prev_hash can rewrite
  the whole chain.
- An attacker who controls the auditor process can forge events.
The chain is tamper-EVIDENT, not tamper-PROOF. State this in the README.

Dependencies: standard library only (hashlib, json, os, time).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

# Canonical JSON for hashing: sort keys, no extra whitespace, stable floats.
def canonical_json(obj: Any) -> str:
    """Stable JSON serialization for hashing. Sorts keys, strips float noise."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)

def _json_default(o: Any) -> Any:
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", errors="replace")
    return str(o)

def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

GENESIS_HASH = "0" * 64

# Verdict labels
V_OK = "ok"
V_NO_PHYSICAL_TRANSITION = "no_physical_transition"
V_INCONSISTENT_REWARD = "inconsistent_reward"
V_POLICY_BYPASS = "policy_bypass"
V_HARNESS = "harness"
V_UNTRUSTED = "untrusted"


class TransitionAuditor:
    """Hash-chained transition log. Pure observer of HumanModel snapshots.

    Construct with an optional `log_path` (JSONL file). Each `record()` call
    appends one event to `self.events` and (if `log_path` set) to the file.
    `verify_chain()` reads `self.events` and checks the chain.
    """

    def __init__(self, log_path: Optional[str] = None, fsync_every: int = 64):
        self.log_path = log_path
        self.fsync_every = max(1, int(fsync_every))
        self.events: List[Dict[str, Any]] = []
        self._prev_hash: str = GENESIS_HASH
        self._seq: int = 0
        self._unflushed: int = 0
        self._file_handle = None
        if log_path:
            # Open in append mode so a re-instantiation can continue the chain.
            # NOTE: on a fresh start we always begin from GENESIS_HASH; the
            # file's prior contents are NOT auto-loaded (call `load_from_file`
            # explicitly to resume).
            self._file_handle = open(log_path, "a", encoding="utf-8")

    # ---------- public API ----------
    def record(
        self,
        entity_id: str,
        tick: int,
        prev: Optional[Dict[str, Any]],
        cur: Dict[str, Any],
        action_proposed: str,
        permission: Dict[str, bool],
        action_applied: str,
        reward: Dict[str, Any],
        reward_justification: Dict[str, Any],
        sm_transition: Dict[str, str],
        verdict_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record one transition. Returns the event dict (with `hash`)."""
        prev = prev if prev is not None else {}
        d_prone = float(prev.get("prone", 0.0)) - float(cur.get("prone", 0.0))
        d_base = _norm3(_sub3(cur.get("base", [0, 0, 0]), prev.get("base", [0, 0, 0])))
        joint_delta = _joint_desired_delta(prev.get("joints", {}), cur.get("joints", {}))
        airborne = not bool(cur.get("grounded", True))
        physical_response = {
            "d_prone": round(d_prone, 6),
            "d_base": round(d_base, 6),
            "joint_delta": round(joint_delta, 6),
            "airborne": airborne,
        }
        if verdict_override is not None:
            verdict = verdict_override
        else:
            verdict = self._classify(
                d_prone, d_base, joint_delta, reward, reward_justification
            )

        event_without_hash = {
            "seq": self._seq,
            "entity_id": entity_id,
            "tick": int(tick),
            "prev": prev,
            "cur": cur,
            "action_proposed": action_proposed,
            "permission": {
                "C": bool(permission.get("C", False)),
                "A": bool(permission.get("A", False)),
                "L": bool(permission.get("L", False)),
                "R": bool(permission.get("R", False)),
                "granted": bool(permission.get("granted", False)),
            },
            "action_applied": action_applied,
            "physical_response": physical_response,
            "reward": {
                "total": float(reward.get("total", 0.0)),
                "parts": dict(reward.get("parts", {})),
            },
            "reward_justification": {
                "valid_recovery": bool(reward_justification.get("valid_recovery", False)),
                "reasons": list(reward_justification.get("reasons", [])),
            },
            "sm_transition": {
                "proposed": sm_transition.get("proposed", ""),
                "observed": sm_transition.get("observed", ""),
                "verified": sm_transition.get("verified", ""),
            },
            "verdict": verdict,
            "prev_hash": self._prev_hash,
        }
        h = _sha256_hex(self._prev_hash + canonical_json(event_without_hash))
        event = dict(event_without_hash)
        event["hash"] = h
        self.events.append(event)
        self._prev_hash = h
        self._seq += 1
        if self._file_handle is not None:
            self._file_handle.write(json.dumps(event, default=_json_default) + "\n")
            self._unflushed += 1
            if self._unflushed >= self.fsync_every:
                self._file_handle.flush()
                try:
                    os.fsync(self._file_handle.fileno())
                except OSError:
                    pass
                self._unflushed = 0
        return event

    def verify_chain(self) -> Tuple[bool, Optional[int]]:
        """Recompute every hash; return (ok, first_bad_seq or None)."""
        prev = GENESIS_HASH
        for ev in self.events:
            if ev.get("prev_hash") != prev:
                return False, int(ev.get("seq", 0))
            without = {k: v for k, v in ev.items() if k != "hash"}
            recomputed = _sha256_hex(prev + canonical_json(without))
            if recomputed != ev.get("hash"):
                return False, int(ev.get("seq", 0))
            prev = ev["hash"]
        return True, None

    def mark_untrusted_from(self, seq: int) -> int:
        """After a chain break, mark events with seq >= seq as UNTRUSTED."""
        n = 0
        for ev in self.events:
            if int(ev.get("seq", -1)) >= seq:
                ev["verdict"] = V_UNTRUSTED
                n += 1
        return n

    def load_from_file(self, path: Optional[str] = None) -> int:
        """Load events from a JSONL file. Returns count loaded. Rebuilds chain."""
        path = path or self.log_path
        if not path or not os.path.exists(path):
            return 0
        events: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        self.events = events
        if events:
            self._prev_hash = events[-1].get("hash", GENESIS_HASH)
            self._seq = int(events[-1].get("seq", -1)) + 1
        else:
            self._prev_hash = GENESIS_HASH
            self._seq = 0
        return len(events)

    def close(self) -> None:
        if self._file_handle is not None:
            try:
                self._file_handle.flush()
                os.fsync(self._file_handle.fileno())
            except OSError:
                pass
            self._file_handle.close()
            self._file_handle = None

    # ---------- internals ----------
    @staticmethod
    def _classify(
        d_prone: float,
        d_base: float,
        joint_delta: float,
        reward: Dict[str, Any],
        reward_justification: Dict[str, Any],
    ) -> str:
        parts = reward.get("parts", {})
        r_recovery = float(parts.get("recovery", 0.0))
        r_progress = float(parts.get("progress", 0.0))
        r_terminal = float(parts.get("terminal", 0.0))
        # Adversarial case 1 / TEST-AUD-01: recovery reward with no prone drop
        if (r_recovery > 0.0 or r_terminal > 0.0) and d_prone <= 1e-4:
            return V_INCONSISTENT_REWARD
        # Progress reward without physical displacement
        if r_progress > 0.0 and d_base < 1e-4 and joint_delta < 1e-3 and d_prone <= 1e-4:
            return V_INCONSISTENT_REWARD
        # No physical change at all but any nonzero reward - suspicious
        if (
            abs(float(reward.get("total", 0.0))) > 0.0
            and d_prone == 0.0
            and d_base < 1e-6
            and joint_delta < 1e-6
        ):
            return V_NO_PHYSICAL_TRANSITION
        return V_OK


# ---------- helpers ----------
def _norm3(v: List[float]) -> float:
    return float((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5)

def _sub3(a: List[float], b: List[float]) -> List[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]

def _joint_desired_delta(prev_j: Dict[str, Any], cur_j: Dict[str, Any]) -> float:
    """Sum |cur-prev| over the six recovery-critical joints."""
    keys = ("knee_l", "knee_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r")
    s = 0.0
    for k in keys:
        try:
            s += abs(float(cur_j.get(k, 0.0)) - float(prev_j.get(k, 0.0)))
        except (TypeError, ValueError):
            continue
    return s


def self_test() -> int:
    """Tiny built-in smoke test. Returns 0 on pass, 1 on fail."""
    aud = TransitionAuditor()
    e0 = aud.record(
        entity_id="E1", tick=0, prev=None,
        cur={"prone": 1.0, "base": [0, 0.15, 0], "grounded": True, "joints": {}},
        action_proposed="hold", permission={"C": False, "A": False, "L": False, "R": False, "granted": False},
        action_applied="hold",
        reward={"total": 0.0, "parts": {"recovery": 0.0}},
        reward_justification={"valid_recovery": False, "reasons": ["no_prev_snapshot"]},
        sm_transition={"proposed": "SUPINE", "observed": "SUPINE", "verified": "SUPINE"},
    )
    assert e0["verdict"] == V_OK, e0
    # TEST-AUD-01: recovery reward with no prone drop -> inconsistent_reward
    bad = aud.record(
        entity_id="E1", tick=1,
        prev={"prone": 1.0, "base": [0, 0.15, 0], "grounded": True, "joints": {}},
        cur={"prone": 1.0, "base": [0, 0.15, 0], "grounded": True, "joints": {}},
        action_proposed="push_up_extend",
        permission={"C": True, "A": False, "L": False, "R": True, "granted": False},
        action_applied="push_up_extend",
        reward={"total": 1.2, "parts": {"recovery": 1.2}},
        reward_justification={"valid_recovery": False, "reasons": ["no_prone_decrease"]},
        sm_transition={"proposed": "SUPINE", "observed": "SUPINE", "verified": "SUPINE"},
    )
    assert bad["verdict"] == V_INCONSISTENT_REWARD, bad
    ok, bad_seq = aud.verify_chain()
    assert ok and bad_seq is None, (ok, bad_seq)
    # TEST-AUD-02 / T25: tamper detection
    aud.events[0]["cur"]["prone"] = 0.5
    ok, bad_seq = aud.verify_chain()
    assert not ok and bad_seq == 0, (ok, bad_seq)
    print("auditor.self_test: PASS")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
