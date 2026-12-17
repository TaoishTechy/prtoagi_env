#!/usr/bin/env python3
"""plugins/recovery_from_fall.py — Train rapid recovery from prone or ragdoll."""
from .base import TrainingPlugin

class RecoveryFromFall(TrainingPlugin):
    plugin_id = "recovery_from_fall"
    name = "Recovery from Fall"
    category = "mobility"
    description = "Strong reward for reducing prone and successful push-up recovery."

    def step(self, state, dt):
        prone = state.get("prone", 0.0)
        recovery = state.get("recovery_progress", 0.0)
        reward = recovery * 0.3 + max(0.0, 0.2 - prone * 0.5)
        punish = 0.4 if prone > 0.8 else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "push_up" if prone > 0.3 else "stand"}
