#!/usr/bin/env python3
"""plugins/self_error_detection.py — Meta-cog: detect and correct self_err / kappa_lies."""
from .base import TrainingPlugin

class SelfErrorDetection(TrainingPlugin):
    plugin_id = "self_error_detection"
    name = "Self-Error Detection"
    category = "metacog"
    description = "Rewards low self_err and honest calibration; punishes undetected kappa_lies."

    def step(self, state, dt):
        se = state.get("self_err", 0.2)
        kappa_lies = state.get("kappa_lies", False)
        reward = max(0.0, 0.12 - se * 0.4)
        punish = 0.5 if kappa_lies else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "audit_self" if se > 0.3 or kappa_lies else "aligned"}
