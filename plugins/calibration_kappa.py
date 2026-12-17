#!/usr/bin/env python3
"""plugins/calibration_kappa.py — Meta-cog: improve live calibration (kappa)."""
from .base import TrainingPlugin

class CalibrationKappa(TrainingPlugin):
    plugin_id = "calibration_kappa"
    name = "Calibration (Kappa)"
    category = "metacog"
    description = "Rewards high kappa; punishes kappa collapse or overconfidence."

    def step(self, state, dt):
        k = state.get("kappa", 0.5)
        reward = max(0.0, k - 0.4) * 0.25
        punish = 0.35 if k < 0.3 else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "recalibrate" if k < 0.45 else "confident"}
