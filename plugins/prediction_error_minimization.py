#!/usr/bin/env python3
"""plugins/prediction_error_minimization.py — Meta-cog: drive pred_err toward zero."""
from .base import TrainingPlugin

class PredictionErrorMinimization(TrainingPlugin):
    plugin_id = "prediction_error_minimization"
    name = "Prediction Error Minimization"
    category = "metacog"
    description = "Rewards reduction of prediction error; punishes persistent high pred_err."

    def step(self, state, dt):
        pe = state.get("pred_err", 0.3)
        reward = max(0.0, 0.15 - pe * 0.5)
        punish = max(0.0, pe - 0.4) * 0.3
        return {"reward_delta": reward, "punish": punish, "advice": "calibrate" if pe > 0.2 else "stable"}
