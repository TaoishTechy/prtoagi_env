#!/usr/bin/env python3
"""plugins/fairness_monitoring.py — Meta-cog/social: maintain turn fairness and contribution equity."""
from .base import TrainingPlugin

class FairnessMonitoring(TrainingPlugin):
    plugin_id = "fairness_monitoring"
    name = "Fairness Monitoring"
    category = "metacog"
    description = "Rewards high fairness index; punishes turn monopoly or contribution imbalance."

    def step(self, state, dt):
        fair = state.get("fairness", 1.0)
        reward = max(0.0, fair - 0.6) * 0.2
        punish = 0.4 if fair < 0.4 else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "yield" if fair < 0.7 else "balanced"}
