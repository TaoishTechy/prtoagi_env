#!/usr/bin/env python3
"""plugins/balance_training.py — Competitive Mobility: maintain upright balance."""
from .base import TrainingPlugin

class BalanceTraining(TrainingPlugin):
    plugin_id = "balance_training"
    name = "Balance Training"
    category = "mobility"
    description = "Rewards low |balance_offset| and low balance_vel; punishes instability."

    def step(self, state, dt):
        bo = abs(state.get("balance_offset", 0.0))
        bv = abs(state.get("balance_vel", 0.0))
        reward = max(0.0, 0.15 - bo * 2.0) - bv * 0.05
        punish = max(0.0, bo - 0.25) * 0.4
        return {"reward_delta": reward * dt * 60, "punish": punish, "advice": "stabilize" if bo > 0.15 else "hold"}
