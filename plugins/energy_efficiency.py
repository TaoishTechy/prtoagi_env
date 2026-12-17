#!/usr/bin/env python3
"""plugins/energy_efficiency.py — Minimize energy cost per distance or task."""
from .base import TrainingPlugin

class EnergyEfficiency(TrainingPlugin):
    plugin_id = "energy_efficiency"
    name = "Energy Efficiency"
    category = "mobility"
    description = "Rewards high energy residual and low fatigue for given activity."

    def step(self, state, dt):
        energy = state.get("energy", 0.8)
        fatigue = state.get("fatigue", 0.2)
        reward = energy * 0.08 - fatigue * 0.05
        punish = 0.3 if energy < 0.3 else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "conserve" if fatigue > 0.5 else "efficient"}
