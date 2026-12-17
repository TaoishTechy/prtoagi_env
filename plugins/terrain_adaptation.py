#!/usr/bin/env python3
"""plugins/terrain_adaptation.py — Adapt gait and posture to terrain type and slope."""
from .base import TrainingPlugin

class TerrainAdaptation(TrainingPlugin):
    plugin_id = "terrain_adaptation"
    name = "Terrain Adaptation"
    category = "mobility"
    description = "Rewards stable progress on hills/dips; punishes sliding or falling on slopes."

    def step(self, state, dt):
        ttype = state.get("terrain_type", "flat")
        prone = state.get("prone", 0.0)
        bo = abs(state.get("balance_offset", 0.0))
        reward = 0.05 if ttype in ("hill", "dip") and bo < 0.1 and prone < 0.2 else 0.0
        punish = 0.3 if ttype != "flat" and prone > 0.5 else 0.0
        return {"reward_delta": reward, "punish": punish, "advice": "adapt_gait" if ttype != "flat" else "normal"}
