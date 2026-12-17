#!/usr/bin/env python3
"""plugins/speed_control.py — Regulate walk speed for efficiency and stability."""
from .base import TrainingPlugin

class SpeedControl(TrainingPlugin):
    plugin_id = "speed_control"
    name = "Speed Control"
    category = "mobility"
    description = "Rewards target speed band; punishes excessive or insufficient speed."

    def step(self, state, dt):
        speed = abs(state.get("walk_speed", 0.0))
        target = self.config.get("target_speed", 1.2)
        err = abs(speed - target)
        reward = max(0.0, 0.12 - err * 0.1)
        punish = max(0.0, err - 0.8) * 0.2
        return {"reward_delta": reward, "punish": punish, "advice": "match_speed"}
