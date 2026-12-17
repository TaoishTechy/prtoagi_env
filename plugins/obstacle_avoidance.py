#!/usr/bin/env python3
"""plugins/obstacle_avoidance.py — Detect and avoid solid obstacles."""
from .base import TrainingPlugin

class ObstacleAvoidance(TrainingPlugin):
    plugin_id = "obstacle_avoidance"
    name = "Obstacle Avoidance"
    category = "mobility"
    description = "Rewards clearance from solid obstacles; punishes collisions."

    def step(self, state, dt):
        collisions = state.get("recent_collisions", 0)
        clearance = state.get("nearest_obstacle_dist", 5.0)
        reward = max(0.0, 0.1 - collisions * 0.2)
        punish = 0.5 if collisions > 0 else 0.0
        advice = "steer_away" if clearance < 1.5 else "clear"
        return {"reward_delta": reward, "punish": punish, "advice": advice}
