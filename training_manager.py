#!/usr/bin/env python3
"""training_manager.py — Orchestrates plugins, goals, maps, and multi-entity training.

Applies shaped rewards/punishments from the 12 essential plugins and map goals.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Any
from goal_system import GoalSystem, Goal
from entity_manager import EntityManager
from map_loader import load_map, list_maps
from plugins import load_plugin, list_plugins

class TrainingManager:
    def __init__(self):
        self.goals = GoalSystem()
        self.entities = EntityManager()
        self.plugins: Dict[str, Any] = {}
        self.current_map_id: Optional[str] = None
        self._init_default_goals()
        self._load_all_plugins()

    def _init_default_goals(self):
        defaults = [
            Goal("balance_stable", "Stable Balance", "Keep |balance_offset| low", "balance_offset", 0.05, "minimize", 0.05, 1.0),
            Goal("energy_conserve", "Conserve Energy", "Maintain high residual energy", "energy", 0.7, "maximize", 0.1, 0.8),
            Goal("terrain_adapt", "Terrain Adaptation", "Stay upright on non-flat terrain", "prone", 0.1, "minimize", 0.15, 1.0),
            Goal("obstacle_clear", "Clear Obstacles", "Minimize collisions", "recent_collisions", 0.0, "minimize", 0.5, 1.2),
            Goal("recovery", "Fast Recovery", "Reduce prone quickly", "prone", 0.0, "minimize", 0.1, 1.5),
            Goal("speed_control", "Speed Control", "Match target walk speed", "walk_speed", 1.2, "maintain", 0.3, 0.7),
            Goal("pred_err_low", "Low Prediction Error", "Drive pred_err down", "pred_err", 0.05, "minimize", 0.05, 1.0),
            Goal("kappa_high", "High Calibration", "Keep kappa elevated", "kappa", 0.6, "maximize", 0.1, 1.0),
            Goal("fairness_high", "High Fairness", "Maintain dyad fairness", "fairness", 0.8, "maximize", 0.1, 1.0),
            Goal("joint_progress", "Joint Progress", "Advance shared task", "joint_progress", 0.7, "maximize", 0.1, 1.2),
        ]
        for g in defaults:
            self.goals.add(g)

    def _load_all_plugins(self):
        for pid in list_plugins():
            try:
                self.plugins[pid] = load_plugin(pid)
            except Exception:
                pass

    def load_map(self, map_id: str) -> bool:
        m = load_map(map_id)
        if not m:
            return False
        self.current_map_id = map_id
        # Activate map goals
        for gid in m.goals:
            if gid in self.goals.goals:
                self.goals.goals[gid].active = True
        return True

    def add_entity(self, name: str, base_pos=None, **kwargs):
        return self.entities.add(name, base_pos=base_pos, **kwargs)

    def step_entity(self, entity_id: str, state: Dict[str, Any], dt: float) -> Dict[str, float]:
        """Run active plugins and goals for one entity. Returns aggregated signals."""
        profile = self.entities.get(entity_id)
        if not profile:
            return {}
        # Update metrics from state
        for k in ("balance_offset", "prone", "energy", "fatigue", "pred_err", "kappa",
                  "walk_speed", "com_height", "fairness", "joint_progress", "self_err"):
            if k in state:
                profile.update_metric(k, state[k])

        signals = {"reward_delta": 0.0, "punish": 0.0, "advice": []}
        # Plugins
        active_plugins = profile.plugins_active or list(self.plugins.keys())
        for pid in active_plugins:
            p = self.plugins.get(pid)
            if not p or not p.enabled:
                continue
            out = p.step(state, dt)
            signals["reward_delta"] += out.get("reward_delta", 0.0)
            signals["punish"] += out.get("punish", 0.0)
            if "advice" in out:
                signals["advice"].append(out["advice"])

        # Goals
        goal_rewards = self.goals.evaluate_for_entity(profile.metrics, profile.goals_active or None)
        signals["reward_delta"] += sum(goal_rewards.values())
        signals["goal_breakdown"] = goal_rewards
        return signals

    def summary(self) -> Dict:
        return {
            "entities": len(self.entities.entities),
            "plugins_loaded": len(self.plugins),
            "maps_available": len(list_maps()),
            "current_map": self.current_map_id,
            "goals": self.goals.summary(),
        }
