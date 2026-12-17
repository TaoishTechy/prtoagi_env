#!/usr/bin/env python3
"""goal_system.py — Goal management for maps and training plugins.

Goals motivate entities by providing measurable targets, progress tracking,
and reward/punishment signals. Goals are attached to maps and/or plugins.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
import math

@dataclass
class Goal:
    id: str
    name: str
    description: str
    metric: str                    # key in entity metrics or world state
    target: float
    direction: str = "maximize"    # maximize | minimize | maintain
    tolerance: float = 0.05
    weight: float = 1.0
    reward_scale: float = 1.0
    punish_scale: float = 0.5
    active: bool = True
    progress: float = 0.0
    achieved: bool = False
    history: List[float] = field(default_factory=list)

    def evaluate(self, current: float) -> float:
        """Returns signed reward contribution in [-punish_scale, +reward_scale]."""
        if not self.active:
            return 0.0
        self.history.append(current)
        if len(self.history) > 500:
            self.history = self.history[-500:]

        if self.direction == "maximize":
            err = self.target - current
            self.progress = max(0.0, min(1.0, current / max(self.target, 1e-6)))
        elif self.direction == "minimize":
            err = current - self.target
            self.progress = max(0.0, min(1.0, 1.0 - current / max(abs(self.target) + 1.0, 1e-6)))
        else:  # maintain
            err = abs(current - self.target)
            self.progress = max(0.0, 1.0 - err / max(self.tolerance * 4, 1e-6))

        self.achieved = abs(err) <= self.tolerance
        if self.achieved:
            return self.reward_scale * self.weight
        if err > 0:
            return -self.punish_scale * self.weight * min(1.0, err)
        return self.reward_scale * self.weight * (1.0 - min(1.0, abs(err)))

class GoalSystem:
    def __init__(self):
        self.goals: Dict[str, Goal] = {}
        self.map_goals: Dict[str, List[str]] = {}   # map_id -> [goal_ids]
        self.plugin_goals: Dict[str, List[str]] = {}

    def add(self, goal: Goal, map_id: Optional[str] = None, plugin_id: Optional[str] = None):
        self.goals[goal.id] = goal
        if map_id:
            self.map_goals.setdefault(map_id, []).append(goal.id)
        if plugin_id:
            self.plugin_goals.setdefault(plugin_id, []).append(goal.id)

    def evaluate_for_entity(self, entity_metrics: Dict[str, float], active_goals: Optional[List[str]] = None) -> Dict[str, float]:
        """Returns {goal_id: reward_contribution}."""
        out = {}
        ids = active_goals if active_goals is not None else list(self.goals.keys())
        for gid in ids:
            g = self.goals.get(gid)
            if not g or not g.active:
                continue
            current = entity_metrics.get(g.metric, 0.0)
            out[gid] = g.evaluate(current)
        return out

    def summary(self) -> Dict:
        return {
            "total_goals": len(self.goals),
            "achieved": sum(1 for g in self.goals.values() if g.achieved),
            "active": sum(1 for g in self.goals.values() if g.active),
        }
