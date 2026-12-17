#!/usr/bin/env python3
"""plugins/base.py — Base class for Competitive Mobility and Meta-Cognitive training plugins.

Plugins observe entity state, compute shaped rewards/punishments, and propose
actions or parameter adjustments. They do not directly control physics.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class TrainingPlugin(ABC):
    plugin_id: str = "base"
    name: str = "Base Plugin"
    category: str = "mobility"  # mobility | metacog
    description: str = ""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.enabled = True
        self.reward_history: list = []

    @abstractmethod
    def step(self, entity_state: Dict[str, Any], dt: float) -> Dict[str, float]:
        """
        entity_state keys typically include:
          balance_offset, prone, energy, fatigue, pred_err, kappa,
          reward, walk_speed, com_height, terrain_type, water_depth, etc.
        Returns dict of shaped signals, e.g. {"reward_delta": 0.05, "punish": 0.0, "advice": ...}
        """
        pass

    def reset(self):
        self.reward_history.clear()
