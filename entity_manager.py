#!/usr/bin/env python3
"""entity_manager.py — Multi-entity management with individual metrics and editing.

Supports adding named entities, per-entity metric tracking, and runtime editing.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import copy

@dataclass
class EntityProfile:
    entity_id: str
    display_name: str
    base_pos: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    label_gender: str = "unspecified"
    pronoun: str = "they/them"
    color_tint: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    metrics: Dict[str, float] = field(default_factory=dict)
    goals_active: List[str] = field(default_factory=list)
    plugins_active: List[str] = field(default_factory=list)
    notes: str = ""
    editable: bool = True

    def update_metric(self, key: str, value: float):
        self.metrics[key] = float(value)

    def get_metric(self, key: str, default: float = 0.0) -> float:
        return float(self.metrics.get(key, default))

    def snapshot(self) -> Dict:
        return {
            "entity_id": self.entity_id,
            "display_name": self.display_name,
            "base_pos": list(self.base_pos),
            "metrics": dict(self.metrics),
            "goals_active": list(self.goals_active),
            "plugins_active": list(self.plugins_active),
        }

class EntityManager:
    def __init__(self):
        self.entities: Dict[str, EntityProfile] = {}
        self.next_id = 1

    def add(self, display_name: str, base_pos: Optional[List[float]] = None,
            entity_id: Optional[str] = None, **kwargs) -> EntityProfile:
        eid = entity_id or f"E{self.next_id}"
        self.next_id += 1
        profile = EntityProfile(
            entity_id=eid,
            display_name=display_name,
            base_pos=base_pos or [0.0, 0.0, 2.5],
            **kwargs
        )
        self.entities[eid] = profile
        return profile

    def get(self, entity_id: str) -> Optional[EntityProfile]:
        return self.entities.get(entity_id)

    def list_all(self) -> List[EntityProfile]:
        return list(self.entities.values())

    def edit(self, entity_id: str, **updates) -> bool:
        e = self.entities.get(entity_id)
        if not e or not e.editable:
            return False
        for k, v in updates.items():
            if hasattr(e, k):
                setattr(e, k, v)
        return True

    def remove(self, entity_id: str) -> bool:
        if entity_id in self.entities:
            del self.entities[entity_id]
            return True
        return False

    def export_metrics(self) -> Dict[str, Dict]:
        return {eid: e.snapshot() for eid, e in self.entities.items()}
