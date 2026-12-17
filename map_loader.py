#!/usr/bin/env python3
"""map_loader.py — Load and apply modular map/terrain definitions.

Maps define terrain amplitude, solid obstacles, and environmental zones.
They are swappable at runtime.
"""
from __future__ import annotations
import json, os
from typing import Dict, List, Optional, Any

HERE = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.path.join(HERE, "maps")

class MapDefinition:
    def __init__(self, data: Dict):
        self.id = data["id"]
        self.name = data.get("name", self.id)
        self.description = data.get("description", "")
        self.terrain_amp = float(data.get("terrain_amp", 0.15))
        self.obstacles: List[Dict] = data.get("obstacles", [])
        self.zones: List[Dict] = data.get("zones", [])
        self.goals: List[str] = data.get("goals", [])

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "terrain_amp": self.terrain_amp,
            "obstacles": self.obstacles,
            "zones": self.zones,
            "goals": self.goals,
        }

def list_maps() -> List[str]:
    if not os.path.isdir(MAPS_DIR):
        return []
    return [f[:-5] for f in os.listdir(MAPS_DIR) if f.endswith(".json")]

def load_map(map_id: str) -> Optional[MapDefinition]:
    path = os.path.join(MAPS_DIR, f"{map_id}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return MapDefinition(json.load(f))

def load_all_maps() -> Dict[str, MapDefinition]:
    return {mid: load_map(mid) for mid in list_maps() if load_map(mid)}
