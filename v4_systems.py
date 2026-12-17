#!/usr/bin/env python3
"""v4_systems.py — Core systems for ProtoAGI v4.0.

Static objects, terrain pockets, maze, hand setups, yaw, supine spawn,
gravity helpers, and inspector data. Does not override physics; proposes state.
"""
from __future__ import annotations
import json, math, os
from typing import Dict, List, Optional, Any

HERE = os.path.dirname(os.path.abspath(__file__))

def _load(name: str, default=None):
    path = os.path.join(HERE, name)
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default or {}

OBJECTS = _load("objects.json", {}).get("objects", [])
TERRAIN = _load("terrain.json", {})
MAZES = {m["id"]: m for m in _load("mazes.json", {}).get("mazes", [])}
HANDS = {h["id"]: h for h in _load("hands.json", {}).get("hands", [])}
ENTITIES = {e["entity_id"]: e for e in _load("entities.json", {}).get("entities", [])}

class StaticObject:
    def __init__(self, data: Dict):
        self.id = data["id"]
        self.type = data["type"]
        self.pos = list(data.get("pos", [0, 0, 0]))
        self.size = list(data.get("size", [1, 1, 1]))
        self.color = tuple(data.get("color", [128, 128, 128]))
        self.static = data.get("static", True)
        self.angle = float(data.get("angle", 0.0))
        self.state = data.get("state", "closed")
        self.climbable = data.get("climbable", False)
        self.clearance_h = data.get("clearance_h", 1.0)
        self.drag = data.get("drag", 1.0)

    def contains(self, x: float, z: float, margin: float = 0.1) -> bool:
        hx, hz = self.size[0] * 0.5 + margin, self.size[2] * 0.5 + margin
        return abs(x - self.pos[0]) <= hx and abs(z - self.pos[2]) <= hz

class TerrainPockets:
    def __init__(self, data: Dict):
        self.pockets = data.get("pockets", [])

    def element_at(self, x: float, z: float) -> Optional[Dict]:
        for p in self.pockets:
            dx, dz = x - p["center"][0], z - p["center"][1]
            if dx*dx + dz*dz <= p.get("radius", 1.0)**2:
                return p
        return None

    def effects(self, x: float, z: float) -> Dict[str, float]:
        el = self.element_at(x, z)
        if not el:
            return {"drag": 1.0, "friction": 1.0, "buoyancy": 0.0, "heat": 0.0, "type": "none"}
        t = el.get("type", "none")
        return {
            "type": t,
            "drag": el.get("drag", 1.0 if t != "water" else 3.0),
            "friction": el.get("friction", 1.0 if t != "ice" else 0.2),
            "buoyancy": 0.6 if t == "water" else 0.0,
            "heat": el.get("heat", 0.0),
        }

class MazeSystem:
    def __init__(self):
        self.current: Optional[str] = None
        self.history: List[Dict] = []
        self.best: Dict[str, float] = {}

    def load(self, maze_id: str) -> Optional[Dict]:
        m = MAZES.get(maze_id)
        if m:
            self.current = maze_id
        return m

    def complete(self, entity_id: str, time_s: float, path_len: float, falls: int) -> Dict:
        key = f"{self.current}:{entity_id}"
        prev = self.best.get(key, float("inf"))
        improved = time_s < prev
        if improved:
            self.best[key] = time_s
        rec = {"maze_id": self.current, "entity_id": entity_id, "time_s": time_s,
               "path_len": path_len, "falls": falls, "improved": improved, "delta": prev - time_s if prev < float("inf") else 0.0}
        self.history.append(rec)
        return rec

class HandSystem:
    def __init__(self):
        self.current: Optional[str] = None
        self.metrics: Dict[str, float] = {}

    def load(self, hand_id: str) -> Optional[Dict]:
        h = HANDS.get(hand_id)
        if h:
            self.current = hand_id
            self.metrics = {"grasp_quality": 0.0, "hand_force": 0.0, "hand_slip": 0, "hand_success": 0.0}
        return h

    def step(self, force: float, quality: float, slip: bool) -> Dict:
        self.metrics["hand_force"] = force
        self.metrics["grasp_quality"] = quality
        if slip:
            self.metrics["hand_slip"] = self.metrics.get("hand_slip", 0) + 1
        return dict(self.metrics)

class EntityInspector:
    def __init__(self):
        self.selected: Optional[str] = None
        self.edits: List[Dict] = []

    def select(self, entity_id: Optional[str]):
        self.selected = entity_id

    def edit(self, entity_id: str, field: str, value: Any) -> bool:
        # Only allow label / notes / scale edits; never measured metrics
        allowed = {"name", "gender_label", "notes", "mass_scale", "spawn_mode", "hand_id", "maze_id"}
        if field not in allowed:
            return False
        rec = {"entity_id": entity_id, "field": field, "value": value}
        self.edits.append(rec)
        if entity_id in ENTITIES:
            ENTITIES[entity_id][field] = value
        return True

    def summary(self, entity_id: str, live: Dict) -> Dict:
        base = ENTITIES.get(entity_id, {})
        return {**base, **live, "selected": self.selected == entity_id}
