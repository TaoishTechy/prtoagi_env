#!/usr/bin/env python3
"""example_training.py — Demonstrate multi-entity, map loading, and plugin training signals."""
from training_manager import TrainingManager
from map_loader import list_maps

def main():
    tm = TrainingManager()
    print("=== Available ===")
    print(f"Plugins ({len(tm.plugins)}): {list(tm.plugins.keys())}")
    print(f"Maps ({len(list_maps())}): {list_maps()[:5]} ...")

    # Add entities
    e1 = tm.add_entity("Alpha", base_pos=[0.0, 0.0, 2.5], entity_id="E1")
    e2 = tm.add_entity("Beta", base_pos=[3.0, 0.0, 2.5], entity_id="E2")
    print(f"\nEntities: {[e.display_name for e in tm.entities.list_all()]}")

    # Load a map with obstacles
    tm.load_map("pillar_field")
    print(f"Loaded map: {tm.current_map_id}")

    # Simulate a few steps
    state = {
        "balance_offset": 0.12,
        "prone": 0.05,
        "energy": 0.82,
        "fatigue": 0.25,
        "pred_err": 0.18,
        "kappa": 0.48,
        "walk_speed": 1.1,
        "com_height": 1.25,
        "terrain_type": "flat",
        "recent_collisions": 0,
        "fairness": 0.95,
        "joint_progress": 0.4,
    }
    for i in range(5):
        sig = tm.step_entity("E1", state, 1/60)
        print(f"Step {i}: reward_delta={sig.get('reward_delta',0):+.3f} punish={sig.get('punish',0):.3f}")

    print("\n=== Summary ===")
    print(tm.summary())
    print("Entity metrics:", tm.entities.export_metrics())

if __name__ == "__main__":
    main()
