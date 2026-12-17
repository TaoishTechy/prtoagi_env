#!/usr/bin/env python3
"""plugins/__init__.py — Plugin registry for the 12 essential training plugins."""
from .balance_training import BalanceTraining
from .terrain_adaptation import TerrainAdaptation
from .obstacle_avoidance import ObstacleAvoidance
from .speed_control import SpeedControl
from .recovery_from_fall import RecoveryFromFall
from .energy_efficiency import EnergyEfficiency
from .prediction_error_minimization import PredictionErrorMinimization
from .calibration_kappa import CalibrationKappa
from .exploration_exploitation import ExplorationExploitation
from .joint_attention_dyad import JointAttentionDyad
from .fairness_monitoring import FairnessMonitoring
from .self_error_detection import SelfErrorDetection

REGISTRY = {
    "balance_training": BalanceTraining,
    "terrain_adaptation": TerrainAdaptation,
    "obstacle_avoidance": ObstacleAvoidance,
    "speed_control": SpeedControl,
    "recovery_from_fall": RecoveryFromFall,
    "energy_efficiency": EnergyEfficiency,
    "prediction_error_minimization": PredictionErrorMinimization,
    "calibration_kappa": CalibrationKappa,
    "exploration_exploitation": ExplorationExploitation,
    "joint_attention_dyad": JointAttentionDyad,
    "fairness_monitoring": FairnessMonitoring,
    "self_error_detection": SelfErrorDetection,
}

def load_plugin(plugin_id: str, config=None):
    cls = REGISTRY.get(plugin_id)
    if not cls:
        raise KeyError(f"Unknown plugin: {plugin_id}")
    return cls(config=config)

def list_plugins():
    return list(REGISTRY.keys())
