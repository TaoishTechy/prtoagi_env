#!/usr/bin/env python3
"""plugins/joint_attention_dyad.py — Meta-cog/social: promote joint attention in dyad."""
from .base import TrainingPlugin

class JointAttentionDyad(TrainingPlugin):
    plugin_id = "joint_attention_dyad"
    name = "Joint Attention (Dyad)"
    category = "metacog"
    description = "Rewards mutual gaze and joint attention; supports dyad cooperation."

    def step(self, state, dt):
        ja = state.get("joint_attention", 0.0)
        gaze = state.get("gaze_on_other", 0.0)
        reward = (ja + gaze) * 0.15
        return {"reward_delta": reward, "punish": 0.0, "advice": "look_at_partner" if gaze < 0.3 else "shared_focus"}
