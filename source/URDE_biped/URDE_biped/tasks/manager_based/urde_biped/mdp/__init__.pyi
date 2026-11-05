# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    "feet_air_time",
    "foot_clearance_reward",
    "joint_pos_target_l2",
]

# Forward stable MDP terms lazily, then override with environment-specific terms below.
# The locomotion velocity mdp adds the legged-robot rewards (feet_air_time_positive_biped, feet_slide,
# track_lin_vel_xy_yaw_frame_exp, ...) on top of isaaclab.envs.mdp, which it re-exports itself.
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403
from isaaclab.envs.mdp import *  # noqa: F401, F403

from .rewards import feet_air_time, foot_clearance_reward, joint_pos_target_l2
