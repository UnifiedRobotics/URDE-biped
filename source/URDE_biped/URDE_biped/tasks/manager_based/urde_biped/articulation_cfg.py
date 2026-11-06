
# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Universal Robots.
Reference: https://github.com/ros-industrial/universal_robot
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# source/URDE_biped/assets/bipedal_robot.usd, relative to this file so the repo works on any machine.
_ASSETS_DIR = Path(__file__).resolve().parents[4] / "assets"


def _spawn_with_nested_contacts(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Usd, UsdPhysics  # noqa: PLC0415
    from isaaclab.sim.spawners.from_files import spawn_from_usd  # noqa: PLC0415

    # spawn without spawn_from_usd's own clone wrapper (the caller below applies it)
    prim = spawn_from_usd.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    if cfg.activate_contact_sensors:
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                sim_utils.activate_contact_sensors(str(child.GetPath()))
    return prim


def spawn_from_usd_nested_contacts(prim_path, cfg, *args, **kwargs):
    """``spawn_from_usd`` that also enables contact reporting on nested rigid bodies.

    Isaac Lab's ``activate_contact_sensors`` stops descending at the first rigid body it finds. This robot's
    links are nested under ``body_link`` (body_link/left_hip/.../left_foot), so only ``body_link`` would
    get the contact report API and the foot contact sensors would find nothing. Here every rigid body in
    the spawned asset gets it, before ``clone`` copies the robot to the other envs.

    Isaac Lab imports are deferred to call time: this module is imported before ``SimulationApp``
    starts, and loading ``pxr`` that early crashes the app.
    """
    from isaaclab.sim.utils import clone  # noqa: PLC0415

    return clone(_spawn_with_nested_contacts)(prim_path, cfg, *args, **kwargs)


URDE_BIPED_CFG = ArticulationCfg(

# Where is the USD file for this robot?
spawn=sim_utils.UsdFileCfg(
    func=spawn_from_usd_nested_contacts,
    usd_path=str(_ASSETS_DIR / "bipedal_robot.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, 
            solver_position_iteration_count=8, 
            solver_velocity_iteration_count=0
        ),
    ),
# What is its initial position of the robot, and its joints?
    init_state=ArticulationCfg.InitialStateCfg(
        # body_link origin sits 0.64 m above the foot soles with straight legs
        pos=(0.0, 0.0, 0.66),
        joint_pos={
            "left_hip_joint": 0.0,
            "left_thigh_joint": 0.0,
            "left_knee_joint": 0.0,
            "left_ankle_joint": 0.0,

            "right_hip_joint": 0.0,
            "right_thigh_joint": 0.0,
            "right_knee_joint": 0.0,
            "right_ankle_joint": 0.0,
        },
    ),
# What parts of the robot move, and how stiff / damped are they?
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            effort_limit_sim=20.0,
            velocity_limit_sim=30.0,
            stiffness=20.0,
            damping=2.0,
        ),
    }
)
