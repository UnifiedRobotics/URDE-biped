# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
from isaaclab_ovphysx.sensors import ContactSensorCfg as OvPhysXContactSensorCfg
from isaaclab_physx.sensors import ContactSensorCfg as PhysXContactSensorCfg

from isaaclab_tasks.utils import PresetCfg, preset

from . import mdp

##
# Pre-defined configs
##

from .articulation_cfg import URDE_BIPED_CFG  # isort:skip

##
# Scene definition
##


# Root rigid body of the robot. The links are nested in the USD
# (hips_y/left_hip_z/left_hip_x/left_thigh/left_shin/left_foot) rather than flat like H1/G1, and the contact
# sensor rebuilds its body glob as "<parent>/<leaf>", so a single "Robot/.*" sensor can't see the
# feet. Each foot therefore gets its own sensor with its full path.
ROBOT_BODY_PATH = "{ENV_REGEX_NS}/Robot/Geometry/base_link/hips_y"
LEFT_FOOT_PATH = f"{ROBOT_BODY_PATH}/left_hip_z/left_hip_x/left_thigh/left_shin/left_foot"
RIGHT_FOOT_PATH = f"{ROBOT_BODY_PATH}/right_hip_z/right_hip_x/right_thigh/right_shin/right_foot"


def foot_contact_sensor_preset(prim_path: str) -> PresetCfg:
    """Contact sensor for one foot, with one config per physics backend."""
    kwargs = dict(prim_path=prim_path, history_length=3, track_air_time=True)
    physx = PhysXContactSensorCfg(**kwargs)
    return preset(
        default=physx,
        physx=physx,
        newton_mjwarp=NewtonContactSensorCfg(**kwargs),
        ovphysx=OvPhysXContactSensorCfg(**kwargs),
    )


@configclass
class UrdeBipedSceneCfg(InteractiveSceneCfg):
    """Configuration for the URDE biped scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot
    robot: ArticulationCfg = URDE_BIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/body_link/imu_link")

    # foot contact sensors (ground contact / air time)
    contact_left_foot = foot_contact_sensor_preset(LEFT_FOOT_PATH)
    contact_right_foot = foot_contact_sensor_preset(RIGHT_FOOT_PATH)

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=5000.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_position = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5)


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), 
            lin_vel_y=(-1.0, 1.0), 
            ang_vel_z=(-1.0, 1.0), 
            heading=(-math.pi, math.pi)
        ),
    )



@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_height = ObsTerm(func=mdp.base_pos_z, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)


        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # fallen over: no body contact sensor, so terminate on tilt / height instead
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(40.0)})
    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.3})


@configclass
class EventCfg:
    """Configuration for events."""
    
    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="hips_y"),
            # Multiplicative ±25% log-uniform. Scale-invariant across robot sizes
            # (no per-robot kg overrides needed) with geometric mean 1.0 and
            # symmetric inverse perturbation (acceleration symmetric around nominal).
            "mass_distribution_params": (1 / 1.25, 1.25),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )

    base_com = preset(
        default=EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="hips_y"),
                "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
            },
        ),
        newton_mjwarp=None,
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="hips_y"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    # -- gait / posture
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.5,
        params={
            "sensor_names": ["contact_left_foot", "contact_right_foot"],
            "command_name": "base_velocity",
            "threshold": 0.4,
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=0.25,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "target_height": 0.20,
            "std": 0.05,
            "tanh_mult": 2.0,
        },
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.005)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # -- penalties
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-6)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.001)
    # dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)

    # -- termination penalty
    termination = RewTerm(func=mdp.is_terminated, weight=-50.0)



##
# Environment configuration
##


@configclass
class UrdeBipedEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: UrdeBipedSceneCfg = UrdeBipedSceneCfg(num_envs=2048, env_spacing=2.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 20.0
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


@configclass
class UrdeBipedEnvCfg_PLAY(UrdeBipedEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 1
        self.scene.env_spacing = 4.0
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushes; keep the startup mass/friction/etc. DR so play still
        # exercises a randomly sampled physical instance of the robot
        self.events.push_robot = None

        # Commands available during play
        self.curriculum = None
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # run indefinitely during play: disable the time-out termination
        self.terminations.time_out = None

@configclass
class Oct2PolicyCfg(ObsGroup):
    """The 37-dim observation of the 2026-10-02 runs: base height first, then the current terms.

    Term order is the input order of the network, so this can't subclass ``PolicyCfg`` (a subclass appends
    its terms after the parent's). There is no noise because this group is only used for play.
    """

    base_height = ObsTerm(func=mdp.base_pos_z)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class UrdeBipedEnvCfg_PLAY_OCT2(UrdeBipedEnvCfg_PLAY):
    """Play the 2026-10-02 checkpoints, using the settings saved in that run's ``params/env.yaml``.

    That run's robot (``urde_biped.usd``) no longer exists, so this runs on the current USD.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = Oct2PolicyCfg()
        self.actions.joint_position.scale = 50.0
        self.scene.robot.actuators["wheels"].stiffness = 1.0
        self.scene.robot.actuators["wheels"].damping = 10.0

        # that run only commanded lateral velocity, without heading control
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.heading_control_stiffness = 1.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = None

        self.terminations.base_too_low.params["minimum_height"] = 0.4
