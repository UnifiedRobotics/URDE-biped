# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TeleopVelocityCommand:
    """Overrides the ``base_velocity`` command term each step from a ROS 2 Twist topic.

    Subscribes to *topic* (``geometry_msgs/msg/Twist``, e.g. from ``teleop_twist_joy``) and maps
    ``linear.x`` -> forward speed, ``linear.y`` -> leftward speed and ``angular.z`` -> yaw rate.

    The (x, y, yaw) command vector is expressed in the ``body_link`` frame, which is rotated 90
    degrees from the usual robot convention: the legs are spaced along body x and swing along body
    y, so walking forward is motion along body y and the left leg is on the -x side. *forward_sign*
    picks which end of body y counts as the front (+1: +y, which puts the ``left_*`` links on the
    robot's left; -1: -y).

    The task's command term runs in heading mode (``heading_command=True``), where it recomputes
    the yaw rate from a random heading target on every step, just before the observations are
    built. Heading control, standing envs and random resampling are therefore all switched off
    per step here, otherwise the yaw input would never reach the policy.

    Must be constructed after the ``isaacsim.ros2.bridge`` extension has been enabled
    (which itself requires a live ``SimulationApp``), since ``rclpy`` here is the
    Omniverse-compiled build provided by that extension, not the system ``rclpy``.
    """

    def __init__(self, topic: str = "/cmd_vel", command_name: str = "base_velocity", forward_sign: int = 1):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node

        self._command_name = command_name
        self._forward_sign = forward_sign
        self._lin_x = 0.0
        self._lin_y = 0.0
        self._ang = 0.0

        if not rclpy.ok():
            rclpy.init()

        outer = self

        class _TeleopSubscriber(Node):
            def __init__(self) -> None:
                super().__init__("urde_biped_teleop_bridge")
                self.create_subscription(Twist, topic, self._on_twist, 10)

            def _on_twist(self, msg: Twist) -> None:
                outer._lin_x = msg.linear.x
                outer._lin_y = msg.linear.y
                outer._ang = msg.angular.z

        self._node = _TeleopSubscriber()

    def spin(self) -> None:
        """Process any pending ROS 2 messages without blocking."""
        import rclpy

        rclpy.spin_once(self._node, timeout_sec=0.0)

    def apply(self, env: "ManagerBasedRLEnv") -> None:
        """Spin once, then overwrite the ``base_velocity`` command with the latest Twist."""
        self.spin()
        term = env.command_manager.get_term(self._command_name)
        term.time_left[:] = 1.0e9  # never resample a random command
        term.is_standing_env[:] = False
        term.is_heading_env[:] = False  # stop heading control from overwriting the yaw rate
        term.vel_command_b[:, 0] = -self._forward_sign * self._lin_y
        term.vel_command_b[:, 1] = self._forward_sign * self._lin_x
        term.vel_command_b[:, 2] = self._ang

    def close(self) -> None:
        self._node.destroy_node()
