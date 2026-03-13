"""Robovacuum robot implementation.

A differential-drive robovacuum with two driven wheels, bump/cliff sensors,
a forward-facing camera, and optional LIDAR. Designed for floor coverage,
navigation, and obstacle avoidance tasks in indoor environments.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
from mujoco import MjData

from molmo_spaces.controllers.diff_drive_vel import DiffDriveVelocityController
from molmo_spaces.kinematics.mujoco_kinematics import MlSpacesKinematics
from molmo_spaces.kinematics.parallel.dummy_parallel_kinematics import DummyParallelKinematics
from molmo_spaces.robots.abstract import Robot

if TYPE_CHECKING:
    from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
    from molmo_spaces.configs.robot_configs import RobovacuumRobotConfig


# Robovacuum physical parameters (Roomba-like)
WHEEL_BASE = 0.28  # Distance between left and right wheels (meters)
WHEEL_RADIUS = 0.03  # Wheel radius (meters)


class RobovacuumRobot(Robot):
    """Robovacuum robot with differential drive control."""

    def __init__(self, mj_data: MjData, config: "MlSpacesExpConfig") -> None:
        super().__init__(mj_data, config)
        robot_config: "RobovacuumRobotConfig" = config.robot_config

        self._robot_view = robot_config.robot_view_factory(
            mj_data, robot_config.robot_namespace
        )

        # Differential drive velocity controller for the wheels
        wheel_group = self._robot_view.get_move_group("wheels")
        self._diff_drive_controller = DiffDriveVelocityController(
            robot_move_group=wheel_group,
            wheel_base=robot_config.wheel_base,
            wheel_radius=robot_config.wheel_radius,
            max_linear_vel=robot_config.max_linear_vel,
            max_angular_vel=robot_config.max_angular_vel,
        )

        self._kinematics = MlSpacesKinematics(
            self.mj_model,
            namespace=robot_config.robot_namespace,
            robot_view_factory=robot_config.robot_view_factory,
        )
        self._parallel_kinematics = DummyParallelKinematics(
            robot_config,
            self._kinematics,
            "wheels",
            ["base"],
        )
        self._last_cmd_action: dict[str, np.ndarray] | None = None

    @property
    def namespace(self):
        return self.exp_config.robot_config.robot_namespace

    @property
    def robot_view(self):
        return self._robot_view

    @property
    def kinematics(self):
        return self._kinematics

    @property
    def parallel_kinematics(self):
        return self._parallel_kinematics

    @property
    def controllers(self):
        return {"wheels": self._diff_drive_controller}

    @property
    def state_dim(self):
        # [x, y, theta, left_wheel_vel, right_wheel_vel]
        return 5

    def action_dim(self, move_group_ids: list[str]):
        return sum(
            self._robot_view.get_move_group(mg_id).n_actuators for mg_id in move_group_ids
        )

    def update_control(self, action_command_dict: dict[str, Any]) -> None:
        """Update control targets from action commands.

        Expected action_command_dict:
            {"wheels": np.array([linear_vel, angular_vel])}
        """
        self._last_cmd_action = action_command_dict
        if "wheels" in action_command_dict and action_command_dict["wheels"] is not None:
            self._diff_drive_controller.set_target(action_command_dict["wheels"])

    def compute_control(self) -> None:
        """Compute and apply wheel velocity commands."""
        ctrl = self._diff_drive_controller.compute_ctrl_inputs()
        self._robot_view.get_move_group("wheels").ctrl = ctrl

    def set_joint_pos(self, robot_joint_pos_dict) -> None:
        for mg_id, joint_pos in robot_joint_pos_dict.items():
            self._robot_view.get_move_group(mg_id).joint_pos = joint_pos

    def set_world_pose(self, robot_world_pose) -> None:
        self._robot_view.base.pose = robot_world_pose

    def reset(self) -> None:
        self._last_cmd_action = None
        self._diff_drive_controller.reset()

    @staticmethod
    def robot_model_root_name() -> str:
        return "base"
