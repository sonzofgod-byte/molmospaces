import numpy as np

from molmo_spaces.controllers.abstract import Controller
from molmo_spaces.robots.robot_views.abstract import RobotBaseGroup


class DiffDriveVelocityController(Controller):
    """
    Velocity-command differential drive controller for wheeled robots.

    Accepts (linear_velocity, angular_velocity) commands and converts them to
    individual wheel velocities using differential drive kinematics. Designed
    for RL policies that output continuous velocity commands directly.

    Kinematics:
        v_left  = (v - (wheel_base / 2) * omega) / wheel_radius
        v_right = (v + (wheel_base / 2) * omega) / wheel_radius
    """

    def __init__(
        self,
        robot_move_group: RobotBaseGroup,
        wheel_base: float,
        wheel_radius: float,
        max_linear_vel: float = 0.5,
        max_angular_vel: float = 2.0,
    ) -> None:
        super().__init__(robot_move_group)

        self.wheel_base = wheel_base
        self.wheel_radius = wheel_radius
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel

        self.ctrl_dim = robot_move_group.n_actuators
        self.ctrl_range = robot_move_group.ctrl_limits

        self._stationary = True
        self._target = np.zeros(2)  # [linear_vel, angular_vel]

        self.reset()

    @property
    def stationary(self):
        return self._stationary

    @property
    def target(self):
        return self._target

    def set_target(self, target_vel) -> None:
        """Set target velocity command.

        Args:
            target_vel: [linear_velocity, angular_velocity] in m/s and rad/s.
        """
        self._stationary = False
        self._target = np.array(target_vel, dtype=np.float64)
        # Clip to velocity limits
        self._target[0] = np.clip(self._target[0], -self.max_linear_vel, self.max_linear_vel)
        self._target[1] = np.clip(self._target[1], -self.max_angular_vel, self.max_angular_vel)

    def set_to_stationary(self) -> None:
        self._stationary = True
        self._target = np.zeros(2)

    def compute_ctrl_inputs(self):
        """Convert (v, omega) to wheel velocities via differential drive kinematics."""
        v, omega = self._target

        v_left = (v - (self.wheel_base / 2.0) * omega) / self.wheel_radius
        v_right = (v + (self.wheel_base / 2.0) * omega) / self.wheel_radius

        ctrl_inputs = np.array([v_left, v_right])
        ctrl_inputs = np.clip(ctrl_inputs, self.ctrl_range[:, 0], self.ctrl_range[:, 1])

        return ctrl_inputs

    def reset(self) -> None:
        self.set_to_stationary()
