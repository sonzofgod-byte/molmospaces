"""Obstacle avoidance navigation task for wheeled robots.

The robot must navigate between rooms through doorways while avoiding furniture
and other obstacles. Uses bumper, LIDAR, and camera inputs for sensor-based navigation.
"""

import logging
from typing import Any

import numpy as np

from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.env.env import BaseMujocoEnv
from molmo_spaces.tasks.task import BaseMujocoTask

log = logging.getLogger(__name__)


class ObstacleNavTask(BaseMujocoTask):
    """Navigate to a target position while avoiding obstacles.

    Reward structure:
        - Distance-based: reward proportional to reduction in distance to goal
        - Collision penalty: -1.0 per bumper contact
        - Goal bonus: +10.0 for reaching within goal_threshold of target
        - Time penalty: -0.001 per step
    """

    def __init__(
        self,
        env: BaseMujocoEnv,
        exp_config: MlSpacesExpConfig,
        goal_threshold: float = 0.3,
    ) -> None:
        super().__init__(env, exp_config)
        self.exp_config = exp_config
        self._goal_threshold = goal_threshold
        self._target_pos = np.zeros(2)  # [x, y] target in world frame
        self._prev_dist_to_goal = np.inf
        self._total_collisions = 0

    def set_target(self, target_pos: np.ndarray) -> None:
        """Set the navigation target position [x, y]."""
        self._target_pos = np.array(target_pos[:2], dtype=np.float64)

    def reset(self, **kwargs) -> list[dict[str, Any]]:
        """Reset task state."""
        self._total_collisions = 0
        self.episode_step_count = 0

        # Compute initial distance to goal
        robot = self._env.robots[self._env.current_batch_index]
        base_pose = robot.robot_view.base.pose
        robot_pos = base_pose[:2, 3]
        self._prev_dist_to_goal = float(np.linalg.norm(robot_pos - self._target_pos))

        return self._get_observations()

    def step(self, action: dict[str, Any]) -> tuple:
        """Execute one navigation step."""
        self.last_action = action
        self.episode_step_count += 1

        # Apply control
        robot = self._env.robots[self._env.current_batch_index]
        robot.update_control(action)
        robot.compute_control()

        for _ in range(self._n_sim_steps_per_ctrl):
            self._env.step_simulation()

        # Compute distance to goal
        base_pose = robot.robot_view.base.pose
        robot_pos = base_pose[:2, 3]
        dist_to_goal = float(np.linalg.norm(robot_pos - self._target_pos))

        # Reward: progress toward goal
        reward = self._prev_dist_to_goal - dist_to_goal  # Positive when getting closer
        self._prev_dist_to_goal = dist_to_goal

        # Time penalty
        reward -= 0.001

        # Check for bumper collision (if bumper sensor available)
        bumper_hit = False
        if self._sensor_suite is not None and "bumper" in self._sensor_suite.sensors:
            bumper_obs = self._sensor_suite.sensors["bumper"].get_observation(self._env, self)
            if bumper_obs[0] > 0.5:
                reward -= 1.0
                self._total_collisions += 1
                bumper_hit = True

        # Check goal reached
        goal_reached = dist_to_goal < self._goal_threshold
        if goal_reached:
            reward += 10.0

        done = goal_reached
        truncated = self.episode_step_count >= self._task_horizon
        success = goal_reached

        observations = self._get_observations()

        # Cache
        self.action_cache.append(action)
        self.observation_cache.append(observations)
        self.reward_cache.append([float(reward)])
        self.terminal_cache.append([done])
        self.truncated_cache.append([truncated])
        self.success_cache.append([success])

        return observations, reward, done or truncated, {
            "success": success,
            "dist_to_goal": dist_to_goal,
            "bumper_hit": bumper_hit,
        }

    def _get_observations(self) -> list[dict[str, Any]]:
        obs: dict[str, Any] = {}

        if self._sensor_suite is not None:
            for sensor_uuid, sensor in self._sensor_suite.sensors.items():
                obs[sensor_uuid] = sensor.get_observation(self._env, self)

        # Add goal-relative info
        robot = self._env.robots[self._env.current_batch_index]
        base_pose = robot.robot_view.base.pose
        robot_pos = base_pose[:2, 3]
        goal_vec = self._target_pos - robot_pos
        obs["goal_relative"] = np.array(
            [goal_vec[0], goal_vec[1], np.linalg.norm(goal_vec)], dtype=np.float32
        )

        return [obs]

    def judge(self) -> dict[str, float]:
        robot = self._env.robots[self._env.current_batch_index]
        base_pose = robot.robot_view.base.pose
        dist = float(np.linalg.norm(base_pose[:2, 3] - self._target_pos))
        return {
            "dist_to_goal": dist,
            "goal_reached": float(dist < self._goal_threshold),
            "total_collisions": float(self._total_collisions),
            "episode_steps": float(self.episode_step_count),
        }

    def close(self) -> None:
        pass
