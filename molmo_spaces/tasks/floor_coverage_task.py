"""Floor coverage task for robovacuum robots.

The robot must traverse and "cover" the floor area of rooms. Coverage is tracked
via a discretized 2D grid. Reward is based on the percentage of floor cells visited.
Supports both RL (reward-based) and demonstration generation.
"""

import logging
from typing import Any

import numpy as np

from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.env.env import BaseMujocoEnv
from molmo_spaces.tasks.task import BaseMujocoTask

log = logging.getLogger(__name__)


class FloorCoverageTask(BaseMujocoTask):
    """Floor coverage task: navigate to cover maximum floor area.

    The robot earns reward for visiting new grid cells. Episode ends when
    coverage threshold is reached or time limit expires.

    Reward structure:
        - +1.0 for each newly visited cell (normalized by total cells)
        - -0.01 per step (time penalty to encourage efficiency)
        - -0.5 for bumper collision (encourages obstacle avoidance)
        - +10.0 bonus for reaching coverage threshold
    """

    def __init__(
        self,
        env: BaseMujocoEnv,
        exp_config: MlSpacesExpConfig,
        grid_resolution: float = 0.1,
        coverage_threshold: float = 0.8,
        grid_bounds: tuple[float, float, float, float] | None = None,
    ) -> None:
        super().__init__(env, exp_config)
        self.exp_config = exp_config

        self._grid_resolution = grid_resolution
        self._coverage_threshold = coverage_threshold

        # Grid bounds: (x_min, x_max, y_min, y_max) in world coordinates
        # If not specified, will be inferred from scene geometry on reset
        self._grid_bounds = grid_bounds

        # Coverage tracking
        self._visited_cells: set[tuple[int, int]] = set()
        self._total_reachable_cells = 0
        self._coverage_ratio = 0.0

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates to grid cell indices."""
        assert self._grid_bounds is not None
        x_min, x_max, y_min, y_max = self._grid_bounds
        gx = int((x - x_min) / self._grid_resolution)
        gy = int((y - y_min) / self._grid_resolution)
        nx = int((x_max - x_min) / self._grid_resolution)
        ny = int((y_max - y_min) / self._grid_resolution)
        gx = max(0, min(gx, nx - 1))
        gy = max(0, min(gy, ny - 1))
        return (gx, gy)

    def _estimate_reachable_cells(self) -> int:
        """Estimate the number of reachable floor cells in the grid."""
        assert self._grid_bounds is not None
        x_min, x_max, y_min, y_max = self._grid_bounds
        nx = int((x_max - x_min) / self._grid_resolution)
        ny = int((y_max - y_min) / self._grid_resolution)
        # Conservative estimate: assume 60% of grid is floor (rest is furniture/walls)
        return max(1, int(nx * ny * 0.6))

    def reset(self, **kwargs) -> list[dict[str, Any]]:
        """Reset the task and coverage tracking."""
        self._visited_cells.clear()
        self._coverage_ratio = 0.0

        # Set default grid bounds if not specified
        if self._grid_bounds is None:
            # Default to a reasonable room size centered at origin
            self._grid_bounds = (-5.0, 5.0, -5.0, 5.0)

        self._total_reachable_cells = self._estimate_reachable_cells()

        # Mark starting cell as visited
        robot = self._env.robots[self._env.current_batch_index]
        base_pose = robot.robot_view.base.pose
        x, y = base_pose[0, 3], base_pose[1, 3]
        cell = self._world_to_grid(x, y)
        self._visited_cells.add(cell)

        return self._get_observations()

    def step(self, action: dict[str, Any]) -> tuple:
        """Execute one step: apply action, update coverage, compute reward."""
        # Store action for sensors
        self.last_action = action
        self.episode_step_count += 1

        # Apply control and step physics
        robot = self._env.robots[self._env.current_batch_index]
        robot.update_control(action)
        robot.compute_control()

        for _ in range(self._n_sim_steps_per_ctrl):
            self._env.step_simulation()

        # Update coverage tracking
        base_pose = robot.robot_view.base.pose
        x, y = base_pose[0, 3], base_pose[1, 3]
        cell = self._world_to_grid(x, y)
        is_new_cell = cell not in self._visited_cells
        self._visited_cells.add(cell)

        self._coverage_ratio = len(self._visited_cells) / self._total_reachable_cells

        # Compute reward
        reward = 0.0
        if is_new_cell:
            reward += 1.0 / self._total_reachable_cells  # Normalized new cell reward
        reward -= 0.001  # Small time penalty

        # Check termination
        done = False
        truncated = self.episode_step_count >= self._task_horizon
        success = self._coverage_ratio >= self._coverage_threshold

        if success:
            reward += 10.0
            done = True

        observations = self._get_observations()

        # Cache results
        self.action_cache.append(action)
        self.observation_cache.append(observations)
        self.reward_cache.append([float(reward)])
        self.terminal_cache.append([done])
        self.truncated_cache.append([truncated])
        self.success_cache.append([success])

        return observations, reward, done or truncated, {"success": success}

    def _get_observations(self) -> list[dict[str, Any]]:
        """Get current observations including coverage info."""
        obs: dict[str, Any] = {}

        # Add sensor observations if available
        if self._sensor_suite is not None:
            for sensor_uuid, sensor in self._sensor_suite.sensors.items():
                obs[sensor_uuid] = sensor.get_observation(self._env, self)

        # Add coverage-specific observations
        obs["coverage_ratio"] = np.array([self._coverage_ratio], dtype=np.float32)
        obs["num_visited_cells"] = np.array(
            [len(self._visited_cells)], dtype=np.float32
        )

        return [obs]

    def judge(self) -> dict[str, float]:
        """Return task metrics."""
        return {
            "coverage_ratio": self._coverage_ratio,
            "num_visited_cells": float(len(self._visited_cells)),
            "total_reachable_cells": float(self._total_reachable_cells),
            "episode_steps": float(self.episode_step_count),
        }

    @property
    def coverage_ratio(self) -> float:
        return self._coverage_ratio

    def close(self) -> None:
        pass
