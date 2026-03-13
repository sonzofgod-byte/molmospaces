"""Sensors for the robovacuum robot.

Provides bumper, cliff, LIDAR, and odometry sensors that read from MuJoCo
simulation state. All sensors follow the Sensor interface from abstract_sensors.py.
"""

from typing import Any

import gymnasium.spaces as gyms
import mujoco
import numpy as np

from molmo_spaces.env.abstract_sensors import Sensor


class BumperSensor(Sensor):
    """Binary contact sensor detecting collisions with the robot's bumper geometry.

    Returns 1.0 if any contact involves the bumper geom, 0.0 otherwise.
    """

    def __init__(self, bumper_geom_name: str = "bumper", namespace: str = "robot_0/") -> None:
        self._bumper_geom_name = f"{namespace}{bumper_geom_name}"
        super().__init__(
            uuid="bumper",
            observation_space=gyms.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
        )

    def get_observation(self, env, task, *args: Any, **kwargs: Any) -> np.ndarray:
        model = env.mj_model
        data = env.mj_data

        bumper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, self._bumper_geom_name)
        if bumper_id == -1:
            return np.array([0.0], dtype=np.float32)

        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.geom1 == bumper_id or contact.geom2 == bumper_id:
                return np.array([1.0], dtype=np.float32)

        return np.array([0.0], dtype=np.float32)


class CliffSensor(Sensor):
    """Downward-facing rangefinder sensors for cliff/edge detection.

    Uses MuJoCo's mj_ray to cast rays downward from cliff sensor sites.
    Returns the distance to the ground for each sensor. A large distance
    (or -1 for no hit) indicates a cliff/drop-off.

    Default sites: cliff_front_left, cliff_front_right, cliff_rear_left, cliff_rear_right.
    """

    def __init__(
        self,
        site_names: list[str] | None = None,
        namespace: str = "robot_0/",
        max_range: float = 0.2,
    ) -> None:
        if site_names is None:
            site_names = [
                "cliff_front_left",
                "cliff_front_right",
                "cliff_rear_left",
                "cliff_rear_right",
            ]
        self._site_names = [f"{namespace}{name}" for name in site_names]
        self._max_range = max_range
        self._n_sensors = len(site_names)

        super().__init__(
            uuid="cliff",
            observation_space=gyms.Box(
                low=0.0, high=max_range, shape=(self._n_sensors,), dtype=np.float32
            ),
        )

    def get_observation(self, env, task, *args: Any, **kwargs: Any) -> np.ndarray:
        model = env.mj_model
        data = env.mj_data

        distances = np.full(self._n_sensors, self._max_range, dtype=np.float32)
        # Downward direction in world frame
        ray_dir = np.array([0.0, 0.0, -1.0])

        for i, site_name in enumerate(self._site_names):
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id == -1:
                continue
            ray_origin = data.site_xpos[site_id].copy()
            geomid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(
                model, data, ray_origin, ray_dir, None, 1, -1, geomid
            )
            if dist >= 0:
                distances[i] = min(float(dist), self._max_range)

        return distances


class LIDARSensor(Sensor):
    """Horizontal planar LIDAR sensor using MuJoCo raycasting.

    Casts rays from LIDAR sites placed around the robot body in a horizontal sweep.
    Returns distances to nearest obstacles for each beam.
    """

    def __init__(
        self,
        n_beams: int = 16,
        namespace: str = "robot_0/",
        max_range: float = 5.0,
    ) -> None:
        self._n_beams = n_beams
        self._namespace = namespace
        self._max_range = max_range
        # Beam angles evenly distributed around 360 degrees
        self._beam_angles = np.linspace(0, 2 * np.pi, n_beams, endpoint=False)

        super().__init__(
            uuid="lidar",
            observation_space=gyms.Box(
                low=0.0, high=max_range, shape=(n_beams,), dtype=np.float32
            ),
        )

    def get_observation(self, env, task, *args: Any, **kwargs: Any) -> np.ndarray:
        model = env.mj_model
        data = env.mj_data

        distances = np.full(self._n_beams, self._max_range, dtype=np.float32)

        for i in range(self._n_beams):
            site_name = f"{self._namespace}lidar_{i}"
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id == -1:
                continue

            ray_origin = data.site_xpos[site_id].copy()
            # Ray direction: outward from center in the horizontal plane,
            # computed from the site's orientation in world frame
            angle = self._beam_angles[i]
            # Get robot base orientation to transform ray to world frame
            base_body_name = f"{self._namespace}base"
            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
            if base_id == -1:
                continue
            # Get robot yaw from base body rotation matrix
            rot_mat = data.xmat[base_id].reshape(3, 3)
            # Forward direction in robot frame rotated by beam angle
            local_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
            world_dir = rot_mat @ local_dir

            geomid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(
                model, data, ray_origin, world_dir, None, 1, -1, geomid
            )
            if dist >= 0:
                distances[i] = min(float(dist), self._max_range)

        return distances


class OdometrySensor(Sensor):
    """Wheel encoder-derived odometry sensor.

    Returns [x, y, theta, linear_vel, angular_vel] estimated from wheel rotations.
    This uses the MuJoCo sensor data for wheel joint positions and velocities.
    """

    def __init__(
        self,
        wheel_base: float = 0.28,
        wheel_radius: float = 0.03,
        namespace: str = "robot_0/",
    ) -> None:
        self._wheel_base = wheel_base
        self._wheel_radius = wheel_radius
        self._namespace = namespace
        self._x = 0.0
        self._y = 0.0
        self._theta = 0.0
        self._prev_left_pos = 0.0
        self._prev_right_pos = 0.0
        self._initialized = False

        super().__init__(
            uuid="odometry",
            observation_space=gyms.Box(
                low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
            ),
        )

    def get_observation(self, env, task, *args: Any, **kwargs: Any) -> np.ndarray:
        model = env.mj_model
        data = env.mj_data

        # Read wheel positions from MuJoCo sensors
        left_vel_sid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, f"{self._namespace}left_wheel_vel"
        )
        right_vel_sid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, f"{self._namespace}right_wheel_vel"
        )
        left_pos_sid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, f"{self._namespace}left_wheel_pos"
        )
        right_pos_sid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, f"{self._namespace}right_wheel_pos"
        )

        if any(sid == -1 for sid in [left_vel_sid, right_vel_sid, left_pos_sid, right_pos_sid]):
            return np.zeros(5, dtype=np.float32)

        left_pos = float(data.sensordata[model.sensor_adr[left_pos_sid]])
        right_pos = float(data.sensordata[model.sensor_adr[right_pos_sid]])
        left_vel = float(data.sensordata[model.sensor_adr[left_vel_sid]])
        right_vel = float(data.sensordata[model.sensor_adr[right_vel_sid]])

        if not self._initialized:
            self._prev_left_pos = left_pos
            self._prev_right_pos = right_pos
            self._initialized = True

        # Compute incremental wheel displacements
        dl = (left_pos - self._prev_left_pos) * self._wheel_radius
        dr = (right_pos - self._prev_right_pos) * self._wheel_radius
        self._prev_left_pos = left_pos
        self._prev_right_pos = right_pos

        # Differential drive odometry update
        ds = (dl + dr) / 2.0
        dtheta = (dr - dl) / self._wheel_base
        self._theta += dtheta
        self._x += ds * np.cos(self._theta)
        self._y += ds * np.sin(self._theta)

        # Compute velocities from wheel velocities
        v_linear = (left_vel + right_vel) * self._wheel_radius / 2.0
        v_angular = (right_vel - left_vel) * self._wheel_radius / self._wheel_base

        return np.array(
            [self._x, self._y, self._theta, v_linear, v_angular], dtype=np.float32
        )

    def reset(self) -> None:
        self._x = 0.0
        self._y = 0.0
        self._theta = 0.0
        self._prev_left_pos = 0.0
        self._prev_right_pos = 0.0
        self._initialized = False
