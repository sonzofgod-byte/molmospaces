"""Data generation configs for robovacuum tasks.

Provides configs for:
- Floor coverage task (robovacuum cleaning simulation)
- Obstacle navigation task (navigate between rooms)
"""

from pathlib import Path

from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.configs.camera_configs import MjcfCameraConfig
from molmo_spaces.configs.policy_configs import BasePolicyConfig
from molmo_spaces.configs.robot_configs import BaseRobotConfig, RobovacuumRobotConfig
from molmo_spaces.configs.task_sampler_configs import BaseMujocoTaskSamplerConfig
from molmo_spaces.data_generation.config_registry import register_config
from molmo_spaces.molmo_spaces_constants import ASSETS_DIR


class RobovacuumFloorLevelCameraConfig(MjcfCameraConfig):
    """Camera config for floor-level views from the robovacuum."""

    camera_names: list[str] = ["front_camera"]
    height: int = 480
    width: int = 480


@register_config("RobovacuumCoverageConfig")
class RobovacuumCoverageConfig(MlSpacesExpConfig):
    """Config for robovacuum floor coverage data generation."""

    num_envs: int = 1
    num_workers: int = 1
    task_type: str = "floor_coverage"
    use_passive_viewer: bool = False
    viewer_cam_dict: dict = {}
    policy_dt_ms: float = 100.0  # 10 Hz policy
    ctrl_dt_ms: float = 50.0  # 20 Hz control
    sim_dt_ms: float = 2.0  # 500 Hz physics
    task_horizon: int = 2000  # ~200 seconds per episode
    seed: int | None = 42

    scene_dataset: str = "ithor"
    output_dir: Path = ASSETS_DIR / "experiment_output" / "datagen" / "robovacuum_coverage_v1"
    wandb_project: str = "molmo-spaces-robovacuum"

    robot_config: BaseRobotConfig = RobovacuumRobotConfig()
    camera_config: RobovacuumFloorLevelCameraConfig = RobovacuumFloorLevelCameraConfig()
    policy_config: BasePolicyConfig = BasePolicyConfig()
    task_sampler_config: BaseMujocoTaskSamplerConfig = BaseMujocoTaskSamplerConfig(
        house_inds=list(range(10)),
    )
    task_config: dict = {}  # Task-specific config (grid_resolution, coverage_threshold, etc.)

    @property
    def tag(self) -> str:
        return "robovacuum_coverage_datagen"


@register_config("RobovacuumNavConfig")
class RobovacuumNavConfig(MlSpacesExpConfig):
    """Config for robovacuum obstacle navigation data generation."""

    num_envs: int = 1
    num_workers: int = 1
    task_type: str = "obstacle_nav"
    use_passive_viewer: bool = False
    viewer_cam_dict: dict = {}
    policy_dt_ms: float = 100.0
    ctrl_dt_ms: float = 50.0
    sim_dt_ms: float = 2.0
    task_horizon: int = 1000  # ~100 seconds per episode
    seed: int | None = 42

    scene_dataset: str = "ithor"
    output_dir: Path = ASSETS_DIR / "experiment_output" / "datagen" / "robovacuum_nav_v1"
    wandb_project: str = "molmo-spaces-robovacuum"

    robot_config: BaseRobotConfig = RobovacuumRobotConfig()
    camera_config: RobovacuumFloorLevelCameraConfig = RobovacuumFloorLevelCameraConfig()
    policy_config: BasePolicyConfig = BasePolicyConfig()
    task_sampler_config: BaseMujocoTaskSamplerConfig = BaseMujocoTaskSamplerConfig(
        house_inds=list(range(10)),
    )
    task_config: dict = {}

    @property
    def tag(self) -> str:
        return "robovacuum_nav_datagen"
