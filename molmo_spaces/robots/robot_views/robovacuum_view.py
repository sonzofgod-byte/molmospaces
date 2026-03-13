"""Robot view for the robovacuum differential-drive robot."""

import mujoco
import numpy as np
from mujoco import MjData

from molmo_spaces.robots.robot_views.abstract import (
    FreeJointRobotBaseGroup,
    MoveGroup,
    RobotBaseGroup,
    RobotView,
)


class RobovacuumWheelGroup(MoveGroup):
    """Move group for the robovacuum's two driven wheels."""

    def __init__(
        self,
        mj_data: MjData,
        joint_ids: list[int],
        actuator_ids: list[int],
        root_body_id: int,
        robot_base_group: RobotBaseGroup,
    ) -> None:
        super().__init__(mj_data, joint_ids, actuator_ids, root_body_id, robot_base_group)

    @property
    def leaf_frame_to_world(self) -> np.ndarray:
        return self._robot_base_group.pose

    @property
    def root_frame_to_world(self) -> np.ndarray:
        return self._robot_base_group.pose

    def get_jacobian(self) -> np.ndarray:
        return np.zeros((6, self.mj_model.nv))


class RobovacuumBaseGroup(FreeJointRobotBaseGroup):
    """Base group for the robovacuum using a free joint."""

    def __init__(self, mj_data: MjData, base_joint_id: int) -> None:
        super().__init__(mj_data, base_joint_id, joint_ids=[], actuator_ids=[], floating=False)


class RobovacuumRobotView(RobotView):
    """Robot view for the robovacuum robot.

    Move groups:
        - "base": FreeJoint base (position/orientation of the robot)
        - "wheels": Two driven wheels (left + right)
    """

    def __init__(self, mj_data: MjData, namespace: str = "robot_0/") -> None:
        self._namespace = namespace

        model = mj_data.model

        # Find base free joint
        base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{namespace}base")
        base_joint_id = None
        for jid in range(model.njnt):
            if (
                model.jnt_bodyid[jid] == base_body_id
                and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
            ):
                base_joint_id = jid
                break

        if base_joint_id is None:
            raise ValueError(f"Could not find free joint for body '{namespace}base'")

        base_group = RobovacuumBaseGroup(mj_data, base_joint_id)

        # Find wheel joints and actuators
        left_wheel_jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{namespace}left_wheel_joint"
        )
        right_wheel_jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{namespace}right_wheel_joint"
        )

        left_motor_aid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{namespace}left_wheel_motor"
        )
        right_motor_aid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{namespace}right_wheel_motor"
        )

        wheel_group = RobovacuumWheelGroup(
            mj_data,
            joint_ids=[left_wheel_jid, right_wheel_jid],
            actuator_ids=[left_motor_aid, right_motor_aid],
            root_body_id=base_body_id,
            robot_base_group=base_group,
        )

        self._base_group = base_group

        move_groups = {
            "base": base_group,
            "wheels": wheel_group,
        }

        super().__init__(mj_data, move_groups)

    @property
    def name(self) -> str:
        return "robovacuum"

    @property
    def base(self) -> RobotBaseGroup:
        return self._base_group
