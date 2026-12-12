"""Controller for this task. See README.md (API, inputs, rules)."""
import numpy as np


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal

    def start(self, video: dict) -> None:
        """video: conditioning-video frames stacked on axis 0 (the last entry is the first execution frame)."""
        self.home = np.asarray(video["eef_state"][-1], float)

    def act(self, frame: dict):
        """Return [x, y, z, roll, pitch, yaw, gripper] (ee_pose target, metres / radians; gripper -1 closed, +1 open)."""
        return list(self.home[:6]) + [1.0]

    def debug_state(self) -> dict:
        return {}
