"""VideoPlaceOrder controller. See NOTES.md.
start(): analyse the conditioning video -> which cube (colour word), its N-th placement target (gripper events +
         slot-swap tracking of the identical target discs) -> target xy in the current layout.
act():   scripted pick (top-down, yaw aligned to the cube) and place on that target."""
import traceback
import numpy as np

import vpo_plan as VP
import vpo_cube as VC
import vpo_swap as VS

ROLL, PITCH = np.pi, 0.0
Z_HOVER = 0.15          # expert transit height 0.145-0.153 m
Z_GRASP = 0.02          # expert grasp TCP height 0.019-0.021 m (= half the measured 0.040 m cube top height)
Z_PLACE = 0.03          # expert releases at 0.014-0.020; disc top measured at 0.008 -> keep cube bottom above it
DISC_TOP = 0.008        # measured disc top height (m)
CUBE_DX = -0.0075       # top-face centroid vs expert grasp x offset, measured -0.008/-0.007/-0.008 in demos 0/1/2
MAX_STEP = 0.012        # m per control step (expert max 0.016-0.019, median moving 0.005-0.007)
MAX_YAW_STEP = 0.06


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.plan = VP.VideoPlan(task_goal)
        self.err = None

    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        try:
            self.plan.analyse(video)
        except Exception:
            self.err = traceback.format_exc()[-400:]
            self.plan.target = None
            self.plan.cube_xy = None
        self.cmd = np.r_[self.home[:3], self.home[5]]   # x, y, z, yaw
        self.grip = 1.0
        self.phase = "init"
        self.wait = 0
        self.cube_xy = None
        self.cube_yaw = 0.0
        self.z_grasp, self.z_place = Z_GRASP, Z_PLACE
        self.target = self.plan.target
        self.retries = 0
        self.step_in_phase = 0
        # live slot tracking during execution (in case discs move after the video)
        self.slots = getattr(self.plan, "slots", None)
        self.goal_slot = self.plan.info.get("final_slot")
        self.exec_dets = []
        self.exec_swaps = []
        self.n_act = 0

    # ------------------------------------------------------------------ helpers
    def _locate_cube(self, frame):
        K = np.asarray(frame["front_intrinsic"], float)
        cs = VC.cubes(frame["front_rgb"], frame["front_depth_mm"], K, frame["front_extrinsic"])
        if not cs:
            return None
        ref = self.plan.cube_xy
        if ref is not None:
            dd = [np.linalg.norm(c["xy"] - ref) for c in cs]
            j = int(np.argmin(dd))
            if dd[j] < 0.08:
                return cs[j]
        if self.plan.colour is not None:
            sc = [VC.colour_score(c["rgb"], self.plan.colour) for c in cs]
            return cs[int(np.argmin(sc))]
        return cs[0]

    def _move_to(self, goal, frame, tol=0.006):
        """Advance the commanded pose toward goal (x,y,z,yaw); True when commanded==goal and measured close."""
        d = goal[:3] - self.cmd[:3]
        n = np.linalg.norm(d)
        if n > MAX_STEP:
            d = d / n * MAX_STEP
        self.cmd[:3] += d
        dy = (goal[3] - self.cmd[3] + np.pi) % (2 * np.pi) - np.pi
        self.cmd[3] += np.clip(dy, -MAX_YAW_STEP, MAX_YAW_STEP)
        meas = np.asarray(frame["eef_state"], float)[:3]
        at_cmd = np.linalg.norm(goal[:3] - self.cmd[:3]) < 1e-6 and abs(dy) < 1e-3
        return at_cmd and (np.linalg.norm(meas - goal[:3]) < tol or self.step_in_phase > 60)

    def _set(self, phase):
        self.phase = phase
        self.step_in_phase = 0
        self.wait = 0

    # ------------------------------------------------------------------ main
    def act(self, frame: dict):
        try:
            self._act(frame)
        except Exception:
            self.err = traceback.format_exc()[-400:]
        self.step_in_phase += 1
        return [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]), ROLL, PITCH, float(self.cmd[3]), float(self.grip)]

    def _live_track(self, frame):
        """Every 2nd step: detect discs, find swaps among execution frames, follow the goal disc."""
        if self.slots is None or self.goal_slot is None or len(self.slots) < 2:
            return
        if self.phase in ("release", "retreat", "hold"):
            return
        K = np.asarray(frame["front_intrinsic"], float)
        D = VS.detections(frame["front_depth_mm"], K, frame["front_extrinsic"])
        self.exec_dets.append(D)
        moving_here = any(self.goal_slot in (a, b) for a, b, e in VS.frame_pairs(D, self.slots)) if len(D) else False
        sw = VS.find_swaps(self.exec_dets, np.arange(len(self.exec_dets)), self.slots, max_gap=12, min_frames=2, margin=2)
        if len(sw) != len(self.exec_swaps):
            self.exec_swaps = sw
            s = VS.propagate(self.plan.info["final_slot"], -1, sw)
            if s != self.goal_slot:
                self.goal_slot = s
                self.target = self.slots[s].copy()
                if self.phase == "place":
                    self._set("to_target")
        if moving_here and self.phase == "place":
            self._set("to_target")        # target disc is moving: go back up and wait over it

    def _act(self, frame):
        w = float(np.mean(frame["gripper_state"]))
        self.n_act += 1
        if self.n_act % 2 == 1:
            try:
                self._live_track(frame)
            except Exception:
                self.err = traceback.format_exc()[-400:]
        if self.phase == "init":
            c = self._locate_cube(frame)
            if c is not None:
                self.cube_xy = c["xy"] + np.array([CUBE_DX, 0.0])
                self.cube_yaw = c["yaw"]
                h = float(c.get("top", 0.04))
                if 0.02 < h < 0.09:     # height-adaptive: grasp at half height, place with 2 mm clearance
                    self.z_grasp = float(np.clip(h / 2, 0.012, 0.045))
                    self.z_place = DISC_TOP + h / 2 + 0.002
            elif self.plan.cube_xy is not None:
                self.cube_xy = self.plan.cube_xy + np.array([CUBE_DX, 0.0])
            if self.target is None or self.cube_xy is None:
                self._set("hold")
                return
            self._set("to_cube")
        if self.phase == "to_cube":
            if self._move_to(np.r_[self.cube_xy, Z_HOVER, self.cube_yaw], frame):
                self._set("descend")
        elif self.phase == "descend":
            if self._move_to(np.r_[self.cube_xy, self.z_grasp, self.cube_yaw], frame, tol=0.004):
                self._set("close")
        elif self.phase == "close":
            self.grip = -1.0
            self.wait += 1
            if self.wait >= 10:
                self._set("lift")
        elif self.phase == "lift":
            if self._move_to(np.r_[self.cube_xy, Z_HOVER, self.cube_yaw], frame):
                if w < 0.005 and self.retries < 2:      # closed on nothing (measured holding width 0.018)
                    self.retries += 1
                    self.grip = 1.0
                    self._set("relocate")
                else:
                    self._set("to_target")
        elif self.phase == "relocate":
            self.grip = 1.0
            if self._move_to(np.r_[self.home[:2], 0.35, 0.0], frame, tol=0.02):
                c = self._locate_cube(frame)
                if c is not None:
                    self.cube_xy = c["xy"] + np.array([CUBE_DX, 0.0])
                    self.cube_yaw = c["yaw"]
                self._set("to_cube")
        elif self.phase == "to_target":
            if self._move_to(np.r_[self.target, Z_HOVER, self.cube_yaw], frame):
                self._set("place")
        elif self.phase == "place":
            if self._move_to(np.r_[self.target, self.z_place, self.cube_yaw], frame, tol=0.005):
                self._set("release")
        elif self.phase == "release":
            self.grip = 1.0
            self.wait += 1
            if self.wait >= 12:
                self._set("retreat")
        elif self.phase == "retreat":
            self._move_to(np.r_[self.target, 0.12, self.cube_yaw], frame)
        elif self.phase == "hold":
            pass

    def debug_state(self) -> dict:
        d = {"phase": self.phase, "grip": self.grip,
             "cmd": [round(float(x), 4) for x in self.cmd],
             "target": None if self.target is None else [round(float(x), 4) for x in self.target],
             "cube": None if self.cube_xy is None else [round(float(x), 4) for x in self.cube_xy],
             "goal_slot": None if self.goal_slot is None else int(self.goal_slot), "n_exec_swaps": len(self.exec_swaps)}
        d.update({k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in self.plan.info.items()})
        if self.err:
            d["err"] = self.err
        return d
