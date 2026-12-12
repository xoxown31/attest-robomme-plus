"""PatternLock controller.

1. start(): read the conditioning video -> button lattice (front depth) + rod-tip track (eef_state + rod tip estimated
   from front depth) -> sequence of lattice cells where the tip stopped over a button (pattern.py).
2. act(): detect the live lattice (front depth, first frame), move down while the rod is in front-camera view and
   estimate the live rod tip in the tool frame (rod.py), then visit the same lattice cells in order with the rod tip
   TIP_ABOVE_BUTTON above each button top, stopping DWELL steps on each, moving in straight lines between them.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import pattern as PT
import rod as RD

HAND_RPY = np.array([np.pi, 0.0, 0.0])
R0 = Rot.from_euler("xyz", HAND_RPY).as_matrix()
STD_TIP = np.array([0.006, 0.001, -0.002])   # standard rod tip (tool frame), measured in all 3 demo videos
CAL_X = -0.05         # calibration pose near the front camera: there the image top edge is ~0.31 m high (r01: at x=-0.36
                      # the hand was out of view above z~0.12)
CAL_Z = 0.16          # TCP height for the rod-calibration pass
CAL_X2, CAL_Z2 = 0.06, 0.20   # fallback calibration viewpoint
V_FAST = 0.008        # m/step: free-space moves (expert descent ~0.007 m/step)
V_DRAW = 0.006        # m/step: moves at hover height between buttons (expert ~0.006 m/step)
DWELL = 9             # steps holding on a button once the tip is there (expert: red ~5 steps after arrival, leaves ~8-10)
ARRIVE_TOL = 0.003
MAX_WAIT = 60


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal

    def start(self, video: dict) -> None:
        self.pattern = []
        self.vinfo = {}
        try:
            seq, info = PT.video_pattern(video)
            self.pattern = [c for c, t in seq]
            self.vinfo = {"video_tip": np.round(info["tip"], 4).tolist(), "pattern": [list(c) for c in self.pattern]}
        except Exception as ex:  # keep running; act() will just hover
            self.vinfo = {"video_error": repr(ex)[:200]}
        self.phase = "init"
        self.cmd = None
        self.rod_sets = []
        self.tip = None
        self.tip_info = {}
        self.targets = []
        self.ti = 0
        self.wait = 0
        self.hold = 0
        self.budget = 0
        self.cal_steps = 0
        self.cal_alt = False
        self.lattice = None
        self.err = ""
        self.rot_cmd = Rot.from_matrix(R0)
        self.rot_goal = self.rot_cmd
        self.prev_rpy = HAND_RPY.copy()

    # ------------------------------------------------------------------ helpers
    def _step_to(self, goal, vmax):
        d = goal - self.cmd
        n = np.linalg.norm(d)
        if n > vmax:
            d = d * (vmax / n)
        self.cmd = self.cmd + d
        return n

    def _out(self):
        rpy = self.rot_cmd.as_euler("xyz")
        rpy = self.prev_rpy + (rpy - self.prev_rpy + np.pi) % (2 * np.pi) - np.pi   # keep angles continuous
        self.prev_rpy = rpy
        return [float(x) for x in self.cmd] + [float(v) for v in rpy] + [-1.0]

    def _turn_to_goal(self, vmax=0.015):
        """Rotate the commanded hand orientation toward rot_goal by at most vmax rad per step; returns remaining angle."""
        delta = self.rot_goal * self.rot_cmd.inv()
        ang = np.linalg.norm(delta.as_rotvec())
        if ang > vmax:
            delta = Rot.from_rotvec(delta.as_rotvec() * (vmax / ang))
        self.rot_cmd = delta * self.rot_cmd
        return ang

    def _setup_grid(self, frame):
        L, c, top = PT.find_grid([frame])
        self.lattice = L
        self.cells = {tuple(int(x) for x in L["idx"][j]): (c[j, :2], top[j]) for j in range(len(c))}
        self.grid_center = c[:, :2].mean(0)
        self.top_med = float(np.median(top))

    def _cell_xy_top(self, cell):
        if cell in self.cells:
            return self.cells[cell]
        L = self.lattice  # predicted from the lattice if that button was not detected
        return L["origin"] + cell[0] * L["a"] + cell[1] * L["b"], self.top_med

    def _make_targets(self):
        # Hand orientation that makes the rod vertical (what the expert does in every demo execution: its hand rotation
        # maps the rod axis to world -z within 0.5-1.1 deg of our pivot-model axis). r02: a vertical hand with the tilted
        # rod's end placed over the buttons activated nothing.
        self.R_hand = RD.hand_rotation_for_vertical_rod(self.tip, R0)
        self.rot_goal = Rot.from_matrix(self.R_hand)
        tip_w0 = self.R_hand @ self.tip
        self.targets = []
        for cell in self.pattern:
            xy, top = self._cell_xy_top(cell)
            tip_goal = np.array([xy[0], xy[1], top + PT.TIP_ABOVE_BUTTON])
            self.targets.append(tip_goal - tip_w0)

    def _next_segment(self, e):
        self.hold = 0
        self.wait = 0
        if self.ti < len(self.targets):
            self.budget = int(np.linalg.norm(self.targets[self.ti] - e[:3]) / V_DRAW) + MAX_WAIT

    # ------------------------------------------------------------------ main
    def act(self, frame: dict):
        e = np.asarray(frame["eef_state"], float)
        if self.cmd is None:
            self.cmd = e[:3].copy()
        try:
            return self._act(frame, e)
        except Exception as ex:
            self.err = repr(ex)[:200]
            return self._out()

    def _act(self, frame, e):
        if self.phase == "init":
            self._setup_grid(frame)
            self.cal_goal = np.array([CAL_X, self.grid_center[1], CAL_Z])
            self.phase = "calib"

        if self.phase == "calib":
            if e[2] < 0.35:
                q = RD.rod_points(frame)
                if len(q) >= 15:
                    self.rod_sets.append(q)
            self._step_to(self.cal_goal, V_FAST)
            at = np.linalg.norm(e[:3] - self.cal_goal) < 0.01
            if at:
                self.cal_steps += 1
                if len(self.rod_sets) < 15 and self.cal_steps > 8 and self.cal_goal[2] > 0.13:
                    self.cal_goal[2] -= 0.002   # rod not seen enough yet: creep down
                if len(self.rod_sets) < 15 and self.cal_steps > 30 and not self.cal_alt:
                    # rod still not seen enough: second viewpoint next to the camera (worked in r02/r03, image top ~0.31 m)
                    self.cal_alt = True
                    self.cal_steps = 0
                    self.cal_goal = np.array([CAL_X2, self.grid_center[1], CAL_Z2])
            if len(self.rod_sets) >= 15 or (at and self.cal_alt and self.cal_steps > 25):
                tip, info = RD.estimate_tip(self.rod_sets)
                self.tip_info = info
                self.tip = tip if tip is not None else STD_TIP.copy()
                self._make_targets()
                if not self.targets:
                    self.phase = "done"
                else:
                    t0 = self.targets[0]
                    self.pre = np.array([t0[0], t0[1], max(t0[2] + 0.06, min(self.cmd[2], CAL_Z))])
                    self.phase = "pre"
            return self._out()

        if self.phase == "pre":
            ang = self._turn_to_goal()
            if self._step_to(self.pre, V_FAST) < 1e-4 and ang < 1e-3 and np.linalg.norm(e[:3] - self.pre) < 0.01:
                self.phase = "goto"
                self._next_segment(e)
            return self._out()

        if self.phase == "goto":
            goal = self.targets[self.ti]
            self._step_to(goal, V_DRAW)
            self.wait += 1
            if np.linalg.norm(e[:3] - goal) < ARRIVE_TOL:
                self.hold += 1
            if self.hold >= DWELL or self.wait > self.budget:
                self.ti += 1
                if self.ti >= len(self.targets):
                    self.phase = "done"
                self._next_segment(e)
            return self._out()

        return self._out()   # done: hold the last pose

    def debug_state(self) -> dict:
        d = {"phase": self.phase, "ti": int(self.ti), "n": len(self.pattern), "rod_frames": len(self.rod_sets),
             "tip": None if self.tip is None else np.round(self.tip, 4).tolist(), "hold": int(self.hold)}
        if self.ti < len(self.pattern):
            d["cell"] = list(self.pattern[self.ti])
        if self.err:
            d["err"] = self.err
        if self.phase in ("init", "calib") or self.ti == 0:
            d.update(self.vinfo)
            d["tip_info"] = self.tip_info
        return d
