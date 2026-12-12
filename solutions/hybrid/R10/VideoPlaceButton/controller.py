"""VideoPlaceButton controller.

start(): analyse the conditioning video (vpb.analyse_video2): find the target slots, the shell-game swaps
(slots emptied together), the button press and the cube placements from the robot's own state; take the first
placement of the named cube on a target after the press and follow that target's identity through the later swaps.
act(): scripted pick (named cube located by colour + depth in the front camera) and place on that target.
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vpb  # noqa: E402

HOVER_Z = 0.15        # demos: transit height 0.145-0.152
GRASP_Z = 0.018       # demos: TCP z at close 0.015-0.022
PLACE_Z = 0.022       # demos: TCP z at release 0.015-0.021 (slightly higher = gentle drop)
CUBE_X_BIAS = 0.010   # front-camera top-face centre minus expert grasp x (0.008-0.011 over 3 demos)
WRIST_X_BIAS = 0.006  # wrist-camera top-face centre minus expert grasp x (0.005-0.006, 3 demos, hover height)
HOLD_MIN_W = 0.015    # summed finger width: 0.037 holding a cube, ~0.000 closed on nothing (demos)
STEP_XY = 0.012       # demos: p90 commanded step 0.011-0.016 m
STEP_Z = 0.010


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, task_goal: str):
        self.goal = task_goal
        self.color = vpb.goal_color(task_goal)
        self.info = {}
        self.target_xy = None
        self.cube = None
        self.cube_yaw = 0.0
        self.phase = "locate"
        self.ph_steps = 0
        self.err = None
        self.last_cmd = None
        self.settle = 0
        self.retries = 0
        self.hue = None

    # ------------------------------------------------------------------ video
    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.roll = float(self.home[3])
        self.cmd = self.home[:3].copy()
        self.yaw = float(self.home[5])
        try:
            self.info = vpb.analyse_video2(video, self.goal)
            self.hue = self.info.get("hue")
            if self.info.get("target_xy") is not None:
                self.target_xy = np.asarray(self.info["target_xy"], float)
        except Exception:
            self.err = traceback.format_exc()[-400:]
            print(self.err, file=sys.stderr)
        # fallback: last-frame slots, choose none yet (decided in act if still None)
        self.K = vpb._K(video)
        self.slots = np.asarray(self.info.get("slots") or [], float).reshape(-1, 2)
        self.slot0 = self.info.get("final_slot")
        self.x_dets, self.x_S, self.x_t = [], [], []
        self.x_swaps = []

    # ------------------------------------------------------------------ helpers
    def _locate_cube(self, frame, cams=("front",)):
        for cam in cams:
            K, E, dep = frame[cam + "_intrinsic"], frame[cam + "_extrinsic"], frame[cam + "_depth_mm"]
            pw = vpb.pix_to_world(dep, K, E)
            bl = vpb.cube_blobs(frame[cam + "_rgb"], dep, K, E, pw=pw)
            b = vpb.pick_named(bl, self.color, max_d=60 if self.hue is None else 35, hue=self.hue)
            if b is None:
                continue
            yaw = vpb.cube_yaw(b, pw)
            return np.array([b[0] - (CUBE_X_BIAS if cam == "front" else WRIST_X_BIAS), b[1]]), yaw
        return None, None

    def _set_cube(self, c, yaw):
        self.cube = c
        if yaw is not None:
            # choose the gripper yaw equivalent (mod pi/2) closest to the current one
            k = np.round((self.yaw - yaw) / (np.pi / 2))
            self.cube_yaw = float(yaw + k * np.pi / 2)

    def _holding(self, frame):
        return float(np.sum(frame["gripper_state"])) > HOLD_MIN_W

    def _toward(self, goal_xyz, cur):
        d = np.asarray(goal_xyz, float) - self.cmd
        dxy = d[:2]; n = np.linalg.norm(dxy)
        if n > STEP_XY:
            dxy = dxy / n * STEP_XY
        dz = float(np.clip(d[2], -STEP_Z, STEP_Z))
        self.cmd = self.cmd + np.array([dxy[0], dxy[1], dz])
        if np.linalg.norm(np.asarray(goal_xyz) - self.cmd) < 1e-4:
            self.settle += 1
        else:
            self.settle = 0
        # reached: measured TCP within 6 mm, or the command has been there for 25 steps (IK steady-state error)
        return self.settle > 0 and (np.linalg.norm(np.asarray(goal_xyz) - cur[:3]) < 0.006 or self.settle > 25)

    def _yaw_toward(self, target):
        d = _wrap(target - self.yaw)
        self.yaw = self.yaw + float(np.clip(d, -0.05, 0.05))

    def _out(self, g):
        a = [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]), self.roll, 0.0, float(_wrap(self.yaw)), float(g)]
        self.last_cmd = a
        return a

    def _set(self, ph):
        self.phase = ph; self.ph_steps = 0; self.settle = 0

    # ------------------------------------------------------------------ control
    def act(self, frame: dict):
        try:
            return self._act(frame)
        except Exception:
            self.err = traceback.format_exc()[-400:]
            print(self.err, file=sys.stderr)
            return self.last_cmd if self.last_cmd is not None else list(self.home[:6]) + [1.0]

    def _watch(self, frame):
        """Keep watching the targets during execution (in case they keep swapping)."""
        if len(self.slots) < 2:
            return False
        K, E = frame["front_intrinsic"], frame["front_extrinsic"]
        pw = vpb.pix_to_world(frame["front_depth_mm"], K, E)
        d = vpb.detect_targets(frame["front_rgb"], frame["front_depth_mm"], K, E, pw=pw)
        st = vpb.slot_states(d, frame["front_depth_mm"], K, E, self.slots)
        self.x_dets.append(d); self.x_S.append(st); self.x_t.append(float(len(self.x_t)))
        if len(self.x_t) % 4 == 0 and self.slot0 is not None and len(self.x_t) >= 20:
            ev = vpb.swap_events_occ(self.x_dets, np.array(self.x_S), np.array(self.x_t), self.slots)
            self.x_swaps = ev
            s = vpb.apply_swaps(int(self.slot0), ev, -1e9)
            self.target_xy = self.slots[s].copy()
        # a target in transit = some slot visibly empty right now
        return bool((st == 0).any())

    def _act(self, frame):
        cur = np.asarray(frame["eef_state"], float)
        self.ph_steps += 1
        ph = self.phase
        transit = False
        if ph not in ("release", "retreat"):
            try:
                transit = self._watch(frame)
            except Exception:
                self.err = traceback.format_exc()[-300:]
        self.transit = transit
        if ph == "relocate":   # missed / dropped: open, go up, look again (front, then wrist camera)
            self._toward([self.cmd[0], self.cmd[1], 0.25], cur)
            if self.ph_steps > 6:
                c, yaw = self._locate_cube(frame, ("front", "wrist"))
                if c is not None:
                    self._set_cube(c, yaw); self._set("to_cube")
                elif self.ph_steps > 40:
                    self._set("to_cube")
            return self._out(1.0)
        if ph == "locate":
            c, yaw = self._locate_cube(frame)
            if c is not None:
                self._set_cube(c, yaw)
                if self.target_xy is None:
                    self._fallback_target()
                self._set("to_cube")
            elif self.ph_steps > 20:
                self.cube = self.home[:2].copy(); self._set("to_cube")
            return self._out(1.0)
        if ph == "to_cube":
            if self.ph_steps % 5 == 0 and self.cmd[2] > 0.2:   # refresh while the arm is still high
                c, _ = self._locate_cube(frame)
                if c is not None and np.linalg.norm(c - self.cube) < 0.05:
                    self.cube = c
            self._yaw_toward(self.cube_yaw)
            done = self._toward([self.cube[0], self.cube[1], HOVER_Z], cur)
            if done and abs(_wrap(self.cube_yaw - self.yaw)) < 0.06:
                self._set("descend")
            return self._out(1.0)
        if ph == "descend":
            done = self._toward([self.cube[0], self.cube[1], GRASP_Z], cur)
            if done or (self.ph_steps > 40 and abs(cur[2] - GRASP_Z) < 0.01):
                self._set("close")
            return self._out(1.0)
        if ph == "close":
            if self.ph_steps >= 12:
                self._set("lift")
            return self._out(-1.0)
        if ph in ("lift", "to_target", "lower") and self.ph_steps > 6 and not self._holding(frame) \
                and self.retries < 3 and not (ph == "lower" and cur[2] < PLACE_Z + 0.02):
            self.retries += 1          # nothing between the fingers: the grasp missed or the cube fell
            self._set("relocate")
            return self._out(1.0)
        if ph == "lift":
            done = self._toward([self.cube[0], self.cube[1], HOVER_Z], cur)
            if done or (self.ph_steps > 30 and cur[2] > HOVER_Z - 0.01):
                self._set("to_target")
            return self._out(-1.0)
        if ph == "to_target":
            done = self._toward([self.target_xy[0], self.target_xy[1], HOVER_Z], cur)
            if (done or (self.ph_steps > 80 and np.linalg.norm(cur[:2] - self.target_xy) < 0.01)) and \
                    (not transit or self.ph_steps > 150):
                self._set("lower")
            return self._out(-1.0)
        if ph == "lower":
            if np.linalg.norm(self.target_xy - self.cmd[:2]) > 0.02:   # target re-identified -> go back up
                self._set("to_target")
                return self._out(-1.0)
            done = self._toward([self.target_xy[0], self.target_xy[1], PLACE_Z], cur)
            if done or (self.ph_steps > 40 and abs(cur[2] - PLACE_Z) < 0.01):
                self._set("release")
            return self._out(-1.0)
        if ph == "release":
            if self.ph_steps >= 10:
                self._set("retreat")
            return self._out(1.0)
        # retreat and hold
        self._toward([self.target_xy[0], self.target_xy[1], HOVER_Z], cur)
        return self._out(1.0)

    def _fallback_target(self):
        """No usable memory: place on the target slot nearest to the cube's start (better than nothing)."""
        slots = np.asarray(self.info.get("slots") or [], float)
        if len(slots):
            self.target_xy = slots[np.argmin(np.linalg.norm(slots - self.cube, axis=1))]
        else:
            self.target_xy = self.cube.copy()
        self.info["fallback_target"] = True

    def debug_state(self) -> dict:
        return {"phase": self.phase, "color": self.color,
                "target": None if self.target_xy is None else [round(float(x), 3) for x in self.target_xy],
                "cube": None if self.cube is None else [round(float(x), 3) for x in self.cube],
                "final_slot": self.info.get("final_slot"), "place_checks": self.info.get("place_checks"),
                "t_press": self.info.get("t_press"), "retries": self.retries, "hue": self.hue, "nswaps": len(self.info.get("swaps", [])),
                "x_swaps": [[int(e[0]), int(e[2]), int(e[3])] for e in self.x_swaps], "transit": getattr(self, "transit", None),
                "err": self.err}
