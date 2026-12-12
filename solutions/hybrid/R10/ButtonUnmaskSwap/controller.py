"""ButtonUnmaskSwap controller: press both buttons, track every container from the moment it covers its cube,
then pick up the containers hiding the requested colours in order (put the first ones back down).
All geometry comes from depth + calibration at run time; constants are measured from the demonstrations (TOOLS.md)."""
import re
import numpy as np
import perc

HOME = np.array([-0.06, 0.0, 0.52])       # demo home TCP; wrist camera sees the whole table from here
PRESS_HOVER_Z = 0.25                         # higher than demo (0.15) so the wrist camera sees more of the table during presses
PRESS_Z = 0.018                              # demo commanded press depth (measured TCP reached 0.025)
PRESS_REACHED_Z = 0.032
HOVER_Z = 0.22                               # demo hover height above containers (0.20-0.22)
GRASP_Z = 0.062                              # demo grasp TCP height
PLACE_Z = 0.07                               # demo put-down height
LIFT_Z = 0.20
MAX_STEP = 0.012                             # m per control step (demo max ~0.014)
MAX_YAW_STEP = 0.06
STATIC_SPEED = 0.0012                        # m/step; demo containers settle at <0.6 mm/step
STATIC_STEPS = 15
OBSERVE_MAX_STEP = 330
# latest step to start each press descent: measured r03 press cycle = 16 steps to press, 37 per button, 12 between
# buttons; deadline step 179 (PUBLIC_RULES) -> 135 for button 2, 80 for button 1 (margin ~25 steps)
PRESS_START_DEADLINE = (80, 135)
SHADOW_MARGIN = 0.06
ALONE_DIST = 0.12
MAX_SAFE_WAIT = 120     # steps; worst case 6 waits = 720 extra steps (hard max_steps 1864, we finish ~620)                       # containers stopped by ~255 in the easy/medium demos


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        g = task_goal.lower()
        CW = r"(red|green|blue|yellow|purple|orange|black|white|pink|cyan|violet|magenta|brown|gr[ae]y)"
        cols = re.findall(r"hiding the " + CW + r" cube", g)
        if not cols:
            cols = re.findall(CW + r" (?:cube|block)", g)
        if not cols:
            cols = re.findall(CW, g)
        seen = []
        for x in cols:
            if x not in seen:
                seen.append(x)
        cols = seen
        self.colors = cols

    def start(self, video: dict) -> None:
        self.first = {}
        for k, v in video.items():
            v = np.asarray(v)
            if k.endswith("intrinsic"):
                self.first[k] = v[-1] if v.ndim == 3 else v
            else:
                self.first[k] = v[-1]
        e = np.asarray(self.first["eef_state"], float)
        self.cmd = np.array(e[:3]); self.yaw = float(e[5]) if abs(e[5]) < 3 else 0.0
        self.grip = 1.0
        self.buttons, objs = perc.find_buttons(self.first)
        if len(self.buttons) < 2:
            objs2 = perc.low_objects(self.first, "front")
            big = sorted([o for o in objs2 if o["n"] > 150 and o["zmax"] < 0.045], key=lambda o: -o["n"])
            self.buttons = [o["xy"] for o in big[:2]]
            objs = objs + objs2
        self.cubes = perc.cube_colors(objs, self.colors)
        self.n_cubes = len([o for o in objs if 25 <= o["n"] <= 150 and o["zmax"] < 0.045])
        # press the button nearer to home first
        self.buttons = sorted(self.buttons, key=lambda b: np.hypot(*(np.asarray(b) - HOME[:2])))
        self.tr = perc.Tracker()
        self.tid = {}
        self.phase = "press"; self.sub = 0; self.cnt = 0; self.bi = 0
        self.static_cnt = 0; self.ti = 0
        self.frozen = set(); self.held = None
        self.grasp_xy = None; self.grasp_yaw = None; self.local = None
        self.info = {}
        self.attempts = 0
        self.wait = 0

    # ---------------------------------------------------------------- helpers
    def _move(self, target, yaw=None, step=MAX_STEP):
        d = np.asarray(target, float) - self.cmd
        n = np.linalg.norm(d)
        if n > step:
            d *= step / n
        self.cmd = self.cmd + d
        if yaw is not None:
            dy = _wrap(yaw - self.yaw)
            self.yaw = self.yaw + float(np.clip(dy, -MAX_YAW_STEP, MAX_YAW_STEP))
        return np.linalg.norm(np.asarray(target, float) - self.cmd) < 1e-3

    def _out(self):
        return [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]), float(np.pi), 0.0, float(_wrap(self.yaw)), float(self.grip)]

    def _track(self, frame):
        dets = perc.detect_containers(frame)
        yaws = perc.det_yaws(dets)
        if not self.tr.tracks:
            step = int(frame.get("control_step", 0))
            if len(dets) >= max(3, self.n_cubes) or (len(dets) >= 3 and step >= 18):
                self.tr.init(dets)
                for c in self.colors:
                    if c in self.cubes:
                        P = np.array([x["p"] for x in self.tr.tracks])
                        i = int(np.argmin(np.hypot(*(P - self.cubes[c][0]).T)))
                        self.tid[c] = self.tr.tracks[i]["id"]
            return
        old = {x["id"]: x["p"].copy() for x in self.tr.tracks}
        self.tr.step(dets, frozen=self.frozen, free=perc.LAST_FREE, yaws=yaws)
        tids = [self.tid[c] for c in self.colors if c in self.tid]
        sp = [np.hypot(*(x["p"] - old[x["id"]])) for x in self.tr.tracks if x["miss"] == 0 and x["id"] not in self.frozen]
        self.speed = float(np.median(sp)) if sp else 1.0
        self.static_cnt = self.static_cnt + 1 if self.speed < STATIC_SPEED else 0

    def _safe_to_press(self):
        return self._safe(self.colors)

    def _safe(self, cols):
        """True when no remaining target can get lost ambiguously while the arm is low (wrist overview gone):
        every target is tracked and is >= SHADOW_MARGIN from the front camera's large unseen region or has no other
        container within ALONE_DIST; trivially true when the containers have stopped moving."""
        if not self.tr.tracks:
            return False
        if getattr(self, "speed", 1.0) < STATIC_SPEED and self.static_cnt >= STATIC_STEPS:
            return True
        for col in cols:
            if col not in self.tid:
                continue
            t = self.tr.get(self.tid[col])
            if t["miss"] > 0:
                return False
            if perc.dist_to_unseen(t["p"]) >= SHADOW_MARGIN:
                continue
            # near/inside the shadow: still safe if no other container is close (re-acquisition is then unambiguous)
            others = [np.hypot(*(o["p"] - t["p"])) for o in self.tr.tracks if o["id"] != t["id"]]
            if others and min(others) < ALONE_DIST:
                return False
        return True

    def _target(self):
        c = self.colors[self.ti]
        if c not in self.tid:
            return None
        return self.tr.get(self.tid[c])

    def _local_target(self, frame, xy):
        """Top-face centre of the container nearest xy, from the wrist camera only (fingers masked): mean-shift on
        top-face points (z 0.066-0.082) so a touching neighbour does not bias it. Returns xy or None."""
        W = perc.world_points(frame["wrist_depth_mm"], frame["wrist_intrinsic"], frame["wrist_extrinsic"])
        with np.errstate(invalid="ignore"):
            m = ~((np.asarray(frame["wrist_depth_mm"]) < 85) & perc.FINGER_ROWS) & (W[..., 2] > 0.066) & (W[..., 2] < 0.082) & \
                (np.hypot(W[..., 0] - xy[0], W[..., 1] - xy[1]) < 0.06)
        P = W[m][:, :2]
        c = np.asarray(xy, float)
        for _ in range(4):
            Q = P[np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.025]
            if len(Q) < 30:
                return None
            c = Q.mean(0)
        if np.hypot(*(c - xy)) > 0.04:
            return None
        return c

    # ---------------------------------------------------------------- main
    def act(self, frame):
        try:
            return self._act(frame)
        except Exception as ex:  # never let the harness hold a stale pose because of a bug
            self.info["act_err"] = str(ex)[:80]
            return self._out()

    def _act(self, frame):
        step = int(frame.get("control_step", 0))
        eef = np.asarray(frame["eef_state"], float)
        # keep command near the measured pose (no wind-up)
        if np.linalg.norm(self.cmd - eef[:3]) > 0.04:
            self.cmd = eef[:3] + (self.cmd - eef[:3]) * 0.04 / np.linalg.norm(self.cmd - eef[:3])
        try:
            self._track(frame)
        except Exception as ex:  # perception must never stop the controller
            self.info["track_err"] = str(ex)[:80]
        gw = float(np.mean(frame["gripper_state"]))
        ph = self.phase

        if ph == "press":
            if self.bi >= len(self.buttons):
                self.phase = "observe"; self.sub = 0
                return self._out()
            b = np.asarray(self.buttons[self.bi], float)
            if self.sub == 0:      # go above the button, close the gripper
                self.grip = -1.0
                if self._move([b[0], b[1], PRESS_HOVER_Z], 0.0, 0.015):
                    self.sub = 0.5; self.cnt = 0
            elif self.sub == 0.5:  # wait at hover for a moment when no target can slip into the pillar shadow unseen
                self.cnt += 1
                deadline = PRESS_START_DEADLINE[min(self.bi, 1)]
                if self._safe_to_press() or step >= deadline:
                    self.info["press_start_%d" % self.bi] = step
                    self.sub = 1; self.cnt = 0
            elif self.sub == 1:    # press down
                self._move([b[0], b[1], PRESS_Z], 0.0, 0.015); self.cnt += 1
                if eef[2] < PRESS_REACHED_Z or self.cnt > 40:
                    self.sub = 2; self.cnt = 0
            elif self.sub == 2:    # dwell
                self.cnt += 1
                if self.cnt >= 4:
                    self.sub = 3
            elif self.sub == 3:    # up
                if self._move([b[0], b[1], PRESS_HOVER_Z], 0.0, 0.015):
                    self.bi += 1; self.sub = 0
            return self._out()

        if ph == "observe":
            self.grip = 1.0
            self._move(HOME, 0.0, 0.015)
            if np.linalg.norm(eef[:3] - HOME) < 0.03:
                if self.static_cnt >= STATIC_STEPS or step >= OBSERVE_MAX_STEP:
                    self.phase = "hover"; self.cnt = 0
            return self._out()

        if self.ti >= len(self.colors):
            return self._out()
        tgt = self._target()
        if tgt is None:
            self.ti += 1
            return self._out()

        if ph == "hover":
            self.grip = 1.0
            p = tgt["p"] + tgt["v"] * 3
            close = np.hypot(*(eef[:2] - p)) < 0.03 and eef[2] > HOVER_Z - 0.04
            if close:
                yaw, cen, n = perc.top_yaw(frame, tgt["p"])
                if yaw is not None:
                    y = yaw if yaw < np.pi / 4 else yaw - np.pi / 2
                    self.grasp_yaw = y
            gy = self.grasp_yaw if self.grasp_yaw is not None else self.yaw
            self._move([p[0], p[1], HOVER_Z], gy if close else None, MAX_STEP)
            self.cnt += 1
            ready = close and np.hypot(*(eef[:2] - p)) < 0.012 and abs(_wrap(self.yaw - gy)) < 0.05 and self.cnt > 5
            if ready:
                self.wait += 1
                rest = [col for col in self.colors[self.ti + 1:]]
                if not (self._safe(rest) or self.wait > MAX_SAFE_WAIT):
                    ready = False
            if ready:
                self.info["wait_desc_%d" % self.ti] = self.wait; self.wait = 0
                self.phase = "descend"; self.frozen = {tgt["id"]}; self.local = p.copy(); self.cnt = 0
            return self._out()

        if ph == "descend":
            if eef[2] > 0.11:
                loc = self._local_target(frame, self.local)
                if loc is not None:
                    self.local = 0.5 * self.local + 0.5 * loc
            p = self.local + tgt["v"] * 2
            self._move([p[0], p[1], GRASP_Z], self.grasp_yaw, MAX_STEP)
            self.cnt += 1
            if eef[2] < GRASP_Z + 0.006 or self.cnt > 40:
                self.phase = "close"; self.cnt = 0
            return self._out()

        if ph == "close":
            self.grip = -1.0; self.cnt += 1
            if self.cnt >= 10:
                if gw < 0.004:   # closed on nothing -> retry
                    self.phase = "retry"; self.cnt = 0
                else:
                    self.phase = "lift"; self.cnt = 0; self.grasp_xy = eef[:2].copy(); self.held = tgt["id"]
            return self._out()

        if ph == "retry":
            self.grip = 1.0
            if self._move([self.cmd[0], self.cmd[1], HOVER_Z], None, MAX_STEP):
                self.frozen = set(); tgt["miss"] = 5; self.attempts += 1
                self.phase = "hover"; self.cnt = 0; self.grasp_yaw = None
            return self._out()

        if ph == "lift":
            self.grip = -1.0
            done = self._move([self.cmd[0], self.cmd[1], LIFT_Z], None, MAX_STEP)
            if done:
                self.cnt += 1
                if self.cnt >= 8 and self.ti < len(self.colors) - 1:
                    self.wait += 1
                    if self._safe(self.colors[self.ti + 1:]) or self.wait > MAX_SAFE_WAIT:
                        self.info["wait_place_%d" % self.ti] = self.wait; self.wait = 0
                        self.phase = "place"; self.cnt = 0
            return self._out()

        if ph == "place":
            self.grip = -1.0
            if self._move([self.grasp_xy[0], self.grasp_xy[1], PLACE_Z], None, MAX_STEP) or eef[2] < PLACE_Z + 0.008:
                self.phase = "release"; self.cnt = 0
            return self._out()

        if ph == "release":
            self.grip = 1.0; self.cnt += 1
            if self.cnt >= 8:
                self.phase = "rise"
            return self._out()

        if ph == "rise":
            self.grip = 1.0
            if self._move([self.cmd[0], self.cmd[1], HOVER_Z], None, MAX_STEP):
                t = self.tr.get(self.held)
                if t is not None:
                    t["p"] = self.grasp_xy.copy(); t["v"] = np.zeros(2); t["miss"] = 0
                self.frozen = set(); self.held = None
                self.ti += 1; self.phase = "hover"; self.cnt = 0; self.grasp_yaw = None
            return self._out()
        return self._out()

    def debug_state(self) -> dict:
        d = {"phase": self.phase, "ti": self.ti, "sub": self.sub, "colors": self.colors}
        try:
            for c in self.colors:
                if c in self.tid:
                    t = self.tr.get(self.tid[c]); d["trk_" + c] = [round(float(t["p"][0]), 3), round(float(t["p"][1]), 3), int(t["miss"])]
            d["ntracks"] = len(self.tr.tracks); d["speed"] = round(float(getattr(self, "speed", -1)), 4)
        except Exception:
            pass
        d.update(self.info)
        return d
