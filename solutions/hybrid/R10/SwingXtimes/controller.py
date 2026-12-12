"""SwingXtimes controller: pick the named cube, swing it between the two (possibly evading) targets N times, put it
down, press the button. Perception = classical depth-band segmentation of the front RGB-D camera (perception.py).
See NOTES.md for the evidence behind every number."""
import re
import numpy as np

import perception as PC

ROLL, PITCH = np.pi, 0.0
Z_HOVER = 0.15        # approach height above the cube (demos: 0.145-0.17)
Z_GRASP = 0.019       # TCP z at grasp (demos: 0.0186-0.0188)
Z_CARRY = 0.12        # lift height before moving
Z_SWING = 0.08        # swing height (demos: 0.075 and 0.100 both registered)
Z_RELEASE = 0.03      # put-down release height (demos 1, 2: 0.050; cube bottom then ~1 cm above table)
Z_PRESS_MIN = 0.012   # deepest press command (demos: success while commanded z ~0.03, measured ~0.042)
V_FREE = 0.012        # m/step (demo max ~0.016)
V_FINE = 0.006
VISIT_R = 0.012       # cube centre within this of target centre ...
VISIT_DWELL = 3       # ... for this many steps = visit
USE_RED = True
RED_R = 0.035         # or the target lights up red while the cube is this close (expert onsets: 0.018-0.035)

BANDS = [(0.0045, 0.0115), (0.002, 0.014), (0.002, 0.03)]   # target-top height bands: measured 8 mm, then wider
STRESS = False       # test-only: inject a red tint + noise into the RGB images (rollout r08)
FORCE_SAM = False    # test-only: skip the depth-band target detector, use the SAM3 fallback (rollout r09)
VISIT_DWELL_RED = 15  # once red onsets have confirmed >= 2 visits, a dwell without red must last this long
STILL_TOL = 0.006     # target counts as stationary if its last observations stay within this (m)
AVOID_R = 0.07        # carried cube keeps this xy clearance from targets it must not visit now
VISIT_R_LATE = 0.02   # after VISIT_SLOW steps on one visit, accept this radius (expert red onsets <= 0.035)
VISIT_SLOW = 150

NUM = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
       "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def parse_goal(s):
    s = s.lower()
    color = None
    words = list(PC.COLOR_HUE) + list(PC.ACHROMATIC)
    for c in sorted(words, key=lambda c: s.find(c) if c in s else 1e9):
        if re.search(r"\b" + c + r"\b", s):
            color = c; break
    m = re.search(r"start\w*\s+(?:with|from|at|on)\s+the\s+(left|right)", s) or re.search(r"\b(left|right)\b", s)
    first = m.group(1) if m else "left"
    n = None
    m = re.search(r"(\d+|" + "|".join(NUM) + r")\s*(?:more\s+)?times?\b", s)
    if m:
        w = m.group(1); n = int(w) if w.isdigit() else NUM.get(w)
    if n is None:
        m = re.search(r"\bx\s*(\d+)\b|\b(\d+)\s*x\b", s)
        if m:
            n = int(m.group(1) or m.group(2))
    if n is None:
        for w in ("twice", "thrice", "once"):
            if re.search(r"\b" + w + r"\b", s):
                n = NUM[w]; break
    if n is None:
        n = 1
    return color, first, n


def step_toward(cur, goal, vmax):
    d = goal - cur; n = np.linalg.norm(d)
    return goal.copy() if n <= vmax else cur + d / n * vmax


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.color, self.first, self.n_rep = parse_goal(task_goal)

    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = self.home[:3].copy()
        self.yaw = 0.0
        self.grip = 1.0
        self.phase = "init"
        self.pt = 0                      # steps in phase
        self.tracks = None               # {"L": xy, "R": xy}
        self.red = {"L": 0.0, "R": 0.0}
        self.cube = None
        self.cube_hue = None
        self.button = None
        self.place_xy = None
        self.offset = np.zeros(2)
        self.off_samples = []
        self.visits = []
        seq = [self.first[0].upper(), "R" if self.first == "left" else "L"]
        self.plan = seq * self.n_rep
        self.vi = 0
        self.dwell = 0
        self.dbg = {}
        self.last_P = None
        self.regrasp = 0
        self.z0 = None
        self.red_off = False
        self.tgt_mode = "sam" if FORCE_SAM else 0   # index into BANDS, or "sam"
        self.init_fail = 0
        self.sam_tick = 0
        self.vsteps = 0                  # steps spent on the current visit
        self.k = 0                       # act() counter
        self.hist = {"L": [], "R": []}   # (k, xy) target observations
        self.red_visits = 0

    # ---------------------------------------------------------------- perception
    def _perceive(self, f, objects=False):
        P = PC.world_points(f["front_depth_mm"], f["front_intrinsic"], f["front_extrinsic"])
        rgb = f["front_rgb"]
        if self.z0 is None:
            self.z0 = PC.table_z(P)
        tg = self._targets(P, rgb)
        if tg is None:
            pass                         # SAM fallback mode, not run this step: keep tracks
        elif self.tracks is None:
            big = [o for o in tg if o["n"] >= (60 if self.tgt_mode != "sam" else 40)][:2]
            if len(big) == 2:
                a, b = sorted(big, key=lambda o: o["xy"][1])
                self.tracks = {"R": a["xy"].copy(), "L": b["xy"].copy()}
            else:
                self.init_fail += 1
                if self.tgt_mode != "sam" and self.init_fail >= 2:
                    self.tgt_mode = self.tgt_mode + 1 if self.tgt_mode < len(BANDS) - 1 else "sam"
                    self.init_fail = 0
        else:
            used = set()
            for side in ("L", "R"):
                best, bd = None, 0.12
                for i, o in enumerate(tg):
                    if i in used:
                        continue
                    dd = np.linalg.norm(o["xy"] - self.tracks[side])
                    if dd < bd:
                        best, bd = i, dd
                if best is not None:
                    used.add(best)
                    self.tracks[side] = tg[best]["xy"].copy(); self.red[side] = tg[best]["red"]
                    self.hist[side] = (self.hist[side] + [(self.k, self.tracks[side].copy())])[-8:]
                else:
                    self.red[side] = 0.0
        if objects:
            cubes, buttons = PC.find_objects(P, rgb, z0=self.z0)
            return P, cubes, buttons
        return P, None, None

    def _targets(self, P, rgb):
        if self.tgt_mode == "sam":
            self.sam_tick += 1
            if self.tracks is not None and self.sam_tick % 2:
                return None
            try:
                return PC.sam_targets(rgb, P)
            except Exception:            # vision service timeout / error: keep the last tracks
                return None
        return PC.find_targets(P, rgb, z0=self.z0, band=BANDS[self.tgt_mode])

    def _cube_in_hand(self, P, rgb, eef):
        """Cube centre (xy) seen by the front camera while lifted: cube-coloured pixels above z=0.05 near the TCP."""
        if self.cube_hue is None or self.cube_hue < 0:
            return None
        h, s, v = PC._hue_sat(rgb)
        dh = np.abs(((h - self.cube_hue) + 180) % 360 - 180)
        with np.errstate(invalid="ignore"):
            m = (dh < 25) & (s > 0.4) & (P[..., 2] > eef[2] - 0.05) & (P[..., 2] < eef[2] + 0.03) & \
                (np.abs(P[..., 0] - eef[0]) < 0.06) & (np.abs(P[..., 1] - eef[1]) < 0.06)
        if m.sum() < 15:
            return None
        p = P[m]
        return np.array([0.5 * (np.percentile(p[:, 0], 98) + np.percentile(p[:, 0], 2)),
                         0.5 * (np.percentile(p[:, 1], 98) + np.percentile(p[:, 1], 2))])

    def _still(self, side):
        """Target observed recently and not moving over its last observations (evasion jumps last ~6 steps)."""
        h = self.hist[side]
        need = 3 if self.tgt_mode == "sam" else 5
        if len(h) < need or self.k - h[-1][0] > (4 if self.tgt_mode == "sam" else 2):
            return False
        last = h[-1][1]
        return all(np.linalg.norm(p - last) < STILL_TOL for _, p in h[-need:])

    def _detour(self, cur, goal, avoid):
        """Cube-space xy sub-goal: go around any avoid point within AVOID_R of the straight segment cur->goal."""
        seg = goal - cur; L = np.linalg.norm(seg)
        if L < 1e-6:
            return goal
        u = seg / L
        for p in avoid:
            if np.linalg.norm(p - cur) < AVOID_R or np.linalg.norm(p - goal) < AVOID_R:
                continue
            s = np.clip(np.dot(p - cur, u), 0, L)
            q = cur + s * u
            if np.linalg.norm(p - q) < AVOID_R:
                n = q - p
                if np.linalg.norm(n) < 1e-6:
                    n = np.array([-u[1], u[0]])
                n = n / np.linalg.norm(n)
                return p + n * (AVOID_R + 0.03)
        return goal

    def _free_spot(self, xy):
        """Put-down point: the cube's original spot unless a target or the button has moved close to it."""
        obst = [] if self.tracks is None else [self.tracks["L"], self.tracks["R"]]
        if self.button is not None:
            obst.append(self.button)
        for d in ([0, 0], [-0.08, 0], [0.08, 0], [0, 0.08], [0, -0.08], [-0.08, 0.08], [-0.08, -0.08]):
            p = np.asarray(xy, float) + d
            if not (-0.35 < p[0] < 0.15 and -0.3 < p[1] < 0.3):
                continue
            if all(np.linalg.norm(p - o) > 0.08 for o in obst):
                return p
        return np.asarray(xy, float)

    def _set(self, phase):
        self.phase = phase; self.pt = 0

    # ---------------------------------------------------------------- control
    def act(self, frame: dict):
        if STRESS:
            frame = dict(frame)
            rng = np.random.default_rng(int(frame.get("control_step", 0)))
            for k in ("front_rgb", "wrist_rgb"):
                x = frame[k].astype(np.float32) * np.array([1.3, 0.8, 0.8], np.float32) + rng.normal(0, 10, frame[k].shape)
                frame[k] = np.clip(x, 0, 255).astype(np.uint8)
        eef = np.asarray(frame["eef_state"], float)
        gw = float(np.sum(frame["gripper_state"]))
        step = int(frame.get("control_step", 0))
        self.k += 1
        self.pt += 1
        far_btn = self.button is None or np.linalg.norm(eef[:2] - self.button) > 0.08
        need_obj = self.phase in ("init", "to_cube", "regrasp_up") or (self.phase == "place_up" and self.pt % 5 == 1) \
            or (self.phase == "to_button" and far_btn and self.pt % 3 == 1)
        P, cubes, buttons = self._perceive(frame, objects=need_obj)
        if buttons:
            b = max(buttons, key=lambda b: b["n"])
            if self.button is None or np.linalg.norm(b["xy"] - self.button) < 0.08:
                self.button = b["xy"].copy()
        if cubes and self.phase in ("init", "to_cube", "regrasp_up"):
            c = PC.pick_cube(cubes, self.color) if self.cube_hue is None else \
                min(cubes, key=lambda c: PC.hue_dist(c["hue"], self.cube_hue) if c["hue"] >= 0 else 999)
            if c is not None and (self.cube is None or self.phase != "to_cube" or
                                  np.linalg.norm(c["xy"] - self.cube["xy"]) < 0.05):
                self.cube = c
                if self.cube_hue is None:
                    self.cube_hue = c["hue"]
        ph = self.phase
        goal = self.cmd.copy(); v = V_FREE

        if ph == "init":
            if self.cube is not None:
                self.yaw = float(self.cube["yaw"]); self.place_xy = self.cube["xy"].copy()
                self._set("to_cube")
            goal = self.home[:3]
        elif ph == "to_cube":
            if self.cube is None:
                goal = self.cmd
            else:
                yaw = float(self.cube["yaw"])
                if self.regrasp >= 2 and self.regrasp % 2 == 0:   # repeated misses: try the other face pair
                    yaw = yaw + np.pi / 4 if yaw < 0 else yaw - np.pi / 4
                self.yaw = yaw
                goal = np.r_[self.cube["xy"], Z_HOVER]
                if np.linalg.norm(self.cmd - goal) < 1e-4 and np.linalg.norm(eef[:3] - goal) < 0.01:
                    self._set("descend")
        elif ph == "descend":
            zg = self.z0 + float(np.clip(min(self.cube["top"] - 0.022, self.cube["top"] / 2), 0.012, 0.04))
            goal = np.r_[self.cube["xy"], zg]; v = V_FINE * 1.5
            if np.linalg.norm(self.cmd - goal) < 1e-4 and eef[2] < zg + 0.006:
                self._set("close")
        elif ph == "close":
            self.grip = -1.0
            if self.pt > 10:
                if gw < 0.01:      # closed on nothing
                    self.grip = 1.0; self.regrasp += 1; self._set("regrasp_up")
                else:
                    self._set("lift")
        elif ph == "regrasp_up":
            self.grip = 1.0
            goal = np.r_[self.cmd[:2], Z_HOVER]
            if self.pt > 5 and eef[2] > Z_HOVER - 0.02:
                self._set("to_cube")
        elif ph == "lift":
            goal = np.r_[self.cmd[:2], Z_CARRY]
            if self.pt > 3 and gw < 0.005:       # cube slipped out while lifting
                self.grip = 1.0; self.regrasp += 1; self.cube = None; self._set("regrasp_up")
            elif eef[2] > 0.06:
                o = self._cube_in_hand(P, frame["front_rgb"], eef)
                if o is not None:
                    self.off_samples.append(o - eef[:2])
            if self.phase == "lift" and eef[2] > Z_CARRY - 0.01:
                if self.off_samples:
                    self.offset = np.clip(np.median(np.array(self.off_samples), 0), -0.03, 0.03)
                self._set("swing")
        elif ph == "swing":
            if gw < 0.005:     # lost the cube
                self.grip = 1.0; self.regrasp += 1; self._set("regrasp_up"); self.cube = None
            elif self.vi >= len(self.plan):
                self._set("place")
            else:
                side = self.plan[self.vi]
                tgt = self.tracks[side] if self.tracks else self.cmd[:2]
                cube_xy = eef[:2] + self.offset
                d = float(np.linalg.norm(cube_xy - tgt))
                other = self.tracks["R" if side == "L" else "L"] if self.tracks else None
                sub = self._detour(self.cmd[:2] + self.offset, tgt, [] if other is None else [other])
                goal = np.r_[sub - self.offset, Z_SWING + self.z0]
                dc = np.linalg.norm(goal[:2] - self.cmd[:2])
                v = V_FREE if dc > 0.05 else max(0.003, 0.25 * dc + 0.002)
                self.vsteps += 1
                vr = VISIT_R if self.vsteps < VISIT_SLOW else VISIT_R_LATE
                self.dwell = self.dwell + 1 if (d < vr and self._still(side)) else 0
                if self.red.get(side, 0) < 0.1:
                    self.red_off = True        # red must switch ON during this approach (onset), not be on already
                red_hit = USE_RED and self.red_off and self.red.get(side, 0) > 0.25 and d < RED_R
                need = VISIT_DWELL_RED if self.red_visits >= 2 else VISIT_DWELL
                if self.dwell >= need or red_hit:
                    self.red_visits += int(red_hit)
                    self.visits.append((step, side, round(d, 4), bool(red_hit)))
                    self.vi += 1; self.dwell = 0; self.red_off = False; self.vsteps = 0
                self.dbg.update(side=side, d=round(d, 4), tgt=[round(float(x), 3) for x in tgt])
        elif ph == "place":
            if self.pt == 1:
                self.place_xy = self._free_spot(self.place_xy if self.place_xy is not None else self.cmd[:2].copy())
            xy = self.place_xy
            avoid = [] if self.tracks is None else [self.tracks["L"], self.tracks["R"]]
            sub = self._detour(self.cmd[:2] + self.offset, xy + self.offset, avoid) - self.offset
            goal = np.r_[sub, Z_CARRY + self.z0]
            if np.linalg.norm(sub - xy) < 1e-6 and np.linalg.norm(self.cmd - goal) < 1e-4 and np.linalg.norm(eef[:3] - goal) < 0.015:
                self._set("lower")
        elif ph == "lower":
            goal = np.r_[self.cmd[:2], Z_RELEASE + self.z0]; v = V_FINE * 1.5
            if np.linalg.norm(self.cmd - goal) < 1e-4 and eef[2] < Z_RELEASE + self.z0 + 0.008:
                self._set("release")
        elif ph == "release":
            self.grip = 1.0
            if self.pt > 8:
                self._set("place_up")
        elif ph == "place_up":
            goal = np.r_[self.cmd[:2], Z_CARRY]
            if eef[2] > Z_CARRY - 0.015:
                self._set("to_button")
        elif ph == "to_button":
            self.grip = -1.0
            bxy = self.button if self.button is not None else self.cmd[:2]
            goal = np.r_[bxy, Z_CARRY]
            if np.linalg.norm(self.cmd - goal) < 1e-4 and np.linalg.norm(eef[:3] - goal) < 0.012:
                self._set("press")
        elif ph == "press":
            self.grip = -1.0
            bxy = self.button if self.button is not None else self.cmd[:2]
            goal = np.r_[bxy, Z_PRESS_MIN + self.z0]
            v = V_FINE if self.cmd[2] > 0.06 + self.z0 else 0.004
            if self.pt > 120:          # pressed for a long time without the episode ending: lift and retry
                self._set("to_button")
        self.cmd = step_toward(self.cmd, np.asarray(goal, float), v)
        self.dbg.update(phase=self.phase, vi=self.vi, n=len(self.plan), gw=round(gw, 4),
                        off=[round(float(x), 4) for x in self.offset],
                        L=None if self.tracks is None else [round(float(x), 3) for x in self.tracks["L"]],
                        R=None if self.tracks is None else [round(float(x), 3) for x in self.tracks["R"]],
                        redL=round(self.red["L"], 2), redR=round(self.red["R"], 2))
        return [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]), ROLL, PITCH, float(self.yaw), float(self.grip)]

    def debug_state(self) -> dict:
        d = dict(self.dbg); d["visits"] = self.visits[-3:]; d["nvis"] = len(self.visits)
        return d
