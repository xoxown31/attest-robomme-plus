"""BinFill controller: classical perception (depth + colour) + belt-motion model + pick/place state machine.
See NOTES.md / TOOLS.md for where every constant comes from (measured on the demonstrations)."""
import re
import numpy as np

import percep

# ---- constants measured from the demonstrations (TOOLS.md) ----
HOME_Z_HOVER = 0.13      # hover height above a cube before descending (expert ~0.15)
GRASP_BELOW_TOP = 0.020  # grasp TCP z = cube top z - 0.020 (expert: 0.019-0.021 on table top 0.040; 0.035 on belt top 0.055)
X_BIAS = -0.006          # expert grasp x - detected top-centre x (table -0.008, belt -0.0035)
DROP_Z = 0.19            # release height above the bin (expert 0.173-0.200)
BTN_X_BIAS = -0.010      # expert press x - detected button-top x (-0.009..-0.012)
BTN_PRESS_Z = 0.012      # descend target for the press (episode ended at TCP z 0.038-0.044 in demos)
CARRY_Z = 0.18
MAX_STEP = 0.02          # m per step in transit
DESC_STEP = 0.010
MAX_YAW_STEP = 0.08
CUBE_TOP_MAX = 0.075
LEAD_STEPS = 1.5          # TCP trails a moving command by ~1.5 steps (r06: cmd-eef = 0.0047-0.0055 m at v = 0.0032 m/step)
FINGER_AXIS_OFFSET = -np.pi / 2   # finger closing axis angle = eef yaw - pi/2 (wrist-camera x axis, all demo frames)
FINGER_REACH = 0.05               # open finger centre distance from TCP (open width 2 x 0.04 m + pad)     # cubes resting on table (top 0.040) or belt (top 0.055)

# Test hook (development only): perturb camera images to check perception closed-loop. None in the final controller.
PERTURB = None


def _perturb(f):
    if PERTURB is None:
        return f
    g = dict(f)
    for k in ("front_rgb", "wrist_rgb"):
        if k in g:
            g[k] = np.clip(np.asarray(g[k], np.float32) * np.asarray(PERTURB, np.float32), 0, 255).astype(np.uint8)
    return g


NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
       "single": 1, "pair": 2}


def parse_goal(goal):
    g = goal.lower()
    num = r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(red|orange|yellow|green|cyan|blue|magenta|purple|pink)"
    need = {}
    for pat in (num + r"(?=\s+(?:cube|block)s?\b)", num + r"\b"):
        for m in re.finditer(pat, g):
            n = int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1)]
            c = {"purple": "magenta", "pink": "magenta"}.get(m.group(2), m.group(2))
            need[c] = need.get(c, 0) + n
        if need:
            break
    if not need:  # fallback: any colour word -> 1
        for c in percep.COLORS:
            if re.search(r"\b%s\b" % c, g):
                need[c] = 1
    return need


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.need = parse_goal(task_goal)
        self.placed = {c: 0 for c in self.need}
        self.state = "init"
        self.t = 0
        self.vel = np.zeros(2)
        self.vel_samples = []
        self.prev = None
        self.target = None
        self.log = {}
        self.cmd = None
        self.grip = 1.0
        self.bin = None
        self.bin_refined = False
        self.button = None
        self.gains = np.ones(3)
        self.state_t = 0
        self.fail = 0
        self.err = None
        self.drop_miss = 0
        self.sam_t = -100
        self.bin_src = self.button_src = None
        self.pre_drop = []

    # ------------------------------------------------------------------ setup
    def start(self, video: dict) -> None:
        video = _perturb(video)
        f = {k: (v[-1] if isinstance(v, np.ndarray) and v.ndim >= 1 and k not in ("front_intrinsic", "wrist_intrinsic") else v)
             for k, v in video.items()}
        self.home = np.asarray(f["eef_state"], float).copy()
        self.cmd = self.home.copy()
        P = percep.points(f["front_depth_mm"], f["front_intrinsic"], f["front_extrinsic"])
        self.gains = percep.white_balance_gains(f["front_rgb"], P)
        self._scene(f, P)
        self._sam_crosscheck(f, P)

    def _scene(self, f, P):
        if self.bin is None:
            b = percep.detect_bin(f["front_rgb"], P)
            if b is not None:
                self.bin = np.asarray(b, float); self.bin_src = "dark"
        if self.button is None:
            bt = percep.detect_button(f["front_rgb"], P, None if self.bin is None else self.bin, self.gains)
            if bt is not None:
                self.button = np.asarray(bt, float); self.button_src = "grey"
        if (self.bin is None or self.button is None) and self.t - self.sam_t >= 20:
            self.sam_t = self.t
            self._sam_scene(f, P)

    def _sam_crosscheck(self, f, P):
        """Once at start: if SAM3's confident 'box' (bin) disagrees with the dark-interior bin by > 8 cm, trust SAM
        (dark region could be a shadow / dark distractor). On all demos they agree within 2.7 cm."""
        if self.bin is None:
            return
        try:
            import vision
            res = vision.segment(f["front_rgb"], text="box", timeout=5)
        except Exception:
            return
        for r in res:
            Q = P[r["mask"]]; Q = Q[np.isfinite(Q).all(1)]
            if r["score"] >= 0.5 and len(Q) >= 300:
                c = Q.mean(0)
                if 0.005 < c[2] < 0.06 and np.linalg.norm(c[:2] - self.bin[:2]) > 0.08:
                    self.bin = c.copy(); self.bin_src = "sam-x"
                return

    def _sam_scene(self, f, P):
        """Fallback only: SAM3 text 'box' (demos: top mask = bin in 3/3 scenes, centre within 0.6 cm of the wrist-refined
        bin centre; next mask = button in 3/3)."""
        try:
            import vision
            res = vision.segment(f["front_rgb"], text="box", timeout=5)
        except Exception as e:
            self.err = f"sam: {type(e).__name__}"[:60]
            return
        for r in res:
            m = r["mask"]
            Q = P[m]; Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 30 or r["score"] < 0.3:
                continue
            c = Q.mean(0); zt = Q[:, 2].max()
            if self.bin is None and len(Q) >= 300 and 0.005 < c[2] < 0.06:
                self.bin = c.copy(); self.bin_src = "sam"
                continue
            px = f["front_rgb"][m].astype(np.float64) * self.gains
            sat = float(np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1)))
            if self.button is None and sat < 0.15 and len(Q) < 400 and (self.bin is None or np.linalg.norm(c[:2] - self.bin[:2]) > 0.08):
                # mask may cover only the base plate: refine with the highest nearby points (button top 0.033 m in demos)
                A = P.reshape(-1, 3); A = A[np.isfinite(A).all(1)]
                near = A[(np.linalg.norm(A[:, :2] - c[:2], axis=1) < 0.04) & (A[:, 2] > 0.02) & (A[:, 2] < 0.06)]
                if len(near) >= 5:
                    zt = near[:, 2].max(); top = near[near[:, 2] > zt - 0.004]
                    self.button = top.mean(0); self.button_src = "sam"

    # ------------------------------------------------------------------ perception
    def _detect(self, f):
        P = percep.points(f["front_depth_mm"], f["front_intrinsic"], f["front_extrinsic"])
        return percep.detect_cubes(f["front_rgb"], None, None, None, P=P, gains=self.gains), P

    def _perceive(self, f):
        cs, P = self._detect(f)
        eef = np.asarray(f["eef_state"], float)
        out = []
        for c in cs:
            if c["top_z"] > CUBE_TOP_MAX:
                continue
            if self.bin is not None and np.linalg.norm(c["xyz"][:2] - self.bin[:2]) < 0.075:
                continue
            out.append(c)
        # belt velocity: match to previous detections (same colour, nearest after predicted shift)
        if self.prev is not None:
            for c in out:
                if np.linalg.norm(c["xyz"][:2] - eef[:2]) < 0.08 and eef[2] < 0.25:
                    continue  # near the gripper: may be occluded / pushed
                best, bd = None, 0.012
                for p in self.prev:
                    if p["color"] != c["color"]:
                        continue
                    dd = np.linalg.norm(c["xyz"][:2] - (p["xyz"][:2] + self.vel))
                    if dd < bd:
                        best, bd = p, dd
                if best is not None and abs(c["npix"] - best["npix"]) < 0.3 * best["npix"]:
                    self.vel_samples.append(c["xyz"][:2] - best["xyz"][:2])
            if len(self.vel_samples) > 80:
                self.vel_samples = self.vel_samples[-80:]
            if len(self.vel_samples) >= 3:
                self.vel = np.median(np.asarray(self.vel_samples), 0)
        self.prev = out
        if (self.bin is None or self.button is None) and P is not None:
            self._scene(f, P)
        return out

    # ------------------------------------------------------------------ helpers
    def _remaining(self):
        return {c: n - self.placed.get(c, 0) for c, n in self.need.items() if n - self.placed.get(c, 0) > 0}

    def _move(self, goal_xyz, yaw=None, step=MAX_STEP):
        cur = self.cmd[:3]
        d = np.asarray(goal_xyz, float) - cur
        n = np.linalg.norm(d)
        if n > step:
            d = d * step / n
        self.cmd[:3] = cur + d
        if yaw is not None:
            dy = wrap(yaw - self.cmd[5])
            self.cmd[5] = self.cmd[5] + np.clip(dy, -MAX_YAW_STEP, MAX_YAW_STEP)
        return n

    def _pred(self, tgt, t):
        return tgt["xyz"][:2] + self.vel * (t - tgt["t0"])

    def _choose(self, cubes, eef):
        rem = self._remaining()
        best, bs = None, 1e9
        for c in cubes:
            if c["color"] not in rem:
                continue
            p = c["xyz"][:2]
            # predicted place after travelling there (~dist/MAX_STEP steps + descent ~15)
            tt = np.linalg.norm(p - eef[:2]) / MAX_STEP + 25
            q = p + self.vel * tt
            if abs(q[1]) > 0.27 or q[0] > 0.16 or q[0] < -0.45:
                continue  # would leave the belt / reach
            cost = tt
            y0 = float(c["yaw"]); y1 = y0 + np.pi / 2 if y0 < 0 else y0 - np.pi / 2
            if max(self._clearance(c, y0, cubes), self._clearance(c, y1, cubes)) < 0.035:
                cost += 40.0  # crowded: open fingers would hit a neighbour in both orientations; prefer others
            if cost < bs:
                best, bs = c, cost
        return best

    def _set_state(self, s):
        self.state = s
        self.state_t = self.t

    # ------------------------------------------------------------------ main
    def act(self, frame: dict):
        try:
            return self._act(frame)
        except Exception as e:  # never leave the harness without an action; keep the last command
            self.err = f"{type(e).__name__}: {e}"[:200]
            if self.cmd is None:
                self.cmd = np.asarray(frame["eef_state"], float).copy()
            return [float(x) for x in self.cmd[:6]] + [float(self.grip)]

    def _act(self, frame: dict):
        frame = _perturb(frame)
        self.t = int(frame.get("control_step", self.t + 1))
        eef = np.asarray(frame["eef_state"], float)
        width = float(np.mean(frame["gripper_state"]))
        if self.cmd is None:
            self.home = eef.copy(); self.cmd = eef.copy()
        cubes = self._perceive(frame)
        st = self.state
        if st == "init":
            self._set_state("select")
            st = "select"

        if st == "select":
            if not self._remaining():
                self._set_state("button")
            else:
                # need a few frames for the velocity estimate
                c = self._choose(cubes, eef) if (self.t >= 4) else None
                if c is None:
                    self.grip = 1.0
                    self._move([self.cmd[0], self.cmd[1], max(self.cmd[2], 0.25)])
                else:
                    self.target = dict(c, t0=self.t, n0=c["npix"])
                    self.target["gyaw"] = self._best_yaw(c, cubes)
                    self._set_state("approach")

        if self.state == "approach":
            self._update_target(cubes)
            p = self._pred(self.target, self.t + 1 + LEAD_STEPS) + np.array([X_BIAS, 0])
            z = max(HOME_Z_HOVER, self.target["top_z"] + 0.07)
            err = self._move([p[0], p[1], z], self.target["gyaw"], MAX_STEP + np.linalg.norm(self.vel))
            vn = float(np.linalg.norm(self.vel))
            if np.linalg.norm(eef[:2] - p) < 0.008 + (1 + LEAD_STEPS) * vn and np.linalg.norm(self.cmd[:2] - p) < 1e-4 and abs(eef[2] - z) < 0.02 and abs(wrap(self.cmd[5] - self.target["gyaw"])) < 1e-3:
                self._set_state("descend")
            elif self.t - self.state_t > 150:
                self._set_state("select")
            # target lost (moved out of the reachable range)
            pp = self._pred(self.target, self.t)
            if abs(pp[1]) > 0.3:
                self._set_state("select")

        if self.state == "descend":
            p = self._pred(self.target, self.t + 1 + LEAD_STEPS) + np.array([X_BIAS, 0])
            gz = self._grasp_z(self.target)
            self._move([p[0], p[1], gz], self.target["gyaw"], DESC_STEP + np.linalg.norm(self.vel))
            self.cmd[:2] = p  # track belt exactly in xy
            if eef[2] < gz + 0.006 or self.t - self.state_t > 40:
                self._set_state("close")

        if self.state == "close":
            p = self._pred(self.target, self.t + 1 + LEAD_STEPS) + np.array([X_BIAS, 0])
            self.cmd[:2] = p
            self.grip = -1.0
            if self.t - self.state_t >= 8:
                self._set_state("lift")

        if self.state == "lift":
            self.grip = -1.0
            self._move([self.cmd[0], self.cmd[1], CARRY_Z], None, 0.015)
            if eef[2] > CARRY_Z - 0.03:
                if width < 0.005:  # nothing in the gripper
                    self.fail += 1; self.grip = 1.0
                    self._set_state("select")
                else:
                    self._set_state("carry")

        if self.state == "carry":
            self.grip = -1.0
            if width < 0.005:
                self.fail += 1; self.grip = 1.0
                self._set_state("select")
            else:
                if self.bin is None:  # bin not found yet: hold the cube high and keep looking
                    self._move([self.cmd[0], self.cmd[1], 0.3])
                    b = None
                else:
                    b = self.bin[:2]
                    self._move([b[0], b[1], DROP_Z], None, MAX_STEP)
                if b is not None and np.linalg.norm(eef[:2] - b) < 0.012 and abs(eef[2] - DROP_Z) < 0.015:
                    if not self.bin_refined:
                        self._refine_bin(frame)
                        self.bin_refined = True
                        if np.linalg.norm(self.bin[:2] - eef[:2]) > 0.012:
                            pass  # keep moving to the refined centre
                        else:
                            self._set_state("release")
                    else:
                        self._set_state("release")

        if self.state == "release":
            self.grip = 1.0
            if self.t == self.state_t:
                self.pre_drop = self._near_bin_table(cubes, self.target["color"])
            if self.t - self.state_t >= 10:
                c = self.target["color"]
                if self._fell_out(cubes, c):
                    self.drop_miss += 1   # a new cube of this colour appeared on the table beside the bin: not counted
                else:
                    self.placed[c] = self.placed.get(c, 0) + 1
                self.target = None
                self._set_state("select")

        if self.state == "button":
            if self.button is None:
                self._move([self.cmd[0], self.cmd[1], 0.25])
            else:
                bx = self.button + np.array([BTN_X_BIAS, 0, 0])
                self.grip = -1.0
                if np.linalg.norm(self.cmd[:2] - bx[:2]) > 0.004:
                    self._move([bx[0], bx[1], max(0.12, min(self.cmd[2], 0.2))], 0.0)
                else:
                    self._move([bx[0], bx[1], BTN_PRESS_Z], 0.0, 0.006)

        self.cmd[3], self.cmd[4] = np.pi, 0.0
        return [float(x) for x in self.cmd[:6]] + [float(self.grip)]

    def _near_bin_table(self, cubes, color):
        """Cubes of `color` resting on the table (not the belt) within 0.2 m of the bin centre, outside the bin."""
        out = []
        for o in cubes:
            if o["color"] != color or self.bin is None:
                continue
            d = np.linalg.norm(o["xyz"][:2] - self.bin[:2])
            sup = o.get("support_z")
            if 0.075 <= d < 0.2 and o["top_z"] < 0.047 and sup is not None and sup < 0.008:
                out.append(o["xyz"][:2].copy())
        return out

    def _fell_out(self, cubes, color):
        pre = getattr(self, "pre_drop", [])
        for p in self._near_bin_table(cubes, color):
            if all(np.linalg.norm(p - q) > 0.03 for q in pre):
                return True
        return False

    def _clearance(self, c, yaw, cubes):
        a = yaw + FINGER_AXIS_OFFSET
        u = np.array([np.cos(a), np.sin(a)])
        fingers = [c["xyz"][:2] + FINGER_REACH * u, c["xyz"][:2] - FINGER_REACH * u]
        d = 1.0
        for o in cubes:
            if o is c or np.linalg.norm(o["xyz"][:2] - c["xyz"][:2]) < 0.01:
                continue
            for f in fingers:
                d = min(d, float(np.linalg.norm(o["xyz"][:2] - f)))
        return d

    def _best_yaw(self, c, cubes):
        """Cube is 90-deg symmetric: pick yaw or yaw+-90deg, whichever keeps the open fingers furthest from other cubes."""
        y0 = float(c["yaw"])
        y1 = y0 + np.pi / 2 if y0 < 0 else y0 - np.pi / 2
        c0, c1 = self._clearance(c, y0, cubes), self._clearance(c, y1, cubes)
        return y1 if c1 > c0 + 0.01 and c0 < 0.05 else y0

    def _grasp_z(self, tg):
        """Grasp at mid-height: top - half the measured height above the support (clamped 0.010..0.020)."""
        sup = tg.get("support_z")
        half = GRASP_BELOW_TOP if sup is None else float(np.clip((tg["top_z"] - sup) / 2, 0.010, GRASP_BELOW_TOP))
        return tg["top_z"] - half

    def _update_target(self, cubes):
        """Re-associate the locked target with a fresh detection (same colour, near prediction, not occluded)."""
        tg = self.target
        p = self._pred(tg, self.t)
        best, bd = None, 0.02
        for c in cubes:
            if c["color"] != tg["color"]:
                continue
            dd = np.linalg.norm(c["xyz"][:2] - p)
            if dd < bd:
                best, bd = c, dd
        if best is not None and best["npix"] >= 0.7 * tg["n0"]:
            tg["xyz"] = best["xyz"]; tg["t0"] = self.t; tg["top_z"] = best["top_z"]; tg["support_z"] = best["support_z"]
            y0 = best["yaw"]
            cands = [y0 + k * np.pi / 2 for k in range(-1, 2) if abs(y0 + k * np.pi / 2) <= np.pi / 2]
            tg["gyaw"] = min(cands, key=lambda y: abs(y - tg["gyaw"]))

    def _refine_bin(self, f):
        """Wrist camera looks down from above the bin: centre of its dark interior."""
        try:
            P = percep.points(f["wrist_depth_mm"], f["wrist_intrinsic"], f["wrist_extrinsic"])
            b = percep.detect_bin(f["wrist_rgb"], P, min_pix=200)
            if b is not None and np.linalg.norm(b[:2] - self.bin[:2]) < 0.05:
                self.bin = np.array([b[0], b[1], self.bin[2]])
        except Exception:
            pass

    def debug_state(self) -> dict:
        return {"state": self.state, "placed": dict(self.placed), "need": dict(self.need), "vel": [round(float(v), 4) for v in self.vel],
                "bin": None if self.bin is None else [round(float(v), 3) for v in self.bin],
                "button": None if self.button is None else [round(float(v), 3) for v in self.button],
                "target": None if self.target is None else [self.target["color"]] + [round(float(v), 3) for v in self.target["xyz"]],
                "fail": self.fail, "err": self.err, "drop_miss": self.drop_miss, "src": [self.bin_src, self.button_src]}
