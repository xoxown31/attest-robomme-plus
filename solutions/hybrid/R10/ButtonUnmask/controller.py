"""ButtonUnmask controller: track cubes as they appear (front + wrist RGB-D), remember which container covers
each, press the button before step 90, then lift the containers in the order the sentence asks.
All constants below were measured from the demonstrations (see TOOLS.md / NOTES.md)."""
import re
import numpy as np
import cv2

import perception as pc

# ---- measured constants (demos) ----
XY_OFFSET = np.array([-0.009, -0.001])   # commanded xy - perceived top-face centroid (front cam), 12 grasps/presses
GRASP_Z = 0.063          # expert TCP z at container grasp (0.062-0.064)
PLACE_Z = 0.071          # expert TCP z when putting a container back (0.067-0.072)
KNOB_TOP = 0.073         # measured top of the container knob (front depth, all demos)
HOVER_Z = 0.20           # expert transit height
PRESS_HOVER_Z = 0.15     # expert hover above button before pressing (0.151-0.158)
PRESS_Z = 0.006          # expert commanded min z while pressing (state stops ~0.024)
CUBE_Z = (0.020, 0.045)  # top height of cubes (0.025-0.034 measured)
CONT_Z = (0.060, 0.090)  # top height of container knobs (0.072-0.073 measured)
STEP_MAX = 0.012         # m per control step (expert peak ~0.013)
YAW_STEP = 0.05
OBS_Z = 0.32             # wait pose height: wrist footprint then covers ~x[-0.36,0.38], y[-0.37,0.37] (wrist extrinsics, demo0)
WRIST_FWD = 0.046        # wrist camera optical centre is ~4.6 cm ahead (+x at yaw 0) of the TCP (demo0 extrinsics)
FINGER_R = 0.045         # finger centre distance from TCP when open (0.04 per finger + pad), finger axis = (sin yaw, -cos yaw)
ROLL, PITCH = np.pi, 0.0

COLOR_WORDS = {"red": "red", "orange": "orange", "yellow": "yellow", "green": "green", "cyan": "cyan",
               "teal": "cyan", "blue": "blue", "purple": "purple", "violet": "purple", "magenta": "pink",
               "pink": "pink", "white": "white", "black": "black", "gray": "gray", "grey": "gray", "brown": "orange",
               "lime": "green", "navy": "blue", "azure": "blue", "indigo": "purple", "lavender": "purple",
               "crimson": "red", "scarlet": "red", "gold": "yellow", "golden": "yellow", "amber": "orange",
               "turquoise": "cyan", "aqua": "cyan", "silver": "gray", "maroon": "red", "olive": "green"}
HUE_REF = {"red": 0.0, "orange": 42.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0,
           "purple": 282.0, "pink": 320.0}


def parse_goal(goal):
    """-> list of (color, all_flag) in order."""
    g = goal.lower()
    # split into clauses so "all" binds to its own clause
    parts = re.split(r",|\bthen\b|\bfollowed by\b|\bfinally\b|\band then\b|;|\.", g)
    out = []
    for p in parts:
        words = re.findall(r"[a-z]+", p)
        allf = ("all" in words) or ("every" in words) or ("each" in words) or \
            any(w in ("cubes", "blocks", "containers", "cups", "boxes") for w in words)
        for w in words:
            if w in COLOR_WORDS:
                out.append((COLOR_WORDS[w], allf))
    return out


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Track:
    def __init__(self, xy, t, rgb=None, cam="front"):
        self.sum = {"front": np.zeros(2), "wrist": np.zeros(2)}
        self.n = {"front": 0, "wrist": 0}
        self.rgbs = []
        self.yaws = []
        self.ztops = []
        self.first = t
        self.last = t
        self.last_front = -999
        self.add(xy, t, rgb, cam)

    def add(self, xy, t, rgb=None, cam="front", yaw=None, ztop=None):
        if ztop is not None:
            self.ztops.append(ztop)
        self.sum[cam] += xy; self.n[cam] += 1; self.last = t
        if cam == "front":
            self.last_front = t
        if rgb is not None and len(self.rgbs) < 60:
            self.rgbs.append(np.asarray(rgb, float))
        if yaw is not None and len(self.yaws) < 60:
            self.yaws.append(yaw)

    @property
    def nobs(self):
        return self.n["front"] + self.n["wrist"]

    @property
    def xy(self):
        if self.n["front"]:
            return self.sum["front"] / self.n["front"]
        return self.sum["wrist"] / max(self.n["wrist"], 1)

    def yaw(self):
        if not self.yaws:
            return None
        a = np.array(self.yaws) * 4.0  # period pi/2 -> circular mean
        m = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / 4.0
        return float(m)


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.targets_spec = parse_goal(task_goal)
        self.cubes, self.conts = [], []
        self.static = []          # xy of objects present at step 0 (button etc.)
        self.button = None
        self.phase = "approach"
        self.t = 0
        self.last_event = 0
        self.plan = []
        self.plan_info = []
        self.cmd = None
        self.grip = 1.0
        self.sub = None
        self.sub_t0 = 0
        self.press_done = False
        self.dbg = {}

    # ---------------- perception ----------------
    def _blobs(self, frame, cam):
        P = pc.world_points(frame[cam + "_depth_mm"], frame[cam + "_intrinsic"], frame[cam + "_extrinsic"])
        return [b for b in pc.blobs(frame[cam + "_rgb"], P) if b["xy"][0] > -0.45 and abs(b["xy"][1]) < 0.6]

    def _init_static(self, frame):
        """Find the button at step 0. Measured (all demos, wrist cam at home pose): button = flat base blob
        (top 0.015-0.016 m) with a cap blob (top 0.033 m) on it; cubes have tops >= 0.025 m, so a cube present at
        step 0 cannot be taken for the base. Only the button and flat (<2 cm) blobs are marked static."""
        cands = []
        for cam in ("front", "wrist"):
            try:
                bs = self._blobs(frame, cam)
            except Exception:
                continue
            for b in bs:
                if b["ztop"] < 0.05:
                    cands.append((cam, b))
                    if b["ztop"] < 0.02:
                        self.static.append(b["xy"].copy())
        est = []
        bases = [b for c, b in cands if c == "wrist" and 0.008 < b["ztop"] < 0.022]
        caps = [b for c, b in cands if c == "wrist" and 0.025 < b["ztop"] < 0.045]
        capped = [b for b in bases if any(np.linalg.norm(b["xy"] - k["xy"]) < 0.02 for k in caps)]
        pool = capped or bases
        if pool:
            base = max(pool, key=lambda b: b["npx"])
            est.append(base["xy"])
            fr = [b for c, b in cands if c == "front" and 0.025 < b["ztop"] < 0.045
                  and np.linalg.norm(b["xy"] - base["xy"]) < 0.03]
            if fr:
                est.append(max(fr, key=lambda b: b["npx"])["xy"])
        else:
            fr = [b for c, b in cands if c == "front" and 0.025 < b["ztop"] < 0.045]
            if fr:
                est.append(max(fr, key=lambda b: b["npx"])["xy"])
            else:
                lo = [b for c, b in cands if 0.008 < b["ztop"] < 0.05]
                if lo:
                    est.append(max(lo, key=lambda b: b["npx"])["xy"])
        if est:
            for e in est:
                self.static.append(np.asarray(e, float).copy())
            self.button = np.mean(est, 0) + XY_OFFSET
        else:
            self.button = np.array([-0.18, 0.0])  # never used in demos; fallback only

    def _near_static(self, xy, r=0.035):
        return any(np.linalg.norm(xy - s) < r for s in self.static)

    def _observe(self, frame):
        t = self.t
        eef = np.asarray(frame["eef_state"], float)
        cams = ["front"]
        if eef[2] > 0.12:
            cams.append("wrist")
        for cam in cams:
            try:
                bs = self._blobs(frame, cam)
            except Exception:
                continue
            for b in bs:
                xy = b["xy"]
                # exclude the gripper itself when it is low
                if eef[2] < 0.25 and np.linalg.norm(xy - eef[:2]) < 0.06 and b["ztop"] > eef[2] - 0.12:
                    continue
                if CUBE_Z[0] < b["ztop"] < CUBE_Z[1] and b["npx"] >= 8:
                    if self._near_static(xy):
                        continue
                    self._assoc(self.cubes, xy, t, b["rgb"], cam, None, 0.02, cube=True)
                elif CONT_Z[0] < b["ztop"] < CONT_Z[1] and b["npx"] >= 10:
                    yaw = None
                    if len(b["top_pts"]) >= 25:
                        yaw, wh = pc.square_yaw(b["top_pts"])
                        if wh is None or not (0.015 < min(wh) and max(wh) < 0.08):
                            yaw = None
                    self._assoc(self.conts, xy, t, b["rgb"] if cam == "front" else None, cam, yaw, 0.02, cube=False,
                                ztop=b["ztop"])

    def _assoc(self, tracks, xy, t, rgb, cam, yaw, r, cube, ztop=None):
        best, bd = None, r
        for tr in tracks:
            d = np.linalg.norm(tr.xy - xy)
            if d < bd:
                if cube and rgb is not None and tr.rgbs:
                    c1 = np.asarray(rgb) / (np.sum(rgb) + 1e-6); c2 = np.mean(tr.rgbs, 0) / (np.sum(np.mean(tr.rgbs, 0)) + 1e-6)
                    if np.abs(c1 - c2).sum() > 0.25:
                        continue
                best, bd = tr, d
        if best is None:
            tracks.append(Track(xy, t, rgb, cam))
            tracks[-1].cube = cube
            if yaw is not None:
                tracks[-1].yaws.append(yaw)
            if ztop is not None:
                tracks[-1].ztops.append(ztop)
            self.last_event = t
        else:
            best.add(xy, t, rgb, cam, yaw, ztop)
            if cam == "front" and best.n["front"] == 5:
                self.last_event = t

    # ---------------- planning ----------------
    def _white_gain(self):
        # containers are white: use their top colour (front) for white balance; fallback none
        return self._gain if getattr(self, "_gain", None) is not None else np.ones(3)

    def _cube_color(self, tr):
        rgb = np.median(np.array(tr.rgbs), 0) * self._white_gain()
        c = np.uint8(np.clip(rgb, 0, 255)).reshape(1, 1, 3)
        h, s, v = [float(x) for x in cv2.cvtColor(c, cv2.COLOR_RGB2HSV)[0, 0]]
        return h * 2.0, s, v

    def _match_score(self, tr, color):
        hue, s, v = self._cube_color(tr)
        vref = getattr(self, "_vref", 200.0)
        if color in ("white", "gray", "black") and tr.nobs < 5:
            return -9
        if color == "black":
            # demo2 black cube: v=51 with containers at ~225 -> 0.23; white/gray fragments are >0.6
            return -v / vref if v < 0.45 * vref else -9
        if color in ("white", "gray"):
            if s > 70:
                return -9
            sc = (v / vref) if color == "white" else -abs(v / vref - 0.6)
            return sc + 0.002 * min(tr.nobs, 100)
        if s < 70 or v < 0.25 * vref:
            return -9
        d = abs((hue - HUE_REF[color] + 180) % 360 - 180)
        # must be nearer to this colour than to any other palette colour
        nearest = min(HUE_REF, key=lambda c: abs((hue - HUE_REF[c] + 180) % 360 - 180))
        return -d / 60.0 if nearest == color else -9

    def _make_plan(self):
        conts = [c for c in self.conts if c.nobs >= 3]
        # white balance from container tops (white objects): per-channel gain so they read neutral
        crgb = [r for c in conts for r in c.rgbs]
        if len(crgb) >= 5:
            m = np.median(np.array(crgb), 0)
            # only trust containers as a white reference if they are near-neutral (a tinted light, not a coloured
            # container); demotest colour shift (1.12, 0.95, 0.85) gives a ratio of 1.32
            if m.max() / max(m.min(), 1.0) < 1.6:
                self._gain = m.mean() / np.maximum(m, 1.0)
            else:
                self._gain = np.ones(3)
            self._vref = float(np.max(m * self._gain))
        cubes = [c for c in self.cubes if len(c.rgbs) > 0 and
                 (c.nobs >= 5 or (c.nobs >= 3 and self._cube_color(c)[1] >= 120))]
        # merge duplicate tracks of one cube (same colour, < 3 cm apart)
        cubes.sort(key=lambda c: -c.nobs)
        keep = []
        for cb in cubes:
            h1 = self._cube_color(cb)
            dup = False
            for kb in keep:
                h2 = self._cube_color(kb)
                if np.linalg.norm(kb.xy - cb.xy) < 0.03 and abs((h1[0] - h2[0] + 180) % 360 - 180) < 20 and abs(h1[1] - h2[1]) < 60:
                    dup = True; break
            if not dup:
                keep.append(cb)
        hidden = []
        for cb in keep:
            near = [c for c in conts if np.linalg.norm(c.xy - cb.xy) < 0.025 and c.first >= cb.first]
            if not near:  # fallback: a container placed slightly off the cube
                near = [c for c in conts if np.linalg.norm(c.xy - cb.xy) < 0.04 and c.first >= cb.first - 2]
            if near:
                hidden.append((cb, min(near, key=lambda c: np.linalg.norm(c.xy - cb.xy))))
        used = set()
        plan, info = [], []
        for color, allf in self.targets_spec:
            sc = [(self._match_score(cb, color), cb, ct) for cb, ct in hidden if id(ct) not in used]
            sc = [x for x in sc if x[0] > -5]
            sc.sort(key=lambda x: -x[0])
            if not sc:
                # never saw this colour: guess a container that covers no known cube (better than skipping)
                known = [ct for _, ct in hidden]
                free = [c for c in conts if c.nobs >= 5 and id(c) not in used and all(c is not k for k in known)
                        and not any(np.linalg.norm(c.xy - cb.xy) < 0.03 for cb in self.cubes if cb.nobs >= 5)]
                if free:
                    g = max(free, key=lambda c: c.nobs)
                    used.add(id(g)); plan.append(g); info.append((color, "guess", [round(float(v), 3) for v in g.xy]))
                else:
                    info.append((color, "none"))
                continue
            if allf:
                # visit all of this colour greedily by distance from the previous container
                rest = list(sc); chosen = []
                prev = plan[-1].xy if plan else (self.button if self.button is not None else np.zeros(2))
                while rest:
                    j = int(np.argmin([np.linalg.norm(x[2].xy - prev) for x in rest]))
                    chosen.append(rest.pop(j)); prev = chosen[-1][2].xy
            else:
                chosen = sc[:1]
            for s, cb, ct in chosen:
                used.add(id(ct))
                plan.append(ct)
                info.append((color, [round(float(v), 3) for v in ct.xy], round(float(s), 2)))
        self.plan = plan
        self.plan_info = info

    # ---------------- motion ----------------
    def _move(self, target_xyz, target_yaw, step=STEP_MAX):
        cur = self.cmd
        d = np.asarray(target_xyz, float) - cur[:3]
        n = np.linalg.norm(d)
        if n > step:
            d = d * step / n
        cur[:3] = cur[:3] + d
        dy = wrap(target_yaw - cur[5])
        cur[5] = cur[5] + np.clip(dy, -YAW_STEP, YAW_STEP)
        return np.linalg.norm(np.asarray(target_xyz) - cur[:3]) < 1e-4 and abs(wrap(target_yaw - cur[5])) < 1e-4

    def _reached(self, eef, xyz, tol=0.006):
        return np.linalg.norm(eef[:3] - np.asarray(xyz)) < tol

    # ---------------- API ----------------
    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = np.array([*self.home[:3], ROLL, PITCH, 0.0])

    def _set_sub(self, name):
        self.sub = name; self.sub_t0 = self.t

    def act(self, frame: dict):
        self.t = int(frame.get("control_step", self.t))
        t = self.t
        eef = np.asarray(frame["eef_state"], float)
        if self.cmd is None:
            self.cmd = np.array([*eef[:3], ROLL, PITCH, 0.0])
        if t == 0 or self.button is None:
            self._init_static(frame)
        if self.phase in ("approach", "press", "wait") or (t % 2 == 0 and self.phase == "wait"):
            if t % 2 == 0 or self.phase != "wait":
                self._observe(frame)

        if self.phase == "approach":
            self.grip = -1.0  # close fingers on the way (expert presses with closed gripper)
            bx, by = self.button
            tgt = [bx, by, PRESS_HOVER_Z]
            done = self._move(tgt, 0.0)
            if done and self.sub != "cmd_done":
                self._set_sub("cmd_done")
            if (self._reached(eef, tgt, 0.012) and t >= 8) or (done and t - self.sub_t0 > 10) or t >= 62:
                self.phase = "press"; self._set_sub("down")
        elif self.phase == "press":
            bx, by = self.button
            if self.sub == "down":
                self._move([bx, by, PRESS_Z], 0.0, step=0.01)
                # the button stops the fingers: done when z stalls low
                self.zhist = getattr(self, "zhist", []) + [float(eef[2])]
                stalled = len(self.zhist) > 8 and abs(self.zhist[-1] - self.zhist[-4]) < 0.0015 and self.cmd[2] < eef[2] - 0.01
                if eef[2] < 0.03 or (stalled and eef[2] < 0.08) or t - self.sub_t0 > 30 or t >= 86:
                    self._set_sub("hold"); self.press_step = t
            elif self.sub == "hold":
                if t - self.sub_t0 >= 3:
                    self.press_done = True
                    self.phase = "wait"; self._set_sub("up")
        elif self.phase == "wait":
            if getattr(self, "obs_xy", None) is None:
                pts = [c.xy for c in self.cubes + self.conts if c.nobs >= 3]
                cxy = np.mean(pts, 0) if pts else np.asarray(self.button, float)
                self.obs_xy = np.array([np.clip(cxy[0] - WRIST_FWD, -0.15, 0.05), np.clip(cxy[1], -0.1, 0.1)])
            bx, by = self.button
            if eef[2] < HOVER_Z - 0.02:
                self._move([bx, by, HOVER_Z], 0.0)      # first straight up off the button
            else:
                self._move([self.obs_xy[0], self.obs_xy[1], OBS_Z], 0.0)
            if eef[2] > 0.1:
                self.grip = 1.0
            quiet = t - self.last_event
            # an uncovered cube still visible to the (static) front camera means a container may still come
            uncovered = [c for c in self.cubes if c.n["front"] >= 5 and t - c.last_front <= 4
                         and not any(np.linalg.norm(k.xy - c.xy) < 0.03 for k in self.conts if k.nobs >= 3)]
            self.dbg_wait = {"quiet": int(quiet), "unc": [[round(float(v), 3) for v in c.xy] for c in uncovered][:4]}
            if (t >= 170 and quiet >= 25 and not uncovered) or t >= 280:
                self._make_plan()
                self.phase = "pick"; self.k = 0; self._set_sub("goto")
        elif self.phase == "pick":
            self._pick(frame, eef)
        elif self.phase == "done":
            self._move(self.cmd[:3], self.cmd[5])
        self.dbg = {"t": t, "phase": self.phase, "sub": self.sub, "ncubes": len(self.cubes), "nconts": len(self.conts),
                    "plan": self.plan_info, "k": getattr(self, "k", 0),
                    "wait": getattr(self, "dbg_wait", None), "clear": getattr(self, "dbg_clear", None), "grip_w": round(float(np.sum(frame["gripper_state"])), 4)}
        return [float(v) for v in self.cmd[:6]] + [float(self.grip)]

    def _refine(self, frame, ct):
        try:
            bs = self._blobs(frame, "front")
        except Exception:
            return
        near = [b for b in bs if CONT_Z[0] < b["ztop"] < CONT_Z[1] and np.linalg.norm(b["xy"] - ct.xy) < 0.025]
        if near:
            b = min(near, key=lambda b: np.linalg.norm(b["xy"] - ct.xy))
            yaw = None
            if len(b["top_pts"]) >= 25:
                yaw, wh = pc.square_yaw(b["top_pts"])
                if wh is None or not (0.015 < min(wh) and max(wh) < 0.08):
                    yaw = None
            ct.add(b["xy"], self.t, None, "front", yaw, b["ztop"])

    def _clear_yaw(self, ct, yaw):
        """Square knob: yaw and yaw +- pi/2 grasp equally; choose the one whose open fingers are farther from the
        neighbouring containers (dense hard layouts). Stays within [-pi/2, pi/2] (wrist joint range)."""
        others = [o.xy for o in self.conts if o.nobs >= 5 and np.linalg.norm(o.xy - ct.xy) > 0.03]
        if not others:
            return yaw
        others = np.array(others)
        def clearance(y):
            fa = np.array([np.sin(y), -np.cos(y)])
            f = np.array([ct.xy + FINGER_R * fa, ct.xy - FINGER_R * fa])
            return float(np.min(np.linalg.norm(f[:, None] - others[None], axis=2)))
        alt = yaw + np.pi / 2 if yaw < 0 else yaw - np.pi / 2
        c0, c1 = clearance(yaw), clearance(alt)
        self.dbg_clear = [round(c0, 3), round(c1, 3)]
        return (c0 < 0.045 and c1 > c0 + 0.008)

    def _yaw_for(self, ct):
        y = ct.yaw()
        if y is None:
            return 0.0
        if getattr(self, "branch_k", None) != self.k:
            self.branch_k = self.k
            self.branch_alt = self._clear_yaw(ct, y)
        if self.branch_alt:
            return y + np.pi / 2 if y < 0 else y - np.pi / 2
        return y

    def _pick(self, frame, eef):
        if self.k >= len(self.plan):
            self.phase = "done"; return
        ct = self.plan[self.k]
        last = self.k == len(self.plan) - 1
        xy = ct.xy + XY_OFFSET
        yaw = self._yaw_for(ct)
        s = self.sub
        if s == "goto":
            self.grip = 1.0
            tgt = [xy[0], xy[1], HOVER_Z]
            done = self._move(tgt, yaw)
            if done and self._reached(eef, tgt, 0.008):
                self._set_sub("settle")
        elif s == "settle":
            self._refine(frame, ct)
            xy = ct.xy + XY_OFFSET; yaw = self._yaw_for(ct)
            self._move([xy[0], xy[1], HOVER_Z], yaw)
            if self.t - self.sub_t0 >= 4:
                self.grasp_xy = xy.copy(); self.grasp_yaw = yaw
                zt = float(np.median(ct.ztops)) if ct.ztops else KNOB_TOP
                self.grasp_z = zt - (KNOB_TOP - GRASP_Z); self.place_z = zt - (KNOB_TOP - PLACE_Z)
                self._set_sub("down")
        elif s == "down":
            tgt = [*self.grasp_xy, self.grasp_z]
            done = self._move(tgt, self.grasp_yaw)
            if done and (self._reached(eef, tgt, 0.006) or self.t - self.sub_t0 > 40):
                self._set_sub("close")
        elif s == "close":
            self.grip = -1.0
            if self.t - self.sub_t0 >= 8:
                w = float(np.sum(frame["gripper_state"]))
                # holding the knob leaves the fingers ~0.037 apart (demos); ~0 means we missed it
                if w < 0.012 and getattr(self, "retries", 0) < 2:
                    self.retries = getattr(self, "retries", 0) + 1
                    self._set_sub("retry_open")
                else:
                    self._set_sub("lift")
        elif s == "retry_open":
            self.grip = 1.0
            if self.t - self.sub_t0 >= 6:
                tgt = [*self.grasp_xy, HOVER_Z]
                if self._move(tgt, self.grasp_yaw):
                    self._set_sub("settle")
        elif s == "lift":
            tgt = [*self.grasp_xy, HOVER_Z]
            done = self._move(tgt, self.grasp_yaw)
            # knob held -> fingers stay ~0.037 apart (demos); ~0 means the container slipped out: re-grasp
            if float(np.sum(frame["gripper_state"])) < 0.012 and getattr(self, "retries", 0) < 2 \
                    and self.t - self.sub_t0 > 2:
                self.retries = getattr(self, "retries", 0) + 1
                self._set_sub("retry_open")
                return
            if done and (self._reached(eef, tgt, 0.008) or self.t - self.sub_t0 > 40):
                if last:
                    self._set_sub("hold_last")
                else:
                    self._set_sub("lower")
        elif s == "hold_last":
            if self.t - self.sub_t0 > 30:
                self.k += 1; self.phase = "done"
        elif s == "lower":
            tgt = [*self.grasp_xy, self.place_z]
            done = self._move(tgt, self.grasp_yaw)
            if done and (self._reached(eef, tgt, 0.008) or self.t - self.sub_t0 > 40):
                self._set_sub("release")
        elif s == "release":
            self.grip = 1.0
            if self.t - self.sub_t0 >= 8:
                self._set_sub("up")
        elif s == "up":
            tgt = [*self.grasp_xy, HOVER_Z]
            done = self._move(tgt, self.grasp_yaw)
            if done and (self._reached(eef, tgt, 0.01) or self.t - self.sub_t0 > 40):
                self.k += 1; self.retries = 0; self._set_sub("goto")

    def debug_state(self) -> dict:
        return self.dbg
