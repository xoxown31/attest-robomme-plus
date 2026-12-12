"""VideoUnmask controller: remember which container hides which coloured cube (from the conditioning video), then
pick up the containers in the order the task sentence gives. See NOTES.md / TOOLS.md for the evidence of every number."""
import numpy as np

import perception as PC

# ---- measured from the demonstrations (TOOLS.md) ----
HOVER_Z = 0.20        # expert travel / hover TCP height (0.199-0.202 in all demos)
GRASP_DZ = 0.010      # expert grasp TCP z = container top z - 0.010 (0.058..0.065 vs top 0.072..0.073)
GRASP_DX = -0.0066    # expert grasp x = wrist top-face centroid x - 0.0066 (12 grasps, sd ~0.001)
PUT_DZ = 0.0          # put back down at the grasp height (+ small margin below)
PUT_EXTRA = 0.008     # expert releases ~0.007-0.01 above its grasp height
CLOSE_WAIT = 8        # fingers settle in ~6 steps after a close command
OPEN_WAIT = 8
STEP = 0.011          # max translation per control step (expert peak ~0.016 m/step)
YAW_STEP = 0.06       # max yaw change per step (expert ~0.03-0.04 rad/step)
X_MAX = 0.15          # keep clear of the tall pillars at x >= 0.186 (perceptual variation in demo1/2)
EMPTY_W = 0.012       # finger width sum below which the grasp missed (holding a container: 0.0366)


def _fold(y):
    return (y + np.pi / 4) % (np.pi / 2) - np.pi / 4


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.order = PC.parse_goal(task_goal)
        self.targets = []
        self.phase = "init"
        self.log = {}

    # ------------------------------------------------------------------ video memory
    def start(self, video: dict) -> None:
        n = len(video["front_rgb"])
        self.home = np.asarray(video["eef_state"][-1], float)
        self.rpy = self.home[3:6].copy()
        self.rpy[2] = 0.0
        # colour/brightness normalisation per camera from the neutral container tops in the last video frame
        try:   # container-top height of this episode -> height band used by all container-top tools
            self.ztop = PC.estimate_top_z([PC.world_map(video[c + "_depth_mm"][n - 1], video[c + "_intrinsic"],
                                                        video[c + "_extrinsic"][n - 1]) for c in ("wrist", "front")])
        except Exception:
            self.ztop = 0.072
        PC.set_band(self.ztop)
        self.hover_z = max(HOVER_Z, self.ztop + 0.128)   # demos: hover 0.20 = top 0.072 + 0.128
        self.gains = self._gains(video, n)
        dets = []
        for t in range(n):
            Ps = {}
            for cam in ("front", "wrist"):
                try:
                    Ps[cam] = PC.world_map(video[cam + "_depth_mm"][t], video[cam + "_intrinsic"], video[cam + "_extrinsic"][t])
                except Exception:
                    pass
            G = None
            for P in Ps.values():   # container tops seen by either camera at this frame
                g = PC.top_grid(P); G = g if G is None else np.maximum(G, g)
            for cam, P in Ps.items():
                try:
                    for c, p, k in PC.cube_detections(PC.apply_gains(video[cam + "_rgb"][t], self.gains[cam]), None, None, None,
                                                      P=P, G=G):
                        dets.append((t, c, p, k))
                except Exception:
                    pass
        cubes = [c for c in PC.cluster_detections(dets) if c["n"] >= 3]
        self.cubes = cubes
        # containers visible at execution start (wrist camera at home sees the whole table from above)
        clouds = lambda t: [PC.world_map(video[c + "_depth_mm"][t], video[c + "_intrinsic"], video[c + "_extrinsic"][t])
                            for c in ("wrist", "front")]
        conts = PC.container_blobs(clouds(n - 1))
        self.containers = conts
        # track container tops through the video so a container that moves after covering its cube is followed
        moved = {}
        try:
            per = [PC.container_blobs(clouds(t)) for t in range(n)]
            tracks = [tr for tr in PC.track_blobs(per) if len(tr["t"]) >= 3]
            for ci, cb in enumerate(cubes):
                best = None
                for tr in tracks:
                    for tt, xy in zip(tr["t"], tr["xy"]):
                        if cb["t_last"] - 5 <= tt <= cb["t_last"] + 40:
                            dd = np.linalg.norm(xy - cb["xy"])
                            if dd < 0.04 and (best is None or dd < best[0]):
                                best = (dd, tr)
                if best is not None:
                    tr = best[1]
                    if tr["t"][-1] >= n - 3:   # track alive at the end of the video -> its final position
                        moved[ci] = np.mean(tr["xy"][-3:], 0)
        except Exception:
            moved = {}
        self.moved = moved
        # each cube -> nearest container top (<= 4 cm); one colour per container (largest pixel weight)
        slots = []   # dict(xy, weights{colour: w})
        for ci, cb in enumerate(cubes):
            xy = moved.get(ci, cb["xy"]).copy()
            if conts:
                dd = [np.linalg.norm(c - xy) for c in conts]
                j = int(np.argmin(dd))
                if dd[j] < 0.04:
                    xy = conts[j].copy()
            s = next((s for s in slots if np.linalg.norm(s["xy"] - xy) < 0.02), None)
            if s is None:
                s = {"xy": xy, "w": {}}; slots.append(s)
            s["w"][cb["colour"]] = s["w"].get(cb["colour"], 0) + cb["w"]
        tg = []
        counts = PC.goal_counts(self.task_goal)
        for s in slots:
            s["colour"] = max(s["w"], key=s["w"].get)
        for colour in self.order:
            mine = sorted([s for s in slots if s["colour"] == colour], key=lambda s: -s["w"][colour])
            if counts.get(colour) == 1:   # sentence names exactly one: keep the strongest detection
                mine = mine[:1]
            for s in mine:
                tg.append({"colour": colour, "xy": s["xy"], "mem": s["xy"].copy()})
        # fallback for a goal colour never seen (e.g. strong colour cast shifted its hue into a neighbouring class):
        # use the slots of the nearest non-goal hue class. Without this the episode fails anyway.
        for colour in self.order:
            if any(t["colour"] == colour for t in tg):
                continue
            i = PC.COLORS.index(colour); L = len(PC.COLORS)
            for d in (1, -1):
                alt = PC.COLORS[(i + d) % L]
                cand = [s for s in slots if s["colour"] == alt and alt not in self.order]
                if cand:
                    for s in cand:
                        tg.append({"colour": colour, "xy": s["xy"], "mem": s["xy"].copy(), "fallback": alt})
                    break
        # within one colour: nearest-first from the previous target
        out = []; cur = self.home[:2].copy()
        for colour in self.order:
            grp = [t for t in tg if t["colour"] == colour]
            while grp:
                j = int(np.argmin([np.linalg.norm(t["xy"] - cur) for t in grp]))
                t = grp.pop(j); out.append(t); cur = t["xy"]
        self.targets = out
        self.ti = 0
        self.phase = "goto"
        self.pose = self.home[:6].copy()
        self.pose[3:6] = self.rpy
        self.pose[5] = self.home[5]
        self.grip = 1.0
        self.wait = 0
        self.retries = 0
        self.log = {"order": self.order, "ztop": round(float(self.ztop), 4), "chroma_src": getattr(self, "chroma_src", None), "gains": {k: [round(float(x), 2) for x in v] for k, v in self.gains.items()}, "cubes": [(c["colour"], [round(float(v), 3) for v in c["xy"]], c["n"]) for c in cubes],
                    "targets": [(t["colour"], [round(float(v), 3) for v in t["xy"]], t.get("fallback")) for t in out]}

    def _gains(self, video, n):
        """Per-camera RGB gains. Chroma: robot hand in the front view (neutral in all demos), unless the container tops
        are neutral while the hand is clearly coloured (then containers). A global cast tints both references. Brightness: brightest
        channel of the corrected container tops -> 190 (demo container tops 136..191 front, 157..225 wrist)."""
        refs = {}
        try:
            hs = []
            for t in np.linspace(0, n - 1, 6).astype(int):
                Pf = PC.world_map(video["front_depth_mm"][t], video["front_intrinsic"], video["front_extrinsic"][t])
                h = PC.hand_ref(video["front_rgb"][t], Pf, video["eef_state"][t][:2])
                if h is not None:
                    hs.append(h)
            refs["hand"] = np.median(hs, 0) if hs else None
        except Exception:
            refs["hand"] = None
        cont = {}
        for cam in ("front", "wrist"):
            try:
                Pl = PC.world_map(video[cam + "_depth_mm"][n - 1], video[cam + "_intrinsic"], video[cam + "_extrinsic"][n - 1])
                cont[cam] = PC.container_ref(video[cam + "_rgb"][n - 1], Pl)
            except Exception:
                cont[cam] = None
        h = refs["hand"]
        # prefer the hand; use the containers only if they are neutral while the hand is clearly coloured (recoloured robot)
        use_hand = h is not None and not (cont["front"] is not None and PC.chroma_dist(cont["front"]) < 1.15
                                          and PC.chroma_dist(h) > 1.3)
        self.chroma_src = "hand" if use_hand else "containers"
        gains = {}
        for cam in ("front", "wrist"):
            ref = h if use_hand else cont[cam]
            g = np.ones(3) if ref is None else np.maximum(ref, 1.0).mean() / np.maximum(ref, 1.0)
            if cont[cam] is not None:
                g = g * 190.0 / max(float((cont[cam] * g).max()), 1.0)
            gains[cam] = np.clip(g, 0.5, 4.0)
        return gains

    # ------------------------------------------------------------------ motion helpers
    def _move_towards(self, target, step=STEP):
        d = target[:3] - self.pose[:3]
        L = np.linalg.norm(d)
        if L > step:
            d = d / L * step
        self.pose[:3] += d
        dy = target[5] - self.pose[5]
        self.pose[5] += np.clip(dy, -YAW_STEP, YAW_STEP)
        return L < 0.002 and abs(dy) < 0.01

    def _out(self):
        p = self.pose.copy()
        p[0] = min(p[0], X_MAX)
        return [float(v) for v in p] + [float(self.grip)]

    def _refine(self, frame, xy):
        P = PC.world_map(frame["wrist_depth_mm"], frame["wrist_intrinsic"], frame["wrist_extrinsic"])
        r = None
        c = np.asarray(xy, float)
        for rad in (0.04, 0.032, 0.032):
            rr = PC.container_top(P, c, radius=rad)
            if rr is None:
                break
            r = rr; c = rr[0]
        return r

    # ------------------------------------------------------------------ control
    def act(self, frame: dict):
        try:
            return self._act(frame)
        except Exception as e:  # never crash: hold pose
            self.log["err"] = repr(e)[:200]
            return self._out()

    def _act(self, frame):
        eef = np.asarray(frame["eef_state"], float)
        width = float(np.sum(frame["gripper_state"]))
        if self.ti >= len(self.targets):
            self.phase = "done"
            tgt = self.pose.copy(); tgt[2] = self.hover_z
            self._move_towards(tgt)
            return self._out()
        T = self.targets[self.ti]
        ph = self.phase
        if ph == "goto":       # rise to hover height, then travel above the target
            self.grip = 1.0
            if self.pose[2] < self.hover_z - 0.005:
                tgt = self.pose.copy(); tgt[2] = self.hover_z; tgt[5] = 0.0
                self._move_towards(tgt)
            else:
                tgt = self.pose.copy(); tgt[:2] = T["xy"]; tgt[2] = self.hover_z; tgt[5] = T.get("yaw", self.pose[5])
                if self._move_towards(tgt):
                    self.phase = "settle"; self.wait = 4
        elif ph == "settle":   # let the arm settle, then measure the container from the wrist camera
            self.wait -= 1
            if self.wait <= 0 and np.linalg.norm(eef[:2] - self.pose[:2]) < 0.006:
                r = self._refine(frame, T["xy"])
                T["meas"] = T.get("meas", 0) + 1
                if r is not None:
                    c, ztop, yaw, npts = r
                    if np.linalg.norm(c - T["mem"]) > 0.03:   # drifted to a neighbouring container: keep memory xy
                        c = T["mem"].copy()
                    moved = np.linalg.norm(c - T["xy"])
                    T["xy"] = c.copy(); T["ztop"] = ztop; T["yaw"] = float(_fold(yaw))
                    if moved > 0.01 and T["meas"] < 4:
                        self.phase = "goto"; return self._out()
                    self.phase = "align"
                elif T["meas"] >= 3:
                    T.setdefault("ztop", self.ztop); T.setdefault("yaw", 0.0); self.phase = "align"
                else:
                    self.wait = 3
            elif self.wait < -40:
                self.phase = "align"; T.setdefault("ztop", self.ztop); T.setdefault("yaw", 0.0)
        elif ph == "align":
            gx = np.array([T["xy"][0] + GRASP_DX, T["xy"][1], self.hover_z, 0, 0, T["yaw"]])
            if self._move_towards(gx):
                self.phase = "descend"
        elif ph == "descend":
            gz = max(T["ztop"] - GRASP_DZ, 0.02)
            g = np.array([T["xy"][0] + GRASP_DX, T["xy"][1], gz, 0, 0, T["yaw"]])
            if self._move_towards(g, step=0.009) and abs(eef[2] - gz) < 0.006:
                self.phase = "close"; self.wait = CLOSE_WAIT
            elif self._move_towards(g, step=0.009):
                self.wait = getattr(self, "wait", 0) - 1
                if self.wait < -15:
                    self.phase = "close"; self.wait = CLOSE_WAIT
        elif ph == "close":
            self.grip = -1.0
            self.wait -= 1
            if self.wait <= 0:
                self.phase = "lift"
        elif ph == "lift":
            tgt = self.pose.copy(); tgt[2] = self.hover_z
            if self._move_towards(tgt) and abs(eef[2] - self.hover_z) < 0.01:
                if width < EMPTY_W and self.retries < 2:   # missed: measure again and retry
                    self.retries += 1; self.grip = 1.0; self.phase = "settle"; self.wait = 6; T["meas"] = 0
                else:
                    self.phase = "lower"; self.wait = 0
        elif ph == "lower":
            gz = max(T["ztop"] - GRASP_DZ, 0.02) + PUT_EXTRA
            tgt = self.pose.copy(); tgt[2] = gz
            if self._move_towards(tgt, step=0.009):
                self.wait += 1
                if abs(eef[2] - gz) < 0.006 or self.wait > 15:
                    self.phase = "open"; self.wait = OPEN_WAIT
        elif ph == "open":
            self.grip = 1.0
            self.wait -= 1
            if self.wait <= 0:
                self.ti += 1; self.retries = 0
                self.phase = "goto"
        return self._out()

    def debug_state(self) -> dict:
        d = {"phase": self.phase, "ti": getattr(self, "ti", 0), "n_targets": len(self.targets)}
        if self.targets and getattr(self, "ti", 0) < len(self.targets):
            T = self.targets[self.ti]
            d["target"] = [T["colour"]] + [round(float(v), 3) for v in T["xy"]] + [round(float(T.get("yaw", 0)), 3)]
        if self.log.get("err"):
            d["err"] = self.log["err"]
        return d
