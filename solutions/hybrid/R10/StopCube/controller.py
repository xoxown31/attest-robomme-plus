"""StopCube controller (see NOTES.md).
1. Perception from front depth: per-pixel static height map (running min) -> static objects (button = tallest,
   target = flat object the cube passes through); cube = pixels standing above the static map.
2. Arrival counter on the cube-target distance (hysteresis), N parsed from the goal.
3. Robot: close gripper, move to hover above the button cap, wait. When the next arrival is the N-th, predict its time
   by phase-matching the cube state to the previous cycle; trigger the descent so that the fitted TCP model says the
   button registers at the predicted arrival.
"""
import numpy as np
import sclib as S

HOVER_DZ = 0.027          # hover TCP height above cap top (0.033 + 0.027 = 0.06): short, predictable press latency
VMAX = 0.03                # m/step approach speed (demo approach peaks ~0.025 m/step)
ACC = 0.003
PRE_Z = 0.30              # pre-descent height while the scene is still being parsed
AIM_OFFSET = 0.0          # steps added to the aimed press time (0 = aim at the predicted arrival)
K_STATIC = 8              # frames before the static map is trusted


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.N = S.parse_count(task_goal)

    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = self.home[:3].copy()
        self.speed = 0.0
        self.Hs = None
        self.clouds = []          # first frames (for retro processing)
        self.track = []
        self.t = -1
        self.nstep = 0
        self.mt = S.MultiTracker()
        self.vtarget = None; self.vtries = 0; self.vlast = -100; self.last_rgb = None
        self.blob_hist = []
        self.button = None; self.target = None; self.objs = []
        self.hover = None
        self.triggered = None
        self.press_i = None
        self.tnext = None; self.method = ""; self.preds = []
        self.count = 0; self.inprog = False; self.arr = []; self.pred_count = -1
        self.zth = 0.036
        # use video frames to initialise the static map (if a conditioning video exists, it is the same camera)
        try:
            P = S.cloud(video["front_depth_mm"][-1], video["front_intrinsic"], video["front_extrinsic"][-1])
            self.Hs = P[..., 2].copy()
        except Exception:
            self.Hs = None

    # ---------------- perception ----------------
    def _perceive(self, frame):
        P = S.cloud(frame["front_depth_mm"], frame["front_intrinsic"], frame["front_extrinsic"])
        z = P[..., 2]
        eef = np.asarray(frame["eef_state"], float)
        zc = z.copy()
        # pixels near the robot TCP (when low) are not used for the static map
        if eef[2] < 0.25:
            near = np.hypot(P[..., 0] - eef[0], P[..., 1] - eef[1]) < 0.08
            zc[near] = np.nan
        if self.Hs is None:
            self.Hs = zc.copy()
        else:
            with np.errstate(invalid="ignore"):
                self.Hs = np.fmin(self.Hs, zc)
        self.lastP = P
        self.last_rgb = frame.get("front_rgb")
        if self.t < K_STATIC:
            self.clouds.append((P, eef, frame.get("front_rgb")))
            if self.t == K_STATIC - 1:
                self._update_objects(P)
                for i, (Pi, ei, ri) in enumerate(self.clouds):
                    bl = S.find_blobs(Pi, self.Hs, ei[:2], ei[2], rgb=ri)
                    self.blob_hist.append([b[0] for b in bl])
                    self.mt.update(i, bl)
                self.clouds = []
                self._select_cube()
        else:
            if self.t % 10 == 0 and (self.button is None or self.triggered is None):
                self._update_objects(P)
            bl = S.find_blobs(P, self.Hs, eef[:2], eef[2], rgb=frame.get("front_rgb"))
            self.blob_hist.append([b[0] for b in bl])
            self.mt.update(self.t, bl)
            self._select_cube()

    def _select_cube(self):
        """Cube track = moving-blob track passing the target most often (robust to moving distractors), stitched with
        its own fragments (long tracks that do not overlap it in time), gaps filled with blobs owned by no other track."""
        tgt = None if self.target is None else self.target["xy"]
        best = self.mt.best_track(tgt)
        T = self.t + 1

        def arr(tr):
            a = self.mt.array(tr)
            if len(a) < T:
                a = np.vstack([a, np.full((T - len(a), 2), np.nan)])
            return a[:T]
        if best is None:
            self.track = [np.array([np.nan, np.nan]) for _ in range(T)]
            return
        a = arr(best).copy()
        occ = np.isfinite(a).all(1)
        longs = [tr for tr in self.mt.tracks if tr is not best and tr["n"] >= 10]
        others = []
        for tr in sorted(longs, key=lambda tr: -tr["n"]):
            b = arr(tr); ob = np.isfinite(b).all(1)
            if np.sum(ob & occ) <= 2:
                a[ob & ~occ] = b[ob & ~occ]; occ |= ob       # a fragment of the same object
            else:
                others.append(b)                           # a different (simultaneously visible) object
        ref = tgt
        for i in range(min(T, len(self.blob_hist))):
            if occ[i] or not self.blob_hist[i]:
                continue
            cand = [b for b in self.blob_hist[i]
                    if not any(np.isfinite(o[i]).all() and np.linalg.norm(o[i] - b) < 1e-6 for o in others)]
            if not cand:
                continue
            if ref is None:
                a[i] = cand[0]
            else:
                a[i] = min(cand, key=lambda b: float(np.linalg.norm(b - ref)))
        self.track = list(a)

    def _update_objects(self, P):
        objs = S.static_objects(self.Hs, P)
        self.objs = objs
        if not objs:
            return
        if self.button is None:
            # button: two-level shape (base plateau at half height: f_mid 0.45-0.53 vs cube 0.09, target <0.07),
            # tie-break by height
            tall = [o for o in objs if o["zmax"] > 0.02] or objs
            b = max(tall, key=lambda o: (o["f_mid"] > 0.25, o["zmax"]))
            self.button = {"top_xy": b["top_xy"].copy(), "zmax": b["zmax"]}
            self.zth = b["zmax"] + S.PRESS_ABOVE_CAP
        rest = [o for o in objs if np.linalg.norm(o["top_xy"] - self.button["top_xy"]) > 0.03]
        if self.vtarget is not None:
            self.target = {"xy": self.vtarget.copy(), "radius": 0.03, "src": "sam"}
            return
        if not rest or self._depth_target_suspect():
            self._vision_target(P)
            if self.vtarget is not None:
                self.target = {"xy": self.vtarget.copy(), "radius": 0.03, "src": "sam"}
            return
        # target = static object that some long moving track passes closest to
        arrs = [self.mt.array(tr) for tr in self.mt.tracks if tr["n"] >= 10]
        arrs = [a[np.isfinite(a).all(1)] for a in arrs]
        arrs = [a for a in arrs if len(a)]
        if arrs:
            def closest(o):
                return min(float(np.min(np.linalg.norm(a - o["xy"], axis=1))) for a in arrs)
            tgt = min(rest, key=closest)
        else:
            tgt = min(rest, key=lambda o: o["zmax"])
        self.target = {"xy": tgt["xy"].copy(), "radius": tgt["radius"]}

    def _depth_target_suspect(self):
        # the cube has been tracked for a long time but never visited the depth target
        return (self.target is not None and self.target.get("src") != "sam" and self.t >= 120 and self.count == 0
                and np.isfinite(np.array(self.track)).all(1).sum() > 60)

    def _vision_target(self, P):
        """Fallback (TOOLS.md): SAM3 text segmentation of a flat target ('target' / 'bullseye')."""
        if self.vtarget is not None or self.vtries >= 4 or (self.t - self.vlast) < 20:
            return
        self.vtries += 1; self.vlast = self.t
        try:
            import vision
        except Exception:
            return
        best = None
        for q in ("target", "bullseye"):
            try:
                res = vision.segment(self.last_rgb, text=q, threshold=0.25, timeout=3)
            except Exception:
                continue
            for r in res:
                pts = P[r["mask"]]
                pts = pts[np.isfinite(pts).all(1)]
                if len(pts) < 10 or np.median(pts[:, 2]) > 0.02:
                    continue
                xy = pts[:, :2].mean(0)
                if self.button is not None and np.linalg.norm(xy - self.button["top_xy"]) < 0.05:
                    continue
                if best is None or r["score"] > best[0]:
                    best = (r["score"], xy)
        if best is not None:
            self.vtarget = best[1]

    # ---------------- control ----------------
    def act(self, frame):
        self.t = int(frame.get("control_step", self.t + 1)) if "control_step" in frame else self.t + 1
        # keep the internal index contiguous with stored track
        self.t = self.nstep
        self.nstep += 1
        try:
            self._perceive(frame)
        except Exception:
            pass
        T = self.t + 1
        if len(self.track) < T:
            self.track = list(self.track) + [np.array([np.nan, np.nan])] * (T - len(self.track))
        t = self.t
        eef = np.asarray(frame["eef_state"], float)

        if self.button is not None and self.hover is None:
            xy = self.button["top_xy"] + S.BUTTON_XY_OFFSET
            self.hover = np.array([xy[0], xy[1], self.button["zmax"] + HOVER_DZ])

        if self.target is not None and t >= K_STATIC:
            tr = np.array(self.track)
            self.arr, self.inprog = S.arrivals(tr, self.target["xy"])
            self.count = len(self.arr)
            if self.triggered is None:
                self._maybe_trigger(tr, t, eef)

        # ---- pose command ----
        if self.triggered is not None:
            i = t - self.triggered
            z = max(self.trig_z - 0.01 * (i + 1), 0.01)
            self.cmd = np.array([self.cmd[0], self.cmd[1], z])
        else:
            goal = self.hover if self.hover is not None else np.array([self.home[0], self.home[1], PRE_Z])
            d = goal - self.cmd
            dist = float(np.linalg.norm(d))
            vmax_brake = np.sqrt(2 * ACC * dist)
            self.speed = min(self.speed + ACC, VMAX, vmax_brake, dist)
            if dist > 1e-9:
                self.cmd = self.cmd + d / dist * self.speed
        return [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]),
                float(self.home[3]), float(self.home[4]), float(self.home[5]), -1.0]

    def _maybe_trigger(self, tr, t, eef):
        need = self.N - 1
        if self.count >= self.N and self.inprog and self.hover is not None \
                and np.linalg.norm(self.cmd[:2] - self.hover[:2]) < 0.012:
            # already inside the N-th arrival (late): press now, best effort
            self.triggered = t; self.trig_z = float(self.cmd[2]); self.press_i = -1; self.method = "late"
            return
        if self.count < need or self.inprog:
            return
        tn, method = S.predict_next(tr, self.arr, t, self.target["xy"], self.inprog)
        if tn is None and self.tnext is not None and self.tnext > t and self.pred_count == self.count:
            tn, method = self.tnext, "held"   # cube not visible this step: keep the last prediction
        self.method = method
        if tn is None:
            return
        self.pred_count = self.count
        self.preds.append(tn)
        tn_s = float(self.preds[-1])
        self.tnext = tn_s
        z0 = self.cmd[2]
        vz = 0.0
        i = S.press_steps(z0, vz, self.zth)
        over_button = self.hover is not None and np.linalg.norm(self.cmd[:2] - self.hover[:2]) < 0.012
        if not over_button:
            return
        t_press = t + i + 1
        if t_press >= tn_s - 0.5 + AIM_OFFSET:
            self.triggered = t
            self.trig_z = float(self.cmd[2])
            self.press_i = i

    def debug_state(self) -> dict:
        tr = self.track[-1] if self.track else None
        return {"t": self.t, "N": self.N, "count": self.count, "inprog": bool(self.inprog),
                "tnext": None if self.tnext is None else round(float(self.tnext), 2), "method": self.method,
                "trig": self.triggered, "press_i": self.press_i,
                "cube": None if tr is None or not np.isfinite(tr).all() else [round(float(v), 3) for v in tr],
                "target": None if self.target is None else [round(float(v), 3) for v in self.target["xy"]],
                "button": None if self.button is None else [round(float(v), 3) for v in self.button["top_xy"]] + [round(self.button["zmax"], 3)],
                "arr": [round(float(a), 1) for a in self.arr[-3:]]}
