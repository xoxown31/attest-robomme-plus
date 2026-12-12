"""VideoRepick controller.

start(): find the pick/release in the conditioning video from the robot's own gripper/TCP state, then track all objects
in world xy (fused front+wrist depth occupancy, Hungarian multi-object tracker) from the release to the last video frame.
act(): state machine: pick target -> place back -> watch where it settles -> pick again -> place -> press button.
Each grasp is refined with the wrist camera from a hover pose (top-surface centroid + measured offset, min-width yaw).
"""
import numpy as np

import perception as P
import tracker as TR

HOVER_Z = 0.15
WATCH_Z = 0.20
WRIST_OFF = np.array([0.007, 0.001])   # wrist top-centroid minus expert TCP at grasp, measured on 9 demo grasps
GRASP_BELOW_TOP = 0.016                # expert TCP z at close = object top (0.040) - 0.011..0.021
MAX_STEP = 0.010
MAX_YAW_STEP = 0.05


def wrap_half(a):
    """Gripper is symmetric under pi: map yaw to [-pi/2, pi/2)."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def min_width_angle(xy):
    th = np.linspace(0, np.pi, 90, endpoint=False)
    pr = (xy - xy.mean(0)) @ np.stack([np.cos(th), np.sin(th)])
    w = np.percentile(pr, 97, axis=0) - np.percentile(pr, 3, axis=0)
    return float(th[np.argmin(w)]), float(w.min()), float(w.max())


NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
ORD = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}


def parse_goal(goal):
    """Repetitions, whether to press a button, which pick of the video (ordinal) from the task sentence.
    Demo sentences: '... pick up and place down the same object twice, finally press the button to stop' -> (2, True, None)."""
    import re
    g = goal.lower()
    reps = 2
    m = re.search(r"\b(once|twice|thrice|(\d+|one|two|three|four|five)\s+times)\b", g)
    if m:
        w = m.group(1)
        reps = {"once": 1, "twice": 2, "thrice": 3}.get(w)
        if reps is None:
            n = m.group(2)
            reps = int(n) if n.isdigit() else NUM[n]
    reps = int(np.clip(reps, 1, 5))
    button = ("button" in g) or ("press" in g)
    m = re.search(r"\b(first|second|third|fourth|last)\s+(object|one|item|thing|picked|block|cube|time)", g) or \
        re.search(r"picked\s+up\s+(first|second|third|fourth|last)\b", g)
    which = ORD[m.group(1)] if m else None
    return reps, button, which


def pick_events(gw, T):
    """[(t_pick, t_release)] from the finger width: holding = partly closed (0.0005-0.035 m), release = reopen > 0.038."""
    ev = []; t = 0
    while t < T:
        if 0.0005 < gw[t] < 0.035:
            tp = t
            after = np.where((np.arange(T) > tp) & (gw > 0.038))[0]
            if not len(after):
                break
            ev.append((int(tp), int(after[0]))); t = int(after[0]) + 1
        else:
            t += 1
    return ev


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.dbg = {}
        try:
            self.reps, self.press_button, self.which = parse_goal(task_goal)
        except Exception:
            self.reps, self.press_button, self.which = 2, True, None
        self.dbg.update(reps=self.reps, button_goal=self.press_button, which=self.which)

    # ------------------------------------------------------------------ video
    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.K = {c: video[f"{c}_intrinsic"] for c in ("front", "wrist")}
        T = len(video["front_rgb"])
        eef = np.asarray(video["eef_state"], float); gw = np.asarray(video["gripper_state"], float).mean(1)
        # pick = gripper partly closed (holding) while low; release = first reopen after it
        evs = pick_events(gw, T)
        t_rel = None; t_pick = None
        if evs:
            j = 0 if self.which is None else self.which
            j = int(np.clip(j, -len(evs), len(evs) - 1))
            t_pick, t_rel = evs[j]
        self.dbg["n_picks_video"] = len(evs)
        if t_rel is None:
            t_rel = int(np.argmin(eef[:, 2])); t_pick = t_rel
        rel_xy = eef[t_rel, :2].copy()
        up = np.where((np.arange(T) > t_rel) & (eef[:, 2] > 0.12))[0]
        t0 = int(up[0]) if len(up) else min(t_rel + 5, T - 1)
        self.dbg.update(T=T, t_pick=t_pick, t_rel=t_rel, t_track0=t0, rel_xy=rel_xy.round(3).tolist())
        # button + static structures
        idx_all = np.arange(T)
        sidx = idx_all[:: max(1, T // 50)]
        stat = TR.static_mask(video, sidx)
        zs = np.zeros((P.NX, P.NY)); tall_any = np.zeros((P.NX, P.NY), bool)
        for t in sidx[::3]:
            o, tl, z = P.height_occ(video, t)
            zs = np.maximum(zs, z)
            if t >= t0 and eef[t, 2] > 0.12:   # robot hovering high: only ground-standing structures reach the tall band
                tall_any |= tl
        lab, n = P.ndimage.label(P.ndimage.binary_closing(stat, iterations=2) & stat | stat, structure=np.ones((3, 3), bool))
        best = None
        for i in range(1, n + 1):
            m = lab == i
            if (m & P.ndimage.binary_dilation(tall_any, iterations=2)).any():
                continue
            zmax = zs[m].max()
            if not (0.02 < zmax < 0.07):
                continue
            if best is None or m.sum() > best[1]:
                best = (i, m.sum())
        self.exclude = P.ndimage.binary_dilation(tall_any, iterations=1)
        self.button_xy = None
        if best is not None:
            bm = lab == best[0]
            # include nearby static fragments of the same button (cap/base pieces)
            bc = P.cell_xy(*np.nonzero(bm)).mean(0)
            gx, gy = np.meshgrid(np.arange(P.NX), np.arange(P.NY), indexing="ij")
            near = np.hypot(P.X0 + (gx + 0.5) * P.RES - bc[0], P.Y0 + (gy + 0.5) * P.RES - bc[1]) < 0.06
            bm = (stat & near) | bm
            self.exclude = self.exclude | P.ndimage.binary_dilation(bm, iterations=1)
            cap = bm & (zs > 0.025)
            ix, iy = np.nonzero(cap if cap.sum() >= 3 else bm)
            self.button_xy = P.cell_xy(ix, iy).mean(0)
        # track
        tr_idx = idx_all[idx_all >= t0]
        self.target_xy = rel_xy.copy()
        d0 = []
        for j in range(min(len(tr_idx), 30)):
            d0 = TR.occ_detections(video, tr_idx[j], extra_exclude=self.exclude)
            if d0 and min(np.linalg.norm(x["xy"] - rel_xy) for x in d0) < 0.04:
                tr_idx = tr_idx[j:]; break
        if d0:
            a1 = float(np.median([x["n"] for x in d0]))
            xs = [x["xy"] for x in d0]
            ti = int(np.argmin([np.linalg.norm(x - rel_xy) for x in xs]))
            mot = TR.MOT(xs)
            prev = tr_idx[0]
            for t in tr_idx[1:]:
                dets = TR.occ_detections(video, t, extra_exclude=self.exclude, area1=a1)
                mot.step(dets, dt=1.0); prev = t
            self.target_xy = mot.p[ti].copy()
            self.others = [mot.p[i].copy() for i in range(len(xs)) if i != ti]
            self.a1 = a1
            self.dbg.update(n_obj=len(xs), init_target=xs[ti].round(3).tolist())
        else:
            self.a1 = None; self.others = []
        self.dbg.update(target=self.target_xy.round(3).tolist(),
                        button=None if self.button_xy is None else self.button_xy.round(3).tolist())
        # state machine
        self.phase = "goto"; self.cycle = 0; self.cnt = 0
        self.cmd = self.home[:6].copy(); self.cmd[3:] = [np.pi, 0.0, self.home[5]]
        self.grip = 1.0
        self.goal_xy = self.target_xy.copy(); self.goal_yaw = 0.0; self.grasp_z = 0.024
        self.refines = 0; self.watch = []; self.retries = 0

    # --------------------------------------------------------------- helpers
    def _move_towards(self, xyz, yaw=None, max_step=MAX_STEP):
        d = np.asarray(xyz, float) - self.cmd[:3]
        nrm = np.linalg.norm(d)
        if nrm > max_step:
            d = d / nrm * max_step
        self.cmd[:3] = self.cmd[:3] + d
        if yaw is not None:
            dy = (yaw - self.cmd[5] + np.pi) % (2 * np.pi) - np.pi
            self.cmd[5] += np.clip(dy, -MAX_YAW_STEP, MAX_YAW_STEP)
        return nrm

    def _at(self, frame, xyz, tol=0.006):
        return np.linalg.norm(np.asarray(frame["eef_state"][:3]) - np.asarray(xyz)) < tol and np.linalg.norm(self.cmd[:3] - np.asarray(xyz)) < 1e-6

    def _wrist_refine(self, frame, xy, r=0.04, zlo=0.010, zhi=0.075):
        p = P.cam_points(frame["wrist_depth_mm"], frame["wrist_intrinsic"], frame["wrist_extrinsic"])
        m = (p[:, 2] > zlo) & (p[:, 2] < zhi) & (np.linalg.norm(p[:, :2] - xy, axis=1) < r)
        if m.sum() < 30:
            return None
        q = p[m]
        # keep the connected blob nearest xy: cluster in a fine grid
        zt = np.percentile(q[:, 2], 98)
        top = q[q[:, 2] > zt - 0.008]
        c = top[:, :2].mean(0)
        # re-centre once with a tighter radius around the found top centroid
        m2 = m & (np.linalg.norm(p[:, :2] - c, axis=1) < 0.03)
        q2 = p[m2]
        zt = np.percentile(q2[:, 2], 98); top = q2[q2[:, 2] > zt - 0.008]
        c = top[:, :2].mean(0)
        ang, wmin, wmax = min_width_angle(q2[:, :2])
        yaw = wrap_half(ang - np.pi / 2)
        # top-surface ridge: fingers close across it (matches expert yaw within 0.04 rad on all elongated demo grasps)
        rid = q2[q2[:, 2] > zt - 0.003, :2]
        if len(rid) >= 10:
            Cv = np.cov((rid - rid.mean(0)).T); w, V = np.linalg.eigh(Cv)
            el = float(np.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12)))
            if el > 1.3:
                yaw = wrap_half(float(np.arctan2(V[1, 1], V[0, 1])))
            else:
                el = 1.0
        else:
            el = 1.0
        # finger clearance: open fingers occupy 0.035-0.065 m from the centre along the closing direction
        band = (p[:, 2] > 0.008) & (p[:, 2] < zhi)
        oth = p[band & (np.linalg.norm(p[:, :2] - c, axis=1) > 0.03) & (np.linalg.norm(p[:, :2] - c, axis=1) < 0.09), :2] - c
        def hits(y):
            dc = np.array([np.cos(y + np.pi / 2), np.sin(y + np.pi / 2)]); da = np.array([np.cos(y), np.sin(y)])
            al = np.abs(oth @ dc); ac = np.abs(oth @ da)
            return int(((al > 0.028) & (al < 0.075) & (ac < 0.020)).sum())
        h0 = hits(yaw); best = (h0, 0.0, yaw)
        if h0 > 0 and len(oth):
            span = 0.35 if el > 1.3 else np.pi / 2
            for dy in np.linspace(-span, span, 15 if el > 1.3 else 37):
                h = hits(yaw + dy)
                if (h, abs(dy)) < (best[0], abs(best[1])):
                    best = (h, dy, wrap_half(yaw + dy))
        return {"xy": c - WRIST_OFF, "ztop": float(zt), "yaw": best[2], "yaw0": yaw, "hits0": h0, "hits": best[0],
                "wmin": wmin, "wmax": wmax, "n": int(m2.sum())}

    def _exec_dets(self, frame):
        occ, _, _ = P.height_occ(frame, None, ("front", "wrist"))
        ex = P.ndimage.binary_dilation(self.exclude, iterations=1)
        eef = np.asarray(frame["eef_state"], float)
        if eef[2] < 0.12:   # fingers/arm reach the object band near the TCP
            gx = P.X0 + (np.arange(P.NX) + 0.5) * P.RES; gy = P.Y0 + (np.arange(P.NY) + 0.5) * P.RES
            ex = ex | (np.hypot(gx[:, None] - eef[0], gy[None, :] - eef[1]) < 0.06)
        bl = [b for b in P.occ_blobs(occ, exclude=ex) if b["xy"][0] > TR.BASE_XMIN]
        return [b["xy"] for b in bl]

    def _detect_near(self, frame, xy, r=0.08, avoid_others=True):
        dets = self._exec_dets(frame)
        if avoid_others and self.others:
            dets = [d for d in dets if min(np.linalg.norm(d - o) for o in self.others) > 0.025]
        if not dets:
            return None
        ds = [np.linalg.norm(d - xy) for d in dets]
        j = int(np.argmin(ds))
        return dets[j] if ds[j] < r else None

    # ------------------------------------------------------------------- act
    def act(self, frame):
        try:
            return self._act(frame)
        except Exception as e:  # keep moving safely
            self.dbg["err"] = repr(e)[:200]
            return list(self.cmd) + [self.grip]

    def _act(self, frame):
        eef = np.asarray(frame["eef_state"], float); gw = float(np.mean(frame["gripper_state"]))
        ph = self.phase; self.cnt += 1
        if ph == "goto":
            tgt = np.r_[self.goal_xy, HOVER_Z]
            self._move_towards(tgt)
            if self._at(frame, tgt, 0.01):
                self.phase, self.cnt = "refine", 0
        elif ph == "refine":
            tgt = np.r_[self.goal_xy, HOVER_Z]
            self._move_towards(tgt)
            if self.cnt >= 3:
                r = self._wrist_refine(frame, self.goal_xy)
                self.refines += 1
                if r is not None:
                    shift = np.linalg.norm(r["xy"] - self.goal_xy)
                    self.goal_xy = r["xy"]; self.goal_yaw = r["yaw"]
                    self.grasp_z = float(np.clip(r["ztop"] - GRASP_BELOW_TOP, 0.018, 0.06))
                    self.dbg.update(refine=r["xy"].round(3).tolist(), ztop=round(r["ztop"], 3), yaw=round(r["yaw"], 2), hits=[r["hits0"], r["hits"]])
                    if shift > 0.01 and self.refines < 4:
                        self.phase, self.cnt = "goto", 0
                        return list(self.cmd) + [self.grip]
                elif self.refines < 4:
                    self.phase, self.cnt = "watch", 0; self.watch = []; self.last_xy = self.goal_xy.copy(); self.search_r = 0.25
                    return list(self.cmd) + [self.grip]
                self.phase, self.cnt = "rotate", 0
        elif ph == "rotate":
            tgt = np.r_[self.goal_xy, HOVER_Z]
            self._move_towards(tgt, self.goal_yaw)
            if abs((self.goal_yaw - self.cmd[5] + np.pi) % (2 * np.pi) - np.pi) < 1e-3:
                self.phase, self.cnt = "descend", 0
        elif ph == "descend":
            tgt = np.r_[self.goal_xy, self.grasp_z]
            self._move_towards(tgt, self.goal_yaw, max_step=MAX_STEP if self.cmd[2] > 0.08 else 0.006)
            if self._at(frame, tgt, 0.006) or (self.cnt > 60 and np.linalg.norm(self.cmd[:3] - tgt) < 1e-6):
                self.phase, self.cnt = "close", 0
        elif ph == "close":
            self.grip = -1.0
            if self.cnt >= 10:
                self.phase, self.cnt = "lift", 0
        elif ph == "lift":
            tgt = np.r_[self.goal_xy, HOVER_Z]
            self._move_towards(tgt)
            if self.cnt == 8:
                self.dbg["hold_w"] = round(gw, 4)
                if gw < 0.002 and self.retries < 3:   # missed: nothing between the fingers
                    self.retries += 1; self.grip = 1.0
                    self.phase, self.cnt = "lift_search", 0; self.refines = 0
                    return list(self.cmd) + [self.grip]
            if self._at(frame, tgt, 0.015):
                self.phase, self.cnt = "place_down", 0
        elif ph == "lift_search":
            tgt = np.r_[self.goal_xy, WATCH_Z]
            self._move_towards(tgt)
            if self._at(frame, tgt, 0.015):
                self.phase, self.cnt = "watch", 0; self.watch = []; self.last_xy = self.goal_xy.copy(); self.search_r = 0.25
        elif ph == "place_down":
            tgt = np.r_[self.goal_xy, max(self.grasp_z - 0.003, 0.010)]
            self._move_towards(tgt, max_step=MAX_STEP if self.cmd[2] > 0.08 else 0.006)
            if self._at(frame, tgt, 0.008) or (self.cnt > 60 and np.linalg.norm(self.cmd[:3] - tgt) < 1e-6):
                self.phase, self.cnt = "release", 0
        elif ph == "release":
            self.grip = 1.0
            if self.cnt >= 8:
                self.cycle += 1; self.place_xy = self.goal_xy.copy()
                self.phase, self.cnt = "retreat", 0
        elif ph == "retreat":
            tgt = np.r_[self.place_xy, WATCH_Z]
            self._move_towards(tgt)
            if self._at(frame, tgt, 0.015):
                if self.cycle >= self.reps:
                    self.phase, self.cnt = ("to_button" if self.press_button else "done"), 0
                else:
                    self.phase, self.cnt = "watch", 0; self.watch = []; self.last_xy = self.place_xy.copy(); self.search_r = 0.25
        elif ph == "watch":
            self._move_towards(np.r_[self.cmd[:2], WATCH_Z])
            xy = self._detect_near(frame, self.last_xy, r=self.search_r)
            if xy is not None:
                self.last_xy = xy; self.search_r = 0.06
                self.watch.append(xy.copy())
            else:
                self.watch.append(None)
            rec = self.watch[-6:]
            stable = self.cnt >= 8 and len(rec) == 6 and all(w is not None for w in rec) and np.ptp(np.array(rec), axis=0).max() < 0.004
            if stable or self.cnt > 60:
                self.goal_xy = self.last_xy.copy(); self.refines = 0
                self.dbg["relocated"] = self.goal_xy.round(3).tolist()
                self.phase, self.cnt = "goto", 0
        elif ph == "done":
            self._move_towards(np.r_[self.place_xy, WATCH_Z])
        elif ph == "to_button":
            self.grip = -1.0
            bxy = self.button_xy if self.button_xy is not None else np.array([-0.2, 0.0])
            tgt = np.r_[bxy, HOVER_Z]
            self._move_towards(tgt, 0.0)
            if self._at(frame, tgt, 0.01):
                self.phase, self.cnt = "button_refine", 0
        elif ph == "button_refine":
            if self.cnt >= 3:
                r = self._wrist_refine(frame, self.button_xy if self.button_xy is not None else eef[:2], r=0.05, zlo=0.026, zhi=0.045)
                if r is not None:
                    self.button_xy = r["xy"]; self.dbg["button_refined"] = r["xy"].round(3).tolist()
                self.phase, self.cnt = "press", 0
        elif ph == "press":
            tgt = np.r_[self.button_xy, 0.015]
            self._move_towards(tgt, 0.0, max_step=MAX_STEP if self.cmd[2] > 0.08 else 0.006)
            if self.cnt > 120:
                self.phase, self.cnt = "press_up", 0
        elif ph == "press_up":
            self._move_towards(np.r_[self.button_xy, 0.10], 0.0)
            if self.cnt > 20:
                self.phase, self.cnt = "press", 0
        self.dbg["phase"] = self.phase
        return [float(v) for v in self.cmd] + [float(self.grip)]

    def debug_state(self) -> dict:
        return {k: v for k, v in self.dbg.items()}
