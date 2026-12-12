"""PickXtimes controller: pick the named cube, place it on the (possibly moving) target N times, then press the button.
See NOTES.md for the design and the evidence for each part; TOOLS.md for the measured quantities / fitted models."""
import re
import numpy as np

import perception as P
import motion_model as MM

# ---- measured from the demonstrations (TOOLS.md) ----
HZ = 0.165            # hover / transport TCP height (expert 0.158-0.172)
GRASP_BELOW_TOP = 0.0215  # grasp TCP z = cube top z - this (expert TCP 0.019 for cube top 0.0405)
RELEASE_ABOVE_GRASP = 0.024  # release TCP z = grasp z + this (expert opens at 0.033-0.044)
BTN_HOVER = 0.11      # expert closes gripper at TCP z 0.106-0.108 above the button
BTN_PRESS_Z = 0.025   # expert commands 0.024-0.032 (TCP stalls at ~0.040 on the button)
V_XY, V_Z = 0.012, 0.010   # m/step command speed (expert peaks 0.015-0.017)
CLOSE_WAIT, OPEN_WAIT = 10, 6
EXTRA_PLACEMENTS = 0   # r07 showed an extra placement fails the episode; must stay 0
VERIFY_D = 0.03       # cube-to-target-centre (extent midpoint): good placements 0.001-0.016 (r02,r04), one 0.028; r06 suspects 0.027-0.037
RELEASE_LEAD = 3      # steps between open command and the cube landing (gripper opens ~1-2 steps, fall ~1.3 steps)
NUM = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def parse_goal(s):
    s = s.lower()
    color = None
    for c in P.COLOR_HUE:
        if re.search(r"\b%s\b" % c, s):
            color = c; break
    n = None
    m = re.search(r"(\d+)\s*(times|x\b)", s)
    if m:
        n = int(m.group(1))
    if n is None:
        for w, v in NUM.items():
            if re.search(r"\b%s\b(\s+times)?" % w, s) and (w in ("once", "twice", "thrice") or re.search(r"\b%s\s+times\b" % w, s)):
                n = v; break
    if n is None:
        for w, v in NUM.items():
            if re.search(r"\b%s\b" % w, s):
                n = v; break
    if n is None:
        m = re.search(r"\b(\d+)\b", s)
        n = int(m.group(1)) if m else 1
    return color or "green", n


def wrap_q(a):
    """cube yaw symmetric under 90 deg -> [-pi/4, pi/4)"""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.color, self.N = parse_goal(task_goal)
        self.N += EXTRA_PLACEMENTS
        self.hue = P.COLOR_HUE[self.color]

    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = self.home[:3].copy(); self.yaw = 0.0; self.grip = 1.0
        self.state = "init"; self.st_t = 0; self.count = 0; self.attempts = 0
        self.tobs = []          # (t, x, y, n)
        self.seg_start = 0      # target observations since this step belong to the current moving segment
        self.shape = None       # harmonic model (full fit)
        self.model = None
        self.cube = None; self.button = None; self.tgt_hue = 142; self.n_ref = None
        self.A = None; self.t_star = None; self.mode = None; self.last_place = None
        self.info = {}; self.reached_t = None; self.t = 0; self.last_fit_t = None; self.shape_span = 0.0; self.was_moving = False; self.vd = []; self.vcube = None

    # ------------------------------------------------------------------ helpers
    def goto(self, g, vxy=V_XY, vz=V_Z):
        g = np.asarray(g, float); d = g - self.cmd
        dxy = np.linalg.norm(d[:2])
        if dxy > vxy:
            d[:2] *= vxy / dxy
        d[2] = np.clip(d[2], -vz, vz)
        self.cmd = self.cmd + d

    def at(self, g, tol_xy=0.008, tol_z=0.008, timeout=30):
        """arrived: measured TCP within tolerance of the commanded goal, or the command has sat at the goal for
        `timeout` steps (IK / contact may keep the TCP short of the goal)."""
        g = np.asarray(g, float)
        if np.linalg.norm(self.cmd - g) >= 1e-4:
            self.reached_t = None
            return False
        if self.reached_t is None:
            self.reached_t = self.t
        if self.t - self.reached_t >= timeout:
            self.info["timeouts"] = self.info.get("timeouts", 0) + 1
            return True
        return np.linalg.norm(self.eef[:2] - g[:2]) < tol_xy and abs(self.eef[2] - g[2]) < tol_z

    def set_state(self, s):
        self.state = s; self.st_t = self.t; self.reached_t = None

    def elapsed(self):
        return self.t - self.st_t

    def seg_obs(self, min_frac=0.5):
        if not self.tobs:
            return np.zeros(0), np.zeros((0, 2))
        a = np.asarray(self.tobs)
        sel = (a[:, 0] >= self.seg_start) & (a[:, 4] > 0)
        return a[sel, 0], a[sel, 1:3]

    def target_static(self, k=12, tol=0.005):
        a = np.asarray(self.tobs[-k:]) if len(self.tobs) >= k else None
        if a is None or a[-1, 0] < self.t - 3:
            return None
        return bool(np.ptp(a[:, 1], 0) < tol and np.ptp(a[:, 2], 0) < tol)

    def static_target_xy(self):
        """static target centre: latest clean (un-occluded) observations if they agree with the current one."""
        a = np.asarray(self.tobs)
        c = a[a[:, 4] > 0][-8:]
        last = a[-1, 1:3].copy()
        if len(c) >= 3:
            m = np.median(c[:, 1:3], 0)
            if np.ptp(c[:, 1]) < 0.01 and np.ptp(c[:, 2]) < 0.01 and np.linalg.norm(m - last) < 0.035:
                return m
        return last

    def update_model(self):
        """harmonic orbit model of the target (motion_model.py): full fit when this moving segment has >= 50 clean
        observations, else the stored orbit shape with only the phase re-fitted to this segment's recent clean obs."""
        ts, ps = self.seg_obs()
        if self.model is not None and self.model.get("seg") != self.seg_start:
            self.model = None
        if len(ts) and ts[-1] == self.last_fit_t:
            return
        if len(ts):
            self.last_fit_t = ts[-1]
        span = float(np.ptp(ts)) if len(ts) else 0.0
        if len(ts) >= 50 and span >= 50 and span > self.shape_span + 5 and np.ptp(ps[:, 0]) + np.ptp(ps[:, 1]) > 0.05:
            m = MM.fit_harmonic(ts[-150:], ps[-150:])
            if m is not None and m["rms"] < 0.004:   # longer clean window than the stored orbit -> replace it
                m["seg"] = self.seg_start
                self.shape = m; self.model = m; self.shape_span = span
                return
        if self.shape is not None:
            rec = ts >= self.t - 100
            if rec.sum() >= 4 and np.ptp(ps[rec, 0]) + np.ptp(ps[rec, 1]) > 0.01:
                m = MM.fit_phase(self.shape, ts[rec], ps[rec])
                if m is not None and m["rms"] < 0.008:
                    m["seg"] = self.seg_start
                    self.model = m

    def plan_intercept(self):
        p0 = self.eef[:2]
        for L in range(5, 400):
            q = MM.predict(self.model, self.t + L)[0]
            travel = np.linalg.norm(q - p0) / V_XY + (HZ - self.rz) / V_Z + 18
            if travel <= L:
                return q, self.t + L
        return None, None

    # ------------------------------------------------------------------ main
    def act(self, frame: dict):
        self.t = int(frame.get("control_step", 0))
        self.eef = np.asarray(frame["eef_state"], float)[:3]
        gw = float(np.mean(frame["gripper_state"]))
        pw, valid = P.world_grid(frame["front_depth_mm"], frame["front_intrinsic"], frame["front_extrinsic"])
        rgb = frame["front_rgb"]
        if self.state == "init":
            self.init_scene(rgb, pw, valid)
        xy, n = P.target_obs(rgb, pw, valid, self.tgt_hue)
        if xy is not None:
            if self.n_ref is None:
                self.n_ref = n
            # clean = not shadowed by the arm: enough pixels and the TCP >= 8 cm away in xy (occlusion biases the median)
            clean = float(n >= 0.4 * self.n_ref and np.linalg.norm(self.eef[:2] - xy) > 0.10)
            self.tobs.append((self.t, xy[0], xy[1], n, clean))
            if len(self.tobs) > 600:
                self.tobs = self.tobs[-600:]
        try:
            self.step(rgb, pw, valid, gw)
        except Exception as e:  # keep the arm still rather than crash
            self.info["err"] = repr(e)[:120]
        return [float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2]), float(np.pi), 0.0, float(self.yaw), float(self.grip)]

    def init_scene(self, rgb, pw, valid):
        objs = P.objects(rgb, pw, valid)
        self.button = P.find_button(objs)
        # target colour from SAM3 'target' mask (adapts to colour variations); fallback: measured purple hue 142
        try:
            import vision, cv2
            r = vision.segment(rgb, text="target", timeout=5)
            for d in r[:3]:
                m = d["mask"] & valid
                if m.sum() < 20:
                    continue
                if np.median(pw[m][:, 2]) > 0.02:
                    continue
                hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
                s = m & (hsv[..., 1] > 60)
                if s.sum() >= 10:
                    self.tgt_hue = int(np.median(hsv[..., 0][s])); break
        except Exception as e:
            self.info["sam_err"] = repr(e)[:80]
        self.info["tgt_hue"] = self.tgt_hue
        self.set_state("find_cube")

    def detect_cube(self, rgb, pw, valid, near=None, max_d=None):
        objs = P.objects(rgb, pw, valid)
        c = P.find_cube(objs, self.hue, near=near, max_d=max_d)
        if c is None:
            c = P.find_cube(objs, self.hue, near=near, max_d=max_d, hue_tol=60)
        return c

    def step(self, rgb, pw, valid, gw):
        s = self.state
        if s == "find_cube":
            self.grip = 1.0
            near = self.last_place
            c = self.detect_cube(rgb, pw, valid, near=near, max_d=0.08 if near is not None else None)
            if c is None and near is not None:
                c = {"xy": np.asarray(near, float), "zmax": 0.0405, "ang": 0.0}
            if c is None:
                if self.elapsed() > 40 and self.cube is not None:
                    c = self.cube
                else:
                    self.goto([self.cmd[0], self.cmd[1], max(self.cmd[2], HZ)]); return
            self.cube = c
            self.gz = float(np.clip(c["zmax"] - GRASP_BELOW_TOP, 0.012, 0.06))
            self.rz = self.gz + RELEASE_ABOVE_GRASP
            ang = wrap_q(c.get("ang", 0.0))
            self.gyaw = ang if abs(ang) > np.deg2rad(10) else 0.0
            self.attempts += 1
            self.set_state("to_cube"); s = "to_cube"
        if s == "to_cube":
            g = [self.cube["xy"][0], self.cube["xy"][1], HZ]
            self.yaw += np.clip(self.gyaw - self.yaw, -0.06, 0.06)
            # refine the cube position while approaching (arm not yet overhead)
            if self.elapsed() % 5 == 0 and np.linalg.norm(self.eef[:2] - self.cube["xy"]) > 0.06:
                c = self.detect_cube(rgb, pw, valid, near=self.cube["xy"], max_d=0.03)
                if c is not None:
                    self.cube = c
            self.goto(g)
            if self.at(g, 0.01, 0.02) and abs(self.yaw - self.gyaw) < 1e-6:
                self.set_state("descend")
            return
        if s == "descend":
            g = [self.cube["xy"][0], self.cube["xy"][1], self.gz]
            self.goto(g)
            if self.at(g, 0.006, 0.005) or (self.elapsed() > 60 and np.linalg.norm(self.cmd - g) < 1e-4):
                self.set_state("close")
            return
        if s == "close":
            self.grip = -1.0
            if self.elapsed() >= CLOSE_WAIT:
                self.seg_start = self.t  # target may start moving once the cube leaves it
                self.set_state("lift")
            return
        if s == "lift":
            g = [self.cmd[0], self.cmd[1], HZ]
            self.goto(g)
            if self.at(g, 0.02, 0.01):
                self.info["grip_w"] = gw
                if gw < 0.004:   # fingers closed on nothing (measured: 0.019-0.022 holding the cube, 0.0 empty)
                    self.grip = 1.0; self.last_place = None
                    self.set_state("find_cube")
                else:
                    self.set_state("plan")
            return
        if s == "plan":
            self.goto([self.cmd[0], self.cmd[1], HZ])
            st = self.target_static()
            self.update_model()
            if self.model is not None and st is not True:
                A, ts = self.plan_intercept()
                if A is not None:
                    self.A, self.t_star, self.mode = A, ts, "moving"
                    self.set_state("to_place"); return
            if st is True and self.tobs:
                self.A = self.static_target_xy(); self.mode = "static"
                self.set_state("to_place"); return
            if self.elapsed() > (150 if self.shape is not None else 100) and self.tobs:   # no orbit model: track it
                self.A = np.asarray(self.tobs[-1][1:3]); self.mode = "follow"
                self.set_state("follow")
            return
        if s == "follow":
            self.follow_step()
            return
        if s == "to_place":
            if (self.mode == "static" and self.tobs and self.tobs[-1][0] == self.t and self.tobs[-1][4] > 0
                    and np.linalg.norm(self.eef[:2] - self.A) > 0.12):
                self.A = self.static_target_xy()
            g = [self.A[0], self.A[1], HZ]
            self.goto(g)
            if self.at(g, 0.01, 0.02):
                self.set_state("lower")
            return
        if s == "lower":
            g = [self.A[0], self.A[1], self.rz]
            self.goto(g)
            if self.mode == "moving":
                self.wait_release()
                return
            if self.at(g, 0.006, 0.006):
                self.set_state("release")
            return
        if s == "release":
            if self.elapsed() == 0:
                a = np.asarray(self.tobs[-12:]) if len(self.tobs) >= 4 else None
                self.was_moving = bool(a is not None and (np.ptp(a[:, 1]) > 0.02 or np.ptp(a[:, 2]) > 0.02)) or self.mode in ("moving", "follow")
            self.grip = 1.0
            if self.elapsed() >= OPEN_WAIT:
                self.last_place = self.eef[:2].copy()
                self.set_state("lift2")
            return
        if s == "lift2":
            g = [self.cmd[0], self.cmd[1], HZ]
            self.goto(g)
            if self.at(g, 0.02, 0.01):
                self.set_state("retreat")
            return
        if s == "retreat":
            # move 12 cm toward the robot base so the front camera (at x=0.3, z=0.4) sees cube and target unoccluded
            g = [max(self.last_place[0] - 0.12, -0.30), self.last_place[1], HZ]
            self.goto(g)
            if self.at(g, 0.02, 0.02, timeout=10):
                self.vd = []; self.set_state("verify")
            return
        if s == "verify":
            # placement counts only if the cube lies on the target: cube-to-target centre distance < VERIFY_D
            txy, tn = P.target_center_mid(rgb, pw, valid, self.tgt_hue)
            if txy is not None:
                c = self.detect_cube(rgb, pw, valid, near=self.last_place, max_d=0.12)
                if c is not None:
                    self.vd.append(float(np.linalg.norm(c["xy"] - txy)))
                    self.vcube = c["xy"].copy()
            if len(self.vd) < 4 and self.elapsed() < 16:
                return
            if self.vd:
                dmed = float(np.median(self.vd)); ok = dmed < VERIFY_D
                self.last_place = self.vcube
            else:
                dmed = None; ok = self.detect_cube(rgb, pw, valid) is None  # neither seen: assume ok; target hidden: redo
            self.info["last_verify"] = ok; self.info["verify_d"] = None if dmed is None else round(dmed, 4)
            if ok:
                self.count += 1
            if self.count >= self.N or self.attempts >= self.N + 4:
                self.set_state("to_button")
            else:
                self.set_state("find_cube")
            return
        if s == "replan":
            g = [self.cmd[0], self.cmd[1], HZ]
            self.goto(g)
            if self.at(g, 0.02, 0.01):
                self.set_state("plan")
            return
        if s == "to_button":
            if self.button is None:
                self.button = P.find_button(P.objects(rgb, pw, valid))
                if self.button is None:
                    return
            self.yaw += np.clip(0.0 - self.yaw, -0.06, 0.06)
            g = [self.button["xy"][0], self.button["xy"][1], BTN_HOVER]
            self.goto(g)
            if self.at(g, 0.008, 0.01):
                self.grip = -1.0
                if self.elapsed() > 0:
                    self.set_state("btn_close")
            return
        if s == "btn_close":
            self.grip = -1.0
            if self.elapsed() >= 6:
                self.set_state("press")
            return
        if s == "press":
            g = [self.button["xy"][0], self.button["xy"][1], BTN_PRESS_Z]
            self.goto(g, vz=0.004)
            if np.linalg.norm(self.cmd - g) < 1e-4 and self.elapsed() > 40:
                self.set_state("btn_up")
            return
        if s == "btn_up":
            self.goto([self.button["xy"][0], self.button["xy"][1], BTN_HOVER])
            return

    def follow_step(self):
        """Fallback for target motion the harmonic model cannot fit: chase a constant-velocity prediction of the
        target, lower only when on top of it, release when the predicted landing point is within 1.2 cm."""
        a = np.asarray(self.tobs[-8:])
        if len(a) < 2 or a[-1, 0] < self.t - 10:
            self.goto([self.cmd[0], self.cmd[1], 0.09]); return
        tt = a[:, 0]; v = np.zeros(2)
        if np.ptp(tt) > 0:
            v = np.array([np.polyfit(tt, a[:, 1], 1)[0], np.polyfit(tt, a[:, 2], 1)[0]])
        p_now = a[-1, 1:3] + v * (self.t - a[-1, 0])
        aim = p_now + v * 4          # TCP lags the command by ~3 steps
        err = np.linalg.norm(self.eef[:2] - p_now)
        z = self.rz if err < 0.02 else max(0.09, self.rz)
        self.A = aim
        self.goto([aim[0], aim[1], z], vxy=0.016)
        land = p_now + v * RELEASE_LEAD
        if abs(self.eef[2] - self.rz) < 0.008 and np.linalg.norm(self.eef[:2] - land) < 0.012:
            self.set_state("release")
        elif self.elapsed() > 400:
            self.set_state("release")

    def wait_release(self):
        """Moving target: hold the cube at A (low), release so that it lands as the target passes under it."""
        self.update_model()
        if self.model is None:
            if self.elapsed() > 200:
                self.set_state("replan")
            return
        cur = self.eef[:2]
        taus = np.arange(self.t - 3, self.t + 160)
        pr = MM.predict(self.model, taus)
        dist = np.linalg.norm(pr - cur, axis=1)
        # first local passage within 1.5 cm
        close = np.where(dist < 0.015)[0]
        self.info["dmin"] = float(dist.min())
        per = 2 * np.pi / self.model["w"]
        if len(close) == 0 or self.elapsed() > per + 40:
            if self.elapsed() > 30:   # model says target no longer passes here (or waited > 1 period): re-plan
                self.set_state("replan")
            return
        i0 = close[0]; j = i0
        while j + 1 < len(dist) and dist[j + 1] <= dist[j]:
            j += 1
        t_star = int(taus[j]); self.t_star = t_star
        low = abs(self.eef[2] - self.rz) < 0.008
        if low and self.t >= t_star - RELEASE_LEAD:
            self.set_state("release")

    def debug_state(self) -> dict:
        d = {"state": self.state, "count": self.count, "N": self.N, "t_star": self.t_star,
             "A": None if self.A is None else [round(float(v), 4) for v in self.A], "mode": self.mode,
             "model_rms": None if self.model is None else round(self.model["rms"], 4),
             "period": None if self.shape is None else round(2 * np.pi / self.shape["w"], 1)}
        d.update(self.info)
        return d
