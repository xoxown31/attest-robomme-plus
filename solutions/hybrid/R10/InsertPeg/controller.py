"""InsertPeg controller: re-execute the conditioning video's own robot motion, with a wrist-depth hole servo before
the final insertion push.

Evidence (NOTES.md / TOOLS.md):
- In all 3 demos the execution starts from the video's scene layout and the expert's TCP path equals the video's TCP
  path to ~1 mm through grasp and lift -> grasp pose / grasp end / insertion side come from the video's eef_state.
- The box hole is NOT at the same place in execution as in the video (expert's final insertion line shifted by up to
  ~1 cm laterally and 5-8 mm in z; rollout r01 jammed when replaying the video path). The shift of the hole measured
  in wrist depth (holefind.py) equals the expert's path shift to <= 0.7 mm on all 3 demos.
Commands lead measured states by ~2.5 steps (action[t] ~ state[t+2..3], mean err 1.6 mm).
"""
import numpy as np

try:
    from holefind import find_hole
except Exception:  # pragma: no cover
    find_hole = None

LEAD = 2.5            # steps: command[t] ~ state[t + LEAD]
CLOSE_W = 0.07        # finger width sum below this in the video => gripper closed
MAX_STEP = 0.015      # m per control step cap (demo action step p99 1.1-1.5 cm)
GRASP_TOL = 0.006     # m: before switching the gripper, TCP must be within this of the video's pose
WAIT_MAX = 40         # steps max waiting for convergence at a gripper switch
OBS_REM = 0.055       # m before the video's final insertion pose: where the hole is observed
SEG_ZTOL = 0.003      # final insertion segment = trailing frames with z within this of the final z
SETTLE_TOL = 0.0015   # m: servo target reached
SETTLE_MAX = 30       # steps max to settle before an observation
SHIFT_MAX = 0.03      # m: larger measured shifts are not trusted (clipped)
ITER_MAX = 4
Z_BIAS = 0.0004       # m: detector z-shift is lower than the expert's path shift by 0.2/0.3/0.7 mm on demos 0/1/2
LAG_MAX = 0.004       # m: in the insert phase, stop advancing the path while the TCP lags the path by more than this
JAM_STEPS = 8         # steps without progress (lagging) => jam
# spiral search (lateral, z) around the servo estimate while pressing lightly on the face
SPIRAL_PRESSES = [0.0012, 0.0017, 0.0022, 0.0027, 0.0030]  # m beyond contact per pass (= r05, the only search that entered on ep 2)
SPIRAL_PRESS = SPIRAL_PRESSES[0]
SPIRAL_R0 = 0.0002
SPIRAL_PITCH = 0.0003  # m radius growth per revolution (r05 settings)
SPIRAL_STEP = 0.0003   # m arc length per control step
SPIRAL_RMAX = 0.0025
DITHER = 0.0           # rad orientation dither during the spiral (0.004 tried in r09: no entry -> off)
SPIRAL_DONE = 0.002    # m of axial progress beyond the contact point = peg entered


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal

    # ------------------------------------------------------------------
    def start(self, video: dict) -> None:
        e = np.asarray(video["eef_state"], float)
        w = np.asarray(video["gripper_state"], float).sum(axis=1)
        n = len(e) - 1                    # last entry is the first execution frame, not part of the video
        if n < 5:
            n = len(e)
        e, w = e[:n].copy(), w[:n]
        t = None
        for key in ("timestamp", "timestamps", "t", "video_t", "native_step", "step"):
            if key in video:
                try:
                    tt = np.asarray(video[key], float).reshape(-1)[:n]
                    if len(tt) == n and np.all(np.diff(tt) > 0):
                        t = tt
                        break
                except Exception:
                    pass
        if t is None:
            t = np.arange(n, dtype=float)
        else:
            dt = np.min(np.diff(t))
            t = (t - t[0]) / dt if dt > 0 else np.arange(n, dtype=float)
        ang = np.unwrap(e[:, 3:6], axis=0)
        closed = np.r_[w[1:] < CLOSE_W, w[-1] < CLOSE_W]
        tg = np.arange(0, int(np.floor(t[-1])) + 1, dtype=float)
        self.P = np.stack([np.interp(tg, t, e[:, i]) for i in range(3)], 1)
        self.A = np.stack([np.interp(tg, t, ang[:, i]) for i in range(3)], 1)
        self.G = np.where(np.interp(tg, t, closed.astype(float)) > 0.5, -1.0, 1.0)
        self.N = len(tg)
        # path advance per step: 3x through stationary dwell periods of the video (>= 6 still frames), except the
        # 12 frames after a gripper switch (grip settling) -> ~40 steps saved on the demos (time for the search)
        spd = np.r_[np.linalg.norm(np.diff(self.P, axis=0), axis=1), 1.0]
        angv = np.r_[np.abs(np.diff(self.A, axis=0)).max(axis=1), 1.0]
        still = (spd < 0.0003) & (angv < 0.002)
        protect = np.zeros(self.N, bool)
        for i in np.where(np.diff(self.G) != 0)[0]:
            protect[max(0, i - 2):i + 14] = True
        self.adv = np.ones(self.N)
        i = 0
        while i < self.N:
            if still[i]:
                j = i
                while j < self.N and still[j]:
                    j += 1
                if j - i >= 6:
                    self.adv[i:j] = np.where(protect[i:j], 1.0, 3.0)
                i = j
            else:
                i += 1
        self.s = 0.0
        self.grip = 1.0
        self.wait = 0
        self.last_cmd = None
        self.info = {}
        # ---- hole servo set-up from the video ----
        self.mode = "replay"
        self.shift = np.zeros(3)
        self.i_obs = None
        self.hole_vid = None
        self.servo_log = []
        try:
            self._setup_servo(video, e, t, n)
        except Exception as ex:  # never break the replay
            self.servo_log.append("setup error %r" % (ex,))
            self.i_obs = None

    def _setup_servo(self, video, e, t, n):
        if find_hole is None or "wrist_depth_mm" not in video:
            return
        z = e[:, 2]; zf = z[-1]; st = n - 1
        while st > 0 and abs(z[st - 1] - zf) < SEG_ZTOL:
            st -= 1
        if self.G[-1] > 0:            # video does not end holding the peg: no insertion segment
            return
        ax = e[-1, :2] - e[st, :2]
        L = np.linalg.norm(ax)
        if L < OBS_REM + 0.02:
            return
        ax = ax / L
        rem = (e[-1, :2] - e[:, :2]) @ ax
        cand = [i for i in range(st, n) if rem[i] <= OBS_REM]
        if not cand:
            return
        i0 = cand[0]
        hv = None
        for di in (0, 1, 2, -1, 3, 4, -2, 5, 6):
            i = i0 + di
            if st <= i < n:
                hv = find_hole(video["wrist_depth_mm"][i], video["wrist_intrinsic"], video["wrist_extrinsic"][i], e[i], ax)
                if hv is not None:
                    i0 = i
                    break
        if hv is None:
            self.servo_log.append("no hole in video")
            return
        self.ax = ax
        self.lat = np.array([-ax[1], ax[0], 0.0])
        self.hole_vid = hv
        self.i_obs = float(t[i0])      # progress index (video time units) of the observation pose
        self.servo_iter = 0
        self.settle = 0
        self.fail = 0
        self.servo_log.append("video hole lat %.4f zbot %.4f at i %d" % (hv["lat"], hv["zbot"], i0))

    # ------------------------------------------------------------------
    def _pose_at(self, s):
        s = float(np.clip(s, 0, self.N - 1))
        i0 = int(np.floor(s)); i1 = min(i0 + 1, self.N - 1); a = s - i0
        p = (1 - a) * self.P[i0] + a * self.P[i1]
        r = (1 - a) * self.A[i0] + a * self.A[i1]
        return p, r

    def act(self, frame: dict):
        cur = np.asarray(frame["eef_state"], float)
        if self.mode == "servo":
            return self._servo(frame, cur)
        nxt = min(self.s + 1.0, self.N - 1)
        if self.mode == "replay" and self.i_obs is not None and nxt >= self.i_obs:
            self.s = self.i_obs
            self.mode = "servo"
            return self._servo(frame, cur)
        if self.mode == "insert":
            r_ins = self._insert_step(cur)
            if r_ins is not None:
                return r_ins
            nxt = min(self.s + 1.0, self.N - 1)
        elif self.mode == "replay":
            nxt = min(self.s + self.adv[int(self.s)], self.N - 1)
            if self.i_obs is not None and nxt >= self.i_obs:
                nxt = self.i_obs
            # never skip over a gripper switch
            k0, k1 = int(round(self.s)) + 1, int(round(nxt))
            for k in range(k0, k1 + 1):
                if self.G[min(k, self.N - 1)] != self.grip:
                    nxt = float(k); break
        g_next = self.G[int(round(nxt))]
        if g_next != self.grip:
            p_sw, r_sw = self._pose_at(nxt)
            err = np.linalg.norm(cur[:3] - p_sw - self.shift)
            if err > GRASP_TOL and self.wait < WAIT_MAX:
                self.wait += 1
                return self._out(p_sw + self.shift, r_sw, self.grip, cur)
            self.grip = g_next
            self.wait = 0
        self.s = nxt
        p, r = self._pose_at(self.s + LEAD)
        return self._out(p + self.shift, r, self.grip, cur)

    def _insert_step(self, cur):
        """Progress gating + spiral search during the final push. Returns an action or None (normal replay)."""
        if not hasattr(self, "jam_n"):
            self.jam_n = 0; self.best_prog = -1e9; self.base_shift = self.shift.copy(); self.spiral = None
            self.n_spirals = 0
        ax3 = np.array([self.ax[0], self.ax[1], 0.0])
        prog = float(cur[:3] @ ax3)
        if self.spiral is not None:
            sp = self.spiral
            if prog > sp["prog"] + SPIRAL_DONE:
                # the peg advanced: keep this offset and continue the video path
                self.shift = self.base_shift + sp["off"]
                self.servo_log.append("spiral %d success after %d steps, offset lat %.4f z %.4f" % (
                    self.n_spirals, sp["k"], sp["off"] @ self.lat, sp["off"][2]))
                self.spiral = None; self.jam_n = 0; self.best_prog = prog
                return None
            sp["k"] += 1
            if prog > sp["prog"] + 0.0005 or sp.get("frozen", 0) > 0:
                # tip is entering: stop the spiral at the TCP's actual offset and push along the axis
                if not sp.get("frozen"):
                    pp, _ = self._pose_at(self.s)
                    d = cur[:3] - (pp + self.base_shift)
                    sp["off"] = (d @ self.lat) * self.lat + np.array([0.0, 0.0, d[2]])
                    self.servo_log.append("spiral entering at k %d" % sp["k"])
                sp["frozen"] = sp.get("frozen", 0) + 1
                if sp["frozen"] > 25:          # did not go in: resume the spiral
                    sp["frozen"] = 0
                else:
                    p, rr = self._pose_at(self.s)
                    p = p + self.base_shift
                    p = p + ((max(prog, sp["prog"]) + 0.003) - float(p @ ax3)) * ax3 + sp["off"]
                    return self._out(p, rr, self.grip, cur, cap=False)
            r = SPIRAL_R0 + SPIRAL_PITCH * sp["th"] / (2 * np.pi)
            if r > SPIRAL_RMAX:
                sp["th"] = 0.0; r = SPIRAL_R0; sp["pass"] = sp.get("pass", 0) + 1
                sp["press"] = SPIRAL_PRESSES[sp["pass"] % len(SPIRAL_PRESSES)]
                self.servo_log.append("spiral restart, press %.4f" % sp["press"])
            sp["th"] += min(0.8, SPIRAL_STEP / r)
            sp["off"] = r * (np.cos(sp["th"]) * self.lat + np.sin(sp["th"]) * np.array([0.0, 0.0, 1.0]))
            p, rr = self._pose_at(self.s)
            p = p + self.base_shift
            p = p + ((sp["prog"] + sp["press"]) - float(p @ ax3)) * ax3 + sp["off"]
            rr = np.array(rr, float).copy()
            rr[2] += DITHER * np.sin(2 * np.pi * sp["k"] / 7.0)
            rr[1] += DITHER * np.sin(2 * np.pi * sp["k"] / 11.0)
            return self._out(p, rr, self.grip, cur, cap=False)
        p_now, _ = self._pose_at(self.s)
        lag = float((p_now + self.shift - cur[:3]) @ ax3)      # how far the TCP is behind the path point
        if prog > self.best_prog + 0.0004:
            self.best_prog = prog; self.jam_n = 0
        elif lag > LAG_MAX * 0.75:
            self.jam_n += 1
        if self.jam_n >= JAM_STEPS and self.n_spirals < 3:
            self.n_spirals += 1
            self.base_shift = self.shift.copy()
            # back the press target off to just ahead of the contact point
            self.spiral = {"prog": prog, "th": 0.0, "k": 0, "off": np.zeros(3), "press": SPIRAL_PRESS}
            self.servo_log.append("jam at prog %.4f -> spiral search %d" % (prog, self.n_spirals))
            p, rr = self._pose_at(self.s)
            p = p + self.base_shift
            p = p + ((prog + SPIRAL_PRESS) - float(p @ ax3)) * ax3
            return self._out(p, rr, self.grip, cur, cap=False)
        if lag > LAG_MAX:
            p, r = self._pose_at(self.s)      # hold: do not advance while lagging
            return self._out(p + self.shift, r, self.grip, cur)
        return None

    def _servo(self, frame, cur):
        p, r = self._pose_at(self.i_obs)
        tgt = p + self.shift
        err = np.linalg.norm(cur[:3] - tgt)
        self.settle += 1
        if err > SETTLE_TOL and self.settle < SETTLE_MAX:
            return self._out(tgt, r, self.grip, cur)
        # observe
        h = None
        try:
            h = find_hole(frame["wrist_depth_mm"], frame["wrist_intrinsic"], frame["wrist_extrinsic"], cur, self.ax)
        except Exception as ex:
            self.servo_log.append("detect error %r" % (ex,))
        self.settle = 0
        done = False
        if h is None:
            self.fail += 1
            self.servo_log.append("no hole (fail %d)" % self.fail)
            done = self.fail >= 3
        else:
            dl = h["lat"] - self.hole_vid["lat"]
            dz0 = h["zbot"] - self.hole_vid["zbot"]
            prev = getattr(self, "prev_meas", None)
            if prev is not None and np.hypot(dl - prev[0], dz0 - prev[1]) > 0.015 + np.linalg.norm(self.shift - prev[2]):
                self.fail += 1
                self.servo_log.append("reject jump lat %.4f zbot %.4f" % (h["lat"], h["zbot"]))
                if self.fail >= 3:
                    self.mode = "insert"
                p, r = self._pose_at(self.i_obs)
                return self._out(p + self.shift, r, self.grip, cur)
            self.prev_meas = (dl, dz0, self.shift.copy())
            dz = h["zbot"] - self.hole_vid["zbot"]
            new = dl * self.lat + np.array([0.0, 0.0, dz + Z_BIAS])
            nn = np.linalg.norm(new)
            if nn > SHIFT_MAX:
                new = new * SHIFT_MAX / nn
            change = np.linalg.norm(new - self.shift)
            self.servo_log.append("iter %d hole lat %.4f zbot %.4f n %d -> shift %s (change %.4f)" % (
                self.servo_iter, h["lat"], h["zbot"], h["n"], np.round(new, 4).tolist(), change))
            self.shift = new
            self.servo_iter += 1
            done = change < 0.0015 or self.servo_iter >= ITER_MAX
        if done:
            self.mode = "insert"
        p, r = self._pose_at(self.i_obs)
        return self._out(p + self.shift, r, self.grip, cur)

    def _out(self, p, r, g, cur, cap=True):
        p = np.asarray(p, float)
        if cap and self.last_cmd is not None:
            d = p - self.last_cmd
            n = np.linalg.norm(d)
            if n > MAX_STEP:
                p = self.last_cmd + d * MAX_STEP / n
        self.last_cmd = p.copy()
        roll = r[0] % (2 * np.pi)        # demo actions use roll in [0, 2pi) (~ +3.14)
        pitch, yaw = _wrap(r[1]), _wrap(r[2])
        self.info = {"s": round(self.s, 1), "N": self.N, "g": g, "mode": self.mode,
                     "shift": [round(float(x), 4) for x in self.shift],
                     "err": round(float(np.linalg.norm(cur[:3] - p)), 4), "log": self.servo_log[-1:] }
        return [float(p[0]), float(p[1]), float(p[2]), float(roll), float(pitch), float(yaw), float(g)]

    def debug_state(self) -> dict:
        d = dict(self.info)
        d["servo_log"] = self.servo_log[-6:]
        return d
