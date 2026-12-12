"""Controller for MoveCube (RoboMME-Plus). The cube must be moved with the tool shown in the conditioning video
(rollout r01: touching the cube with the gripper fails). Method is classified from the video's robot state (grasp
width / height), then a per-method skill runs. See NOTES.md / TOOLS.md for the measured constants."""
import numpy as np
import perceive as PC

MAX_STEP = 0.008      # m per control step (demo p95 step 0.008-0.012 m)
MAX_DYAW = 0.03       # rad per control step (demo max 0.02-0.05)
CUBE_HALF = 0.02      # cube top at z = 0.040-0.041 in all demos

# lever / striker (demo4 exec + video): handle grasp z 0.115-0.116; tip 0.333 m from TCP along yaw-pi;
# pre-strike tip 0.048 m behind cube centre along u; cube travel = 2.5 * (strike - 0.028) (video 2.54, exec 2.51)
LEVER_Z = 0.116
LEVER_L = 0.333
LEVER_GAP = 0.048
LEVER_K = 2.30     # demo exec 2.51, demo video 2.54, rollout r07 2.12 (r07 fell 0.026 m short with 2.52)
LEVER_FREE = 0.028
LEVER_PIV = 0.09     # pivot distance from TCP toward tip: fitted 0.081 (exec) / 0.102 (video)


# rigid-tool push templates measured from the execution demos (scratch analysis, see TOOLS.md):
# end feature E (pink end centroid) relative to cube centre in (u = cube->target, n = left normal) at push start,
# alpha = angle(E - TCP) - angle(u); push length = D + extra; z of TCP while pushing.
TEMPLATES = {
    'hook':  {'mode': 'fixed', 'slide': 0.040, 'contact_u': -0.021, 'end': 'flat', 'rel_u': -0.021, 'rel_n': 0.017, 'alpha': -3.003, 'extra': 0.0, 'back': 0.03, 'zg': 0.015, 'zp': 0.024},
    'stick': {'mode': 'track', 'contact_u': -0.035, 'end': 'ball', 'rel_u': -0.060, 'rel_n': -0.002, 'alpha': -0.608, 'extra': 0.025, 'back': 0.03, 'zg': 0.015, 'zp': 0.024},
}
GRASP_BIAS = np.array([-0.016, 0.0])   # demo grasp TCP minus detected handle centroid: (-0.015,0.004), (-0.017,-0.003)
LIFT_Z = 0.25
# TCP positions with z < 0.06 seen in all demos span x [-0.516, 0.162], y [-0.239, 0.427]; +-0.015 margin
LOW_BOX = (-0.53, 0.177, -0.254, 0.442)


def R2(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ang(v):
    return float(np.arctan2(v[1], v[0]))


def classify(video):
    """Method from the conditioning video's robot state: first grasp's finger width and TCP height.
    Measured (video / exec): hook 0.0286/0.0285, stick 0.0220/0.0222, scoop 0.0244/0.0244 (z 0.023-0.032),
    ball 0.0387/0.0434, lever 0.0247/0.0247 at z 0.115-0.116."""
    try:
        g = np.asarray(video['gripper_state'], float).sum(1); e = np.asarray(video['eef_state'], float)
        closed = np.where(g < 0.06)[0]
        if len(closed) == 0:
            return 'unknown', {}
        # first sustained closure
        i0 = closed[0]; seg = closed[(closed >= i0) & (closed < i0 + 400)]
        w = float(np.median(g[seg[len(seg) // 3:]])) if len(seg) > 3 else float(g[i0])
        z = float(e[i0, 2])
        if z > 0.07:
            m = 'lever'
        elif w > 0.034:
            m = 'ball'
        elif w > 0.0265:
            m = 'hook'
        elif w < 0.0232:
            m = 'stick'
        else:
            m = 'scoop'
        return m, {'w': w, 'z': z}
    except Exception as ex:  # pragma: no cover
        return 'unknown', {'err': str(ex)}


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.dbg = {}

    def start(self, video: dict) -> None:
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = self.home.copy()
        self.cmd[3] = np.pi if self.cmd[3] < 0 else self.cmd[3]
        self.grip = 1.0
        self.method, info = classify(video)
        self.dbg = {'method': self.method, **{k: round(v, 4) for k, v in info.items() if isinstance(v, float)}}
        self.plan = None
        self.seg_i = 0
        self.wait = 0
        self.step = 0

    # ---------- motion helpers ----------
    def _step_to(self, goal, vmax=MAX_STEP, wmax=MAX_DYAW):
        p = self.cmd[:3]; d = goal[:3] - p; n = np.linalg.norm(d)
        # unwrap goal yaw near current
        gy = float(goal[3])
        dy = gy - self.cmd[5]
        # synchronise translation and rotation
        nsteps = max(n / vmax, abs(dy) / wmax, 1.0)
        self.cmd[:3] = p + d / nsteps
        self.cmd[5] += dy / nsteps
        return nsteps <= 1.0

    def _yaw_in_window(self, y):
        """2*pi-equivalent of y inside the yaw range the demos used (home-1.3 .. home+3.5), closest to current."""
        h = self.home[5]
        cands = [y + 2 * np.pi * k for k in range(-3, 4)]
        ok = [c for c in cands if h - 1.3 <= c <= h + 3.5]
        pool = ok if ok else cands
        return min(pool, key=lambda c: abs(c - self.cmd[5]))

    @staticmethod
    def _seg_dist(p, a, b):
        ab = b - a; t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0))
        return float(np.linalg.norm(p - (a + t * ab)))

    def _near_yaw(self, y, sym=np.pi):
        """Equivalent yaw (mod sym) closest to current command."""
        k = np.round((self.cmd[5] - y) / sym)
        return y + k * sym

    # ---------- planning ----------
    def _perceive_common(self, frame):
        c = PC.pick_best(PC.cube_candidates(frame))
        t = PC.pick_best(PC.target_candidates(frame))
        return c, t

    def _plan_lever(self, frame):
        c, t = self._perceive_common(frame)
        lp = PC.lever_parts(frame)
        if c is None or t is None or lp is None:
            return None
        hxy, top, tip = lp
        if tip is not None:
            gxy = tip + LEVER_L * (hxy - tip) / np.linalg.norm(hxy - tip)
            yaw_g = ang(tip - gxy) + np.pi
        else:
            gxy = hxy; yaw_g = self.cmd[5]
        yaw_g = self._near_yaw(yaw_g)
        self.cube, self.target, self.tip0 = c, t, tip
        self.dbg.update({'cube': np.round(c['xy'], 3).tolist(), 'target': np.round(t['xy'], 3).tolist(),
                         'handle': np.round(hxy, 3).tolist(), 'tip': None if tip is None else np.round(tip, 3).tolist()})
        P = [('move', np.r_[gxy, 0.25, yaw_g]), ('move', np.r_[gxy, LEVER_Z, yaw_g]), ('grip', -1.0, 20),
             ('lever_aim',)]
        return P

    def _lever_aim(self, frame):
        """After grasp: the lever turns about a pivot LEVER_PIV m from the TCP toward the tip (fitted from demo4 video+exec).
        Rotate about it until the stick points at the cube, then servo yaw, slide to the pre-strike gap and strike."""
        p = self.cmd[:2].copy(); yaw = self.cmd[5]
        lp = PC.lever_parts(frame)
        tip = lp[2] if lp is not None else None
        if tip is not None and 0.25 < np.linalg.norm(tip - p) < 0.42:
            th0 = ang(tip - p)
        else:
            th0 = yaw - np.pi
        c = self.cube['xy']; tg = self.target['xy']
        cp = p + LEVER_PIV * np.array([np.cos(th0), np.sin(th0)])
        ths = ang(c - cp); dth = wrap(ths - th0)
        self.lev = {'th0': th0, 'yaw0': yaw, 'cp': cp, 'n': 0, 'tip': tip}
        n = max(int(abs(dth) / 0.004), 1)
        P = []
        for k in range(1, n + 1):
            th = th0 + dth * k / n
            q = cp - LEVER_PIV * np.array([np.cos(th), np.sin(th)])
            P.append(('move', np.r_[q, LEVER_Z, yaw + (th - th0)], 0.004, 0.006))
        self.dbg.update({'th0': round(th0, 3), 'dth': round(dth, 3)})
        return P + [('pause', 10), ('lever_fix',), ('pause', 10), ('lever_fix',), ('pause', 10), ('lever_fix',),
                    ('pause', 10), ('lever_slide',), ('pause', 15), ('lever_strike',), ('pause', 40), ('hold',)]

    def _measure_lever(self, frame):
        lp = PC.lever_parts(frame)
        tip = lp[2] if lp is not None else None
        pm = np.asarray(frame['eef_state'], float)[:2]
        if tip is None or not (0.2 < np.linalg.norm(tip - pm) < 0.45):
            return None, None, None
        return tip, pm, ang(tip - pm)

    def _lever_fix(self, frame):
        """Yaw-only correction about the pivot so the stick line passes through the cube."""
        tip, pm, th = self._measure_lever(frame)
        if tip is None:
            return []
        self.lev['tip'] = tip
        c = self.cube['xy']
        cp = self.cmd[:2] + LEVER_PIV * np.array([np.cos(th), np.sin(th)])
        dth = wrap(ang(c - cp) - th)
        self.dbg['fix'] = round(dth, 3)
        dth = float(np.clip(dth, -0.25, 0.25))
        if abs(dth) < 0.008:
            return []
        n = max(int(abs(dth) / 0.004), 1); P = []; yaw = self.cmd[5]
        for k in range(1, n + 1):
            t2 = th + dth * k / n
            q = cp - LEVER_PIV * np.array([np.cos(t2), np.sin(t2)])
            P.append(('move', np.r_[q, LEVER_Z, yaw + (t2 - th)], 0.004, 0.006))
        return P

    def _lever_slide(self, frame):
        """Slide along the stick so the tip is LEVER_GAP behind the cube centre."""
        tip, pm, th = self._measure_lever(frame)
        if tip is None:
            tip = self.lev.get('tip')
            th = ang(tip - self.cmd[:2]) if tip is not None else self.cmd[5] - np.pi
        self.lev['th'] = th
        if tip is None:
            return []
        dv = np.array([np.cos(th), np.sin(th)])
        g = float((self.cube['xy'] - tip) @ dv)
        self.dbg['gap'] = round(g, 3)
        mv = float(np.clip(g - LEVER_GAP, -0.08, 0.15))
        self.lev['tip'] = tip + mv * dv
        return [('move', np.r_[self.cmd[:2] + mv * dv, LEVER_Z, self.cmd[5]], 0.003, 0.006)]

    def _lever_strike(self):
        th = self.lev.get('th', self.cmd[5] - np.pi); dv = np.array([np.cos(th), np.sin(th)])
        c = self.cube['xy']; tg = self.target['xy']
        Deff = max(float((tg - c) @ dv), 0.02)
        tip = self.lev.get('tip')
        dist = float((c - tip) @ dv) if tip is not None else LEVER_GAP
        s = (dist - LEVER_GAP) + LEVER_FREE + Deff / LEVER_K
        s = float(np.clip(s, 0.03, 0.16))
        self.dbg['strike'] = round(s, 3); self.dbg['Deff'] = round(Deff, 3)
        return np.r_[self.cmd[:2] + dv * s, LEVER_Z]

    def _plan_ball(self, frame):
        """Ramp-ball method (UNTESTED in the simulator - no starts left). Grasp the yellow ball, release it on the ramp
        on the uphill line through the cube. Release-surface height h = 0.032 + 1.065*(D - 0.174) m, the line through
        demo3's two instances (video: surface 0.032 m for cube travel 0.174; exec: 0.065 for 0.205); TCP 0.024 above the
        ramp plane at release (exec 0.022-0.025, video ~0.025); ball grasped 0.018 below its top (demo3 0.017/0.019)."""
        c, t = self._perceive_common(frame)
        b = PC.yellow_ball(frame); r = PC.ramp_model(frame)
        if c is None or t is None or b is None or r is None:
            return None
        D = float(np.linalg.norm(t['xy'] - c['xy']))
        h = float(np.clip(0.032 + 1.065 * (D - 0.174), 0.02, 0.09))
        g = r['down']; plane = lambda p: r['a'] * p[0] + r['b'] * p[1] + r['c']
        zmax = float(np.percentile(r['pts'][:, 2], 98))
        h = min(h, zmax - 0.012)
        best = None
        for sdist in np.arange(0.05, 0.6, 0.005):
            p = c['xy'] - g * sdist
            near = r['pts'][np.linalg.norm(r['pts'][:, :2] - p, axis=1) < 0.015]
            if len(near) < 3:
                continue
            if plane(p) >= h:
                best = p; break
        if best is None:
            return None
        zr = float(plane(best)) + 0.024
        yaw_b = self.cmd[5]
        yaw_r = self._near_yaw(ang(g))
        zg = max(b['top'] - 0.018, 0.015)
        self.cube, self.target = c, t
        self.dbg.update({'cube': np.round(c['xy'], 3).tolist(), 'target': np.round(t['xy'], 3).tolist(), 'ball': np.round(b['xy'], 3).tolist(),
                         'down': np.round(g, 3).tolist(), 'release': np.round(best, 3).tolist() + [round(zr, 3)], 'h': round(h, 3)})
        return [('move', np.r_[b['xy'], 0.20, yaw_b]), ('move', np.r_[b['xy'], zg, yaw_b], 0.006), ('grip', -1.0, 20),
                ('move', np.r_[b['xy'], 0.25, yaw_b], 0.006), ('move', np.r_[best, 0.25, yaw_r]),
                ('move', np.r_[best, zr, yaw_r], 0.004), ('pause', 10), ('grip', 1.0, 15),
                ('move', np.r_[best, 0.25, yaw_r], 0.004), ('hold',)]

    def _plan_tool(self, frame):
        T = TEMPLATES[self.method]
        c, t = self._perceive_common(frame)
        ft = PC.find_tool(frame, T['end'], 0.2, 0.45)
        if c is None or t is None or ft is None:
            return None
        h, e = ft
        gxy = h['c'] + GRASP_BIAS
        yaw_g = self._near_yaw(ang(e['xy'] - h['c']))
        self.cube, self.target, self.end0, self.gxy = c, t, e['xy'], gxy
        try:
            self.obst = [o for o in PC.obstacles(frame) if np.linalg.norm(o - h['c']) > 0.03]
        except Exception:
            self.obst = []
        self.dbg.update({'cube': np.round(c['xy'], 3).tolist(), 'target': np.round(t['xy'], 3).tolist(),
                         'handle': np.round(h['c'], 3).tolist(), 'end': np.round(e['xy'], 3).tolist()})
        return [('move', np.r_[gxy, LIFT_Z, yaw_g]), ('move', np.r_[gxy, T['zg'], yaw_g], 0.006), ('grip', -1.0, 20),
                ('move', np.r_[gxy, LIFT_Z, yaw_g], 0.006), ('tool_aim',)]

    def _tool_aim(self, frame):
        T = TEMPLATES[self.method]
        yaw = self.cmd[5]
        o = R2(-yaw) @ (self.end0 - self.gxy)
        self.o_tool = o
        c = self.cube['xy']; tg = self.target['xy']
        D = float(np.linalg.norm(tg - c)); u = (tg - c) / max(D, 1e-6); n = np.array([-u[1], u[0]])
        E_des = c + T['rel_u'] * u + T['rel_n'] * n
        alpha = T['alpha']
        if self.method == 'stick':
            # push along the shaft (no torque on the grasp; r05 showed 7 cm end slip at alpha=-0.61) if the TCP is reachable
            for a_try in (0.0, -0.15, 0.15, -0.3, 0.3, -0.45, -0.608):
                y0 = ang(u) + a_try - ang(o); t0 = E_des - R2(y0) @ o
                if LOW_BOX[0] <= t0[0] <= LOW_BOX[1] and LOW_BOX[2] <= t0[1] <= LOW_BOX[3]:
                    alpha = a_try
                    break
        self.alpha_used = alpha
        yaw_p = self._yaw_in_window(ang(u) + alpha - ang(o))
        tcp_des = E_des - R2(yaw_p) @ o
        tcp_pre = tcp_des - T['back'] * u
        s = D + T['extra'] + T['back']
        tcp_end = tcp_pre + s * u
        # pull-slide compensation only if the gripper path stays >= 0.15 m (hand half-width 0.11 + margin) from other objects
        # (r10: the hand rolled a ball 0.108 m from the TCP; r03's straight pull past the same ball was fine)
        self.slide = T.get('slide', 0.0)
        if self.slide:
            nn = np.array([-u[1], u[0]]); start = tcp_pre + T['back'] * u
            for sl in (self.slide, 0.03, 0.02, 0.0):
                h = (tg - c) + sl * nn; end = start + h
                clear = min([self._seg_dist(o, start, end) for o in getattr(self, 'obst', [])] + [1.0])
                if clear >= 0.15 or sl == 0.0:
                    self.slide = sl; break
            self.dbg['slide'] = self.slide
        self.dbg.update({'D': round(D, 3), 'yaw_p': round(float(yaw_p), 3), 'tcp_des': np.round(tcp_des, 3).tolist(), 'push': round(s, 3)})
        return [('move', np.r_[self.cmd[:2], LIFT_Z, yaw_p], 0.006, 0.03), ('move', np.r_[tcp_pre, LIFT_Z, yaw_p], 0.006),
                ('move', np.r_[tcp_pre, T['zp'], yaw_p], 0.005), ('pause', 10),
                ('move', np.r_[tcp_pre + T['back'] * u, T['zp'], yaw_p], 0.003), ('push_servo', T['zp'], yaw_p), ('pause', 20), ('hold',)]

    def _push_servo(self, frame, zp, yaw_p):
        """Closed-loop push/pull by pusher tracking: every 4 steps the tool end E is re-targeted to sit just behind the
        cube on the cube->target line (template contact offset + press depth). Returns True when finished."""
        T = TEMPLATES[self.method]
        ps = self.__dict__.setdefault('ps', {'n': 0, 'goal': None, 'last_c': None, 'stall': 0, 'fixed': T.get('mode') == 'fixed'})
        tg = self.target['xy']
        if ps['n'] % 4 == 0:
            c = PC.pick_best(PC.cube_candidates(frame, use_sam=False))
            if c is not None and np.linalg.norm(c['xy'] - self.cube['xy']) < 0.35:
                cx = c['xy']; r = tg - cx; dist = float(np.linalg.norm(r)); rh = r / max(dist, 1e-6); nh = np.array([-rh[1], rh[0]])
                self.dbg.update({'cube_now': np.round(cx, 3).tolist(), 'rem': round(dist, 3)})
                u0 = self.target['xy'] - self.cube['xy']; u0 = u0 / max(np.linalg.norm(u0), 1e-6)
                if dist < 0.010 or float(r @ u0) < 0.004:
                    return True
                if T.get('mode') == 'fixed':
                    ps['last_c'] = cx
                depth = 0.012 if dist > 0.03 else 0.007
                # lateral integral: cube left of the start->target line -> contact further left (pushes it back)
                u0 = self.target['xy'] - self.cube['xy']; u0 = u0 / max(np.linalg.norm(u0), 1e-6); n0 = np.array([-u0[1], u0[0]])
                lat = float((cx - self.cube['xy']) @ n0)
                ps['ilat'] = 0.0  # lateral integral disabled (sign not validated)
                E_goal = cx + rh * (T['contact_u'] + depth) + nh * (T['rel_n'] + ps['ilat'])
                ps['goal'] = E_goal - R2(self.cmd[5]) @ self.o_tool
                ps['last_c'] = cx
        ps['n'] += 1
        if ps.get('fixed'):
            # pull vector = (target - cube) + slide * n : cancels the cube's slide along the crossbar (-0.040 n, r03)
            v = self.target['xy'] - self.cube['xy']; u0 = v / max(np.linalg.norm(v), 1e-6); n0 = np.array([-u0[1], u0[0]])
            h = v + getattr(self, 'slide', T.get('slide', 0.0)) * n0; hd = h / np.linalg.norm(h)
            sp = 0.003 if self.dbg.get('rem', 1.0) > 0.04 else 0.0015
            self.cmd[:2] = self.cmd[:2] + sp * hd; self.cmd[2] = zp
            ps['moved'] = ps.get('moved', 0.0) + sp
            return ps['moved'] > float(np.linalg.norm(h)) + 0.06
        if ps['goal'] is not None:
            d = ps['goal'] - self.cmd[:2]; nd = np.linalg.norm(d)
            vmax = 0.003 if self.dbg.get('rem', 1.0) > 0.05 else 0.0015
            if nd > vmax:
                d = d / nd * vmax
            self.cmd[:2] = self.cmd[:2] + d; self.cmd[2] = zp
        return ps['n'] > 900

    def act(self, frame: dict):
        self.step += 1
        try:
            if self.plan is None:
                if (self.step - 1) % 10:
                    return [float(v) for v in self.cmd[:6]] + [self.grip]
                if self.method == 'lever':
                    self.plan = self._plan_lever(frame)
                elif self.method in TEMPLATES:
                    self.plan = self._plan_tool(frame)
                elif self.method == 'ball':
                    self.plan = self._plan_ball(frame)
                else:
                    self.plan = [('hold',)]
                if self.plan is None:
                    self.dbg['err'] = 'perception failed'
                    return [float(v) for v in self.cmd[:6]] + [self.grip]
            if self.seg_i < len(self.plan):
                s = self.plan[self.seg_i]
                if s[0] == 'move':
                    vm = s[2] if len(s) > 2 else MAX_STEP; wm = s[3] if len(s) > 3 else MAX_DYAW
                    if self._step_to(s[1], vm, wm):
                        self.seg_i += 1
                elif s[0] == 'jump':
                    self.cmd[:3] = s[1][:3]; self.cmd[5] = self.cmd[5] + wrap(s[1][3] - self.cmd[5]); self.seg_i += 1
                elif s[0] == 'grip':
                    self.grip = s[1]; self.wait += 1
                    if self.wait >= s[2]:
                        self.wait = 0; self.seg_i += 1
                elif s[0] == 'pause':
                    self.wait += 1
                    if self.wait >= s[1]:
                        self.wait = 0; self.seg_i += 1
                elif s[0] == 'push_servo':
                    if self._push_servo(frame, s[1], s[2]):
                        self.seg_i += 1
                elif s[0] == 'tool_aim':
                    self.plan = self.plan[:self.seg_i] + self._tool_aim(frame)
                elif s[0] in ('lever_fix', 'lever_slide'):
                    extra = self._lever_fix(frame) if s[0] == 'lever_fix' else self._lever_slide(frame)
                    self.plan = self.plan[:self.seg_i] + extra + self.plan[self.seg_i + 1:]
                elif s[0] == 'lever_servo':
                    if self.wait % 6 == 0:
                        done = self._lever_servo_step(frame, s[1])
                        if done:
                            self.wait = 0; self.seg_i += 1; self.lev['n'] = 0
                            return [float(v) for v in self.cmd[:6]] + [float(self.grip)]
                    self.wait += 1
                    if getattr(self, 'servo_goal', None) is not None:
                        self._step_to(self.servo_goal, 0.003, 0.006)
                elif s[0] == 'lever_strike':
                    self.cmd[:3] = self._lever_strike(); self.seg_i += 1
                elif s[0] == 'lever_aim':
                    self.plan = self.plan[:self.seg_i] + self._lever_aim(frame)
                elif s[0] == 'hold':
                    pass
            self.dbg['seg'] = self.seg_i
        except Exception as ex:
            self.dbg['exc'] = repr(ex)[:200]
        return [float(v) for v in self.cmd[:6]] + [float(self.grip)]

    def debug_state(self) -> dict:
        return dict(self.dbg)
