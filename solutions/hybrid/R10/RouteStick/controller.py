"""RouteStick controller: re-draw the conditioning video's stick path in the current layout.

start(): - video TCP path while drawing -> line coordinates (s along the disc row in spacings, n across) of the
           video layout (discs/obstacles from depth of video frame 0)
         - same line frame detected in the first execution frame -> path mapped into the current layout
         - stick length from wrist depth (lowest near point relative to the TCP), video vs now -> drawing height
         - short stick (hand below obstacle tops): yaw follows the tangent of the arc around the current obstacle,
           with lift / unwind / lower at each disc (as the expert does); long stick: constant yaw.
act():   follows a precomputed per-step target list; pauses if the measured TCP lags > 25 mm.
"""
import numpy as np

import routelib as R

ROLL, PITCH = np.pi, 0.0
V_DRAW_LONG = 0.005     # m/step  (video drawing speed ~5 mm/step)
V_DRAW_SHORT = 0.0033   # m/step  (expert exec drawing 3.3 mm/step median)
V_MOVE = 0.010          # m/step for approach
W_MAX = 0.07            # rad/step yaw rate (expert max ~0.088)
LIFT = 0.035            # m lift for unwinding at discs (expert: 0.035)
DWELL = 8               # steps held at the lifted pose
LIFT_ALL = False        # lift at every disc in tangent mode (r07/r08: did not help on ep2) -> off
Z_ADJ = 0.004           # m added to the tip-height-matched drawing height (expert vs formula: 0 / +6 / +5 mm)
LAG_PAUSE = 0.025
MAX_PAUSE = 30
HAND_BOTTOM = 0.090   # m, lowest hand points above the TCP (front depth, r05)
HAND_CLEAR = 0.020    # m, wanted clearance of the hand bottom over obstacle tops
END_SHIFT = 0.0       # m outward shift at end discs (tangent mode); 0.010 tried in r08, did not help -> off
END_BLEND = 0.030     # m blend radius of that shift
CLEAR_B = 0.100       # m, across-row clearance of the arc from the obstacle centre in tangent mode


def _seg_lin(a, b, vmax, wmax):
    """Per-step targets from pose a to b ([x,y,z,yaw]) with linear / yaw rate limits (excludes a)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = int(max(1, np.ceil(np.linalg.norm(b[:3] - a[:3]) / vmax), np.ceil(abs(b[3] - a[3]) / wmax)))
    t = np.arange(1, n + 1)[:, None] / n
    return a + (b - a) * t


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal
        self.plan = None
        self.i = 0
        self.npause = 0
        self.info = {}

    # ------------------------------------------------------------------ planning
    def start(self, video: dict) -> None:
        def fr(t):
            return {k: (video[k] if k.endswith("intrinsic") else video[k][t]) for k in video}
        e = np.asarray(video["eef_state"], float)
        self.home = e[-1].copy()
        try:
            self._plan(fr(0), fr(len(e) - 1), e[:-1])
        except Exception as ex:  # noqa: BLE001
            self.info["plan_error"] = f"{type(ex).__name__}: {ex}"[:200]
            self.plan = None
            try:
                self._fallback(e[:-1])
            except Exception as ex2:  # noqa: BLE001
                self.info["fallback_error"] = str(ex2)[:200]
                self.plan = np.array([[*self.home[:3], self.home[5]]])

    def _fallback(self, ev):
        xy, zv, _ = R.video_drawing_path(ev)
        p = R.resample(xy, V_DRAW_LONG)
        tr = [np.array([*self.home[:3], self.home[5]])]
        tr += list(_seg_lin(tr[-1], [p[0, 0], p[0, 1], zv + 0.08, 0.0], V_MOVE, W_MAX))
        tr += list(_seg_lin(tr[-1], [p[0, 0], p[0, 1], zv, 0.0], V_MOVE / 2, W_MAX))
        tr += [np.array([q[0], q[1], zv, 0.0]) for q in p]
        self.plan = np.array(tr); self.info["mode"] = "fallback"

    def _plan(self, f0, fe, ev):
        Lv = R.detect_layout(f0); Le = R.detect_layout(fe)
        Fv = R.line_frame(Lv); Fe = R.line_frame(Le, ref_u=Fv["u"])
        xy, zv, _ = R.video_drawing_path(ev)
        sn = R.to_line(xy, Fv)
        sn = R.resample(sn, 0.01)                       # ~1.5 mm in world
        sn = R.smooth(sn, 2)
        off_v = R.stick_offset(f0); off_e = R.stick_offset(fe)
        if off_v is None or off_e is None:
            off_v = off_e = 0.0
        otop = Le["obstacle_top"]
        # expert rule: keep the physical stick tip at the video height (+Z_ADJ), never above the video's TCP height
        # (r10: at TCP 0.074 vs video/expert 0.070 the long-stick path was drawn but no disc registered / no success)
        z_tip = min(zv, zv + off_v - off_e + Z_ADJ)
        # The trail is rendered at the TCP, but drawing only happens with the physical stick tip low (r06).
        z_draw = z_tip   # r06: at TCP z = 0.06 with the short stick (tip 0.113) nothing was drawn -> tip height matters
        tangent = z_draw + HAND_BOTTOM < otop + 0.005    # hand would be at obstacle height -> expert tangent-yaw mode
        z_safe = max(z_draw + 0.06, otop + 0.04 - off_e)
        self.info.update(z_tip=round(z_tip, 4), mode="tangent" if tangent else "fixed", z_draw=round(z_draw, 4), off_v=round(off_v, 4),
                         off_e=round(off_e, 4), sp_v=round(Fv["spacing"], 4), sp_e=round(Fe["spacing"], 4),
                         n_discs=int(Fe["n_discs"]), z_safe=round(z_safe, 4))
        nd = max(2, Fe["n_discs"])
        # segments: split at every disc visit (closest approach within 0.15 spacing of a disc)
        s = sn[:, 0]
        dd = np.min(np.hypot(s[:, None] - np.arange(nd)[None, :], sn[:, 1:2]), axis=1)
        near = dd < 0.15
        bounds = [0]
        t = 0
        while t < len(s):
            if near[t]:
                u = t
                while u + 1 < len(s) and near[u + 1]:
                    u += 1
                bmin = t + int(np.argmin(dd[t:u + 1]))
                if bmin - bounds[-1] > 5:
                    bounds.append(bmin)
                t = u + 1
            else:
                t += 1
        if len(s) - 1 - bounds[-1] > 5:
            bounds.append(len(s) - 1)
        else:
            bounds[-1] = len(s) - 1
        # exec world xy: along-row coordinate scales with the disc spacing, across-row offset kept in metres
        if len(bounds) > 2:   # drop the lead-in before the first disc visit (descent lands on the disc)
            lead = np.sum(np.linalg.norm(np.diff(sn[:bounds[1] + 1], axis=0), axis=1))
            if lead < 0.3:
                bounds = bounds[1:]
        W = Fe["origin"] + (sn[:, :1] * Fe["spacing"]) * Fe["u"] + (sn[:, 1:2] * Fv["spacing"]) * Fe["nv"]
        segs = []
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            pts = W[a:b + 1]
            if len(pts) < 2:
                continue
            if tangent:   # keep the low hand clear of the obstacle, expert-shaped arc
                sp0 = R.to_line(pts, Fe)[:, 0]
                j0 = np.full(len(sp0), np.clip(np.floor(np.mean(sp0)), 0, nd - 2)) if np.ptp(sp0) <= 1.3 \
                    else np.clip(np.floor(sp0), 0, nd - 2)
                c0 = R.from_line(np.c_[j0 + 0.5, np.zeros(len(j0))], Fe)
                rv = pts - c0
                rn = np.linalg.norm(rv, axis=1) + 1e-9
                sinp = np.abs(rv @ Fe["nv"]) / rn
                a_ = 0.5 * Fe["spacing"]
                rmin = a_ + max(0.0, CLEAR_B - a_) * sinp ** 2   # expert exec arcs: r = a + (B-a) sin^2(phi)
                pts = c0 + rv * (np.maximum(rn, rmin) / rn)[:, None]
                # end discs have one neighbouring obstacle: shift the approach outward along the row (r05/r07: the end
                # obstacle toppled when the hand arrived at the end disc; the expert's run tipped it too)
                sl = R.to_line(pts, Fe)
                for m_end, sgn in ((0, -1.0), (nd - 1, 1.0)):
                    dd_ = np.hypot(sl[:, 0] - m_end, sl[:, 1] * Fv["spacing"] / Fe["spacing"]) * Fe["spacing"]
                    w_ = np.clip(1.0 - dd_ / END_BLEND, 0.0, 1.0)
                    pts = pts + (sgn * END_SHIFT * w_)[:, None] * Fe["u"][None, :]
                pts = R.smooth(pts, 2)
            pts = R.resample(pts, V_DRAW_SHORT if tangent else V_DRAW_LONG)
            if tangent:   # expert: yaw = direction of motion + pi/2 (mod pi), measured to +-0.02 rad
                g = np.gradient(R.smooth(pts, 3), axis=0)
                psi = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
                th = np.unwrap(2 * (psi + np.pi / 2)) / 2      # mod-pi orientation, continuous
                kk = np.round(-(th.min() + th.max()) / 2 / np.pi)
                yaw = th + kk * np.pi
            else:
                yaw = np.full(len(pts), float(self.home[5]))
            segs.append(np.c_[pts, np.full(len(pts), z_draw), yaw])
        self.info["n_segments"] = len(segs); self._segs = segs; self._bounds = bounds; self._sn = sn
        cur = np.array([*self.home[:3], self.home[5]])
        tr = [cur]
        first = segs[0][0]
        tr += list(_seg_lin(tr[-1], [first[0], first[1], z_safe, first[3]], V_MOVE, W_MAX))
        tr += list(_seg_lin(tr[-1], [first[0], first[1], z_draw, first[3]], V_MOVE / 2, W_MAX))
        for k, sg in enumerate(segs):
            if k > 0:
                last = tr[-1]
                if (tangent and LIFT_ALL) or abs(sg[0, 3] - last[3]) > 0.15 or np.linalg.norm(sg[0, :2] - last[:2]) > 0.01:
                    # tangent mode: lift at every disc (hand bottom above the obstacle tops while turning / reversing;
                    # r05: a reversal without lift tipped the end obstacle), short dwell lets a nudged obstacle settle
                    up = [last[0], last[1], last[2] + LIFT, last[3]]
                    tr += list(_seg_lin(last, up, 0.004, W_MAX))
                    tr += [np.array(up)] * DWELL
                    tr += list(_seg_lin(tr[-1], [sg[0, 0], sg[0, 1], z_draw + LIFT, sg[0, 3]], 0.004, W_MAX))
                    tr += list(_seg_lin(tr[-1], sg[0], 0.004, W_MAX))
            for q in sg:
                tr += list(_seg_lin(tr[-1], q, 1.0, W_MAX))  # path already resampled; only yaw-rate limit
        self.plan = np.array(tr)
        self.info["plan_len"] = len(tr)

    # ------------------------------------------------------------------ control
    def act(self, frame: dict):
        if self.plan is None:
            return [*self.home[:3], ROLL, PITCH, self.home[5], -1.0]
        cur = np.asarray(frame["eef_state"], float)
        if self.i > 0:
            prev = self.plan[min(self.i - 1, len(self.plan) - 1)]
            lag = np.linalg.norm(cur[:3] - prev[:3])
            if lag < LAG_PAUSE:
                self.npause = 0
            elif self.i < len(self.plan) and self.npause < MAX_PAUSE:
                self.npause += 1
                self.info["pauses"] = self.info.get("pauses", 0) + 1
                q = prev
                return [float(q[0]), float(q[1]), float(q[2]), ROLL, PITCH, float(q[3]), -1.0]
            # lag persisted for MAX_PAUSE steps: keep going (npause stays saturated until the lag recovers)
        q = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return [float(q[0]), float(q[1]), float(q[2]), ROLL, PITCH, float(q[3]), -1.0]

    def debug_state(self) -> dict:
        return {"i": int(self.i), "n": int(0 if self.plan is None else len(self.plan)), **self.info}
