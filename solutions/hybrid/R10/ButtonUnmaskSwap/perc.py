"""Perception + multi-container tracker for ButtonUnmaskSwap (all geometry from depth + calibration).
Numbers used here were measured from the demonstrations (see TOOLS.md)."""
import numpy as np
import cv2
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

X0, X1, Y0, Y1, CELL = -0.45, 0.35, -0.45, 0.45, 0.005
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))
_vv, _uu = np.mgrid[0:256, 0:256]
FINGER_ROWS = _vv >= 185

# measured (demos): table z=0, cube top 0.034, button top 0.033, container top 0.073
CUBE_ZLO, CUBE_ZHI = 0.008, 0.045
BAND_ZLO, BAND_ZHI = 0.045, 0.085
TALL_ZLO, TALL_ZHI = 0.095, 0.45

# reference hues (OpenCV H 0..180) measured from demo cubes
COLOR_REF = {"red": 0, "orange": 21, "yellow": 30, "green": 60, "cyan": 90, "blue": 120, "purple": 141,
             "violet": 141, "magenta": 150, "pink": 165}
ACHROM = {"black": 45, "white": 200, "gray": 120, "grey": 120}


def world_points(depth_mm, K, E):
    D = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    pc = np.stack([(_uu + 0.5 - K[0, 2]) / K[0, 0] * D, (_vv + 0.5 - K[1, 2]) / K[1, 1] * D, D], -1)
    W = (pc - E[:3, 3]) @ E[:3, :3]
    W[D <= 0] = np.nan
    return W


def _in_table(W):
    with np.errstate(invalid="ignore"):
        return (W[..., 0] > X0) & (W[..., 0] < X1 - 1e-6) & (W[..., 1] > Y0) & (W[..., 1] < Y1 - 1e-6)


def _grid(P):
    G = np.zeros((NX, NY), np.int32)
    if len(P):
        ix = ((P[:, 0] - X0) / CELL).astype(int); iy = ((P[:, 1] - Y0) / CELL).astype(int)
        np.add.at(G, (ix, iy), 1)
    return G


def cell_xy(ix, iy):
    return X0 + (np.asarray(ix) + 0.5) * CELL, Y0 + (np.asarray(iy) + 0.5) * CELL


def low_objects(frame, cam):
    """Objects on the table below container height (cubes, buttons): list of dict(xy, n, rgb, hsv, zmax)."""
    W = world_points(frame[cam + "_depth_mm"], frame[cam + "_intrinsic"], frame[cam + "_extrinsic"])
    rgb = frame[cam + "_rgb"]
    with np.errstate(invalid="ignore"):
        m = (W[..., 2] > CUBE_ZLO) & (W[..., 2] < CUBE_ZHI + 0.02) & _in_table(W)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        s = lab == i
        if s.sum() < 6:
            continue
        P = W[s]; c = rgb[s].astype(float).mean(0)
        hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_RGB2HSV)[0, 0].astype(int)
        out.append(dict(xy=P[:, :2].mean(0), n=int(s.sum()), rgb=c, hsv=hsv, zmax=float(np.nanmax(P[:, 2])),
                        zmed=float(np.nanmedian(P[:, 2]))))
    return out


def find_buttons(frame):
    """Buttons: the large low-saturation blobs at cube height seen from the wrist camera at home (n~290 px vs cubes ~70)."""
    objs = low_objects(frame, "wrist")
    big = [o for o in objs if o["n"] > 150 and o["zmax"] < 0.045]
    big.sort(key=lambda o: -o["n"])
    return [o["xy"] for o in big[:2]], objs


def cube_colors(objs, colors):
    """Assign each requested colour word to the best matching small coloured blob (greedy)."""
    cubes = [o for o in objs if 25 <= o["n"] <= 150 and o["zmax"] < 0.045]
    res = {}
    used = set()
    for col in colors:
        best, bd = None, 1e9
        for j, o in enumerate(cubes):
            if j in used:
                continue
            h, s, v = o["hsv"]
            if col in COLOR_REF:
                if s < 100:
                    continue
                dh = abs(h - COLOR_REF[col]); dh = min(dh, 180 - dh)
                dist = dh
            elif col in ACHROM:
                if s > 60:
                    continue
                dist = abs(v - ACHROM[col]) / 4.0
            else:
                continue
            if dist < bd:
                bd, best = dist, j
        if best is not None:
            used.add(best); res[col] = (cubes[best]["xy"], bd)
    return res


def container_grid(frame, cams=("front", "wrist"), want_obs=False):
    global TOP_PTS
    G = np.zeros((NX, NY), bool); Gt = np.zeros((NX, NY), bool); Go = np.zeros((NX, NY), bool)
    tops = []
    eef = np.asarray(frame["eef_state"], float)
    for cam in cams:
        W = world_points(frame[cam + "_depth_mm"], frame[cam + "_intrinsic"], frame[cam + "_extrinsic"])
        ok = _in_table(W)
        if cam == "wrist":  # gripper fingers: depth < ~70 mm, only in image rows >= 194 (measured on the demos)
            ok &= ~((np.asarray(frame["wrist_depth_mm"]) < 85) & FINGER_ROWS)
        if eef[2] < 0.14:  # robot hand low: drop points around the TCP column (fingers)
            with np.errstate(invalid="ignore"):
                ok &= ~(np.hypot(W[..., 0] - eef[0], W[..., 1] - eef[1]) < 0.045)
        z = W[..., 2]
        with np.errstate(invalid="ignore"):
            band = W[ok & (z > BAND_ZLO) & (z < BAND_ZHI)]
            tops.append(W[ok & (z > 0.066) & (z < 0.082)][:, :2])
            tall = W[ok & (z > TALL_ZLO) & (z < TALL_ZHI)]
            if want_obs:
                tab = W[ok & (z > -0.01) & (z < 0.02)]
        if want_obs:
            Go |= _grid(tab) > 0
        if want_obs and cam == "front":
            with np.errstate(invalid="ignore"):
                seen = W[ok & (z > -0.01) & (z < BAND_ZHI)]
            fs = _grid(seen) > 0
            ws = np.zeros_like(fs); ws[int((-0.32 - X0) / CELL):int((0.16 - X0) / CELL), int((-0.28 - Y0) / CELL):int((0.28 - Y0) / CELL)] = True
            un = ndimage.binary_opening(ws & ~ndimage.binary_closing(fs, iterations=1), iterations=3)
            lab, n = ndimage.label(un)
            if n:
                sz = ndimage.sum(un, lab, range(1, n + 1))
                un = np.isin(lab, 1 + np.nonzero(sz > 700)[0])
            global FRONT_UNSEEN
            FRONT_UNSEEN = un
        gb = _grid(band) > 0; gt = _grid(tall) > 0
        gt = ndimage.binary_dilation(gt, iterations=2)
        G |= gb & ~gt
        Gt |= gt
    TOP_PTS = np.concatenate(tops) if tops else None
    if want_obs:
        return G, Gt, Go
    return G, Gt


FRONT_UNSEEN = None  # large table regions the front camera cannot see (pillar shadow, arm)
LAST_FREE = None  # cells where the table itself was seen this frame (no container can be there)


def detect_containers(frame, cams=("front", "wrist"), nominal=130, min_cells=30):
    """Container detections: list of (x, y, cells). Touching containers are split by k-means."""
    global LAST_FREE
    G, _, Go = container_grid(frame, cams, want_obs=True)
    # a cell is 'free' if table was seen there and nothing in the band within 3 cm (container half-width)
    LAST_FREE = Go & ~ndimage.binary_dilation(G, iterations=6)
    G = ndimage.binary_closing(G, iterations=1)
    lab, n = ndimage.label(G)
    dets = []
    for i in range(1, n + 1):
        ix, iy = np.nonzero(lab == i)
        a = len(ix)
        if a < min_cells:
            continue
        x, y = cell_xy(ix, iy)
        k = int(round(a / nominal))
        if k >= 2:
            pts = np.stack([x, y], 1).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
            _, lb, cen = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            for j in range(k):
                dets.append((float(cen[j, 0]), float(cen[j, 1]), int((lb.ravel() == j).sum())))
        else:
            dets.append((float(x.mean()), float(y.mean()), a))
    return dets


def top_yaw(frame, xy, radius=0.045):
    """Orientation (rad, modulo pi/2) of the container top face near xy, from wrist+front top-face points."""
    pts = []
    for cam in ("wrist", "front"):
        W = world_points(frame[cam + "_depth_mm"], frame[cam + "_intrinsic"], frame[cam + "_extrinsic"])
        with np.errstate(invalid="ignore"):
            m = (W[..., 2] > 0.066) & (W[..., 2] < 0.082) & (np.hypot(W[..., 0] - xy[0], W[..., 1] - xy[1]) < radius)
        pts.append(W[m][:, :2])
    P = np.concatenate(pts)
    if len(P) < 30:
        return None, None, 0
    rect = cv2.minAreaRect(P.astype(np.float32) * 1000)
    (cx, cy), (w, h), ang = rect
    return np.deg2rad(ang) % (np.pi / 2), np.array([cx, cy]) / 1000.0, len(P)


def ydist(a, b):
    """circular distance of two yaws in degrees modulo 90"""
    return abs((a - b + 45) % 90 - 45)


TOP_PTS = None  # top-face points (z 0.066-0.082) of the last detect_containers call


def det_yaws(dets, radius=0.028):
    """Top-face yaw (deg mod 90) per detection from minAreaRect; None unless the face is cleanly 36-44 mm square
    (measured: an unoccluded container top reads 39-41 mm)."""
    out = []
    P = TOP_PTS
    for d in dets:
        if P is None or len(P) == 0:
            out.append(None); continue
        Q = P[np.hypot(P[:, 0] - d[0], P[:, 1] - d[1]) < radius]
        if len(Q) < 30:
            out.append(None); continue
        (cx, cy), (w, h), a = cv2.minAreaRect(Q.astype(np.float32) * 1000)
        out.append(float(a % 90) if (36 <= w <= 44 and 36 <= h <= 44) else None)
    return out


class Tracker:
    def __init__(self, gate=0.045, gate2=0.3, coast_decay=0.9, use_yaw=True, keep_v=False, g2slope=1.2):
        self.tracks = []  # dict(id, p, v, miss, age, yaw (deg mod 90 or None), yr (deg/step), ymiss)
        self.use_yaw = use_yaw; self.keep_v = keep_v; self.g2slope = g2slope
        self.gate = gate; self.gate2 = gate2; self.coast_decay = coast_decay
        self.vtyp = 0.005
        self.nid = 0

    def init(self, dets):
        for d in dets:
            self.tracks.append(dict(id=self.nid, p=np.array(d[:2]), v=np.zeros(2), miss=0, age=0,
                                    yaw=None, yr=0.0, ymiss=0)); self.nid += 1

    def _ydiff(self, t, ym):
        """|predicted track yaw - measured yaw| (deg, mod 90) and its tolerance; None if unknown."""
        if not self.use_yaw or ym is None or t.get("yaw") is None:
            return None, None
        pred = t["yaw"] + t["yr"] * t["ymiss"]
        return ydist(pred, ym), 4.0 + 0.25 * t["ymiss"]

    def _yupdate(self, t, ym):
        if ym is None:
            t["ymiss"] += 1
            return
        if t.get("yaw") is not None:
            dy = ((ym - t["yaw"] + 45) % 90 - 45) / (t["ymiss"] + 1)
            t["yr"] = float(np.clip(0.8 * t["yr"] + 0.2 * dy, -1.0, 1.0))
        t["yaw"] = ym; t["ymiss"] = 0

    def step(self, dets, frozen=(), free=None, yaws=None):
        """yaws: per detection top-face yaw in degrees mod 90 (None when the top face is not cleanly visible)."""
        if yaws is None:
            yaws = [None] * len(dets)
        T = [t for t in self.tracks if t["id"] not in frozen]
        for t in T:
            t["pred"] = t["p"] + t["v"]
        if free is not None and free.any() and any(t["miss"] > 0 for t in T):
            # a lost container cannot be where the table is visibly empty: move its estimate to the nearest
            # cell that no camera currently sees as free (it is hiding behind the pillar / arm)
            hid = ndimage.binary_erosion(free, iterations=2)
            _, ind = ndimage.distance_transform_edt(hid, return_indices=True)
            for t in T:
                if t["miss"] > 0:
                    ix = int(np.clip((t["pred"][0] - X0) / CELL, 0, NX - 1)); iy = int(np.clip((t["pred"][1] - Y0) / CELL, 0, NY - 1))
                    if hid[ix, iy]:
                        jx, jy = ind[0][ix, iy], ind[1][ix, iy]
                        t["pred"] = np.array(cell_xy(jx, jy), float)
                        if not self.keep_v:
                            t["v"] = np.zeros(2)
        D = np.array([d[:2] for d in dets]) if dets else np.zeros((0, 2))
        matched_t, matched_d = set(), set(); spd = []
        if len(T) and len(D):
            P = np.array([t["pred"] for t in T])
            C = np.hypot(P[:, None, 0] - D[None, :, 0], P[:, None, 1] - D[None, :, 1])
            gates = np.array([self.gate + 0.006 * min(t["miss"], 15) for t in T])
            Cc = np.where(C < gates[:, None], C, 1e3)
            for i, t in enumerate(T):
                for j in range(len(D)):
                    if Cc[i, j] < 1e3:
                        yd, tol = self._ydiff(t, yaws[j])
                        if yd is not None and yd > tol:
                            Cc[i, j] += 0.0015 * (yd - tol)
            r, c = linear_sum_assignment(Cc)
            for i, j in zip(r, c):
                if Cc[i, j] >= 1e3:
                    continue
                t = T[i]; newp = D[j]
                dv = newp - t["p"]
                if t["miss"] > 0:
                    dv = dv / (t["miss"] + 1)
                t["v"] = 0.6 * t["v"] + 0.4 * dv
                sp = np.linalg.norm(t["v"])
                if sp > 0.012:
                    t["v"] *= 0.012 / sp
                spd.append(float(np.hypot(*(newp - t["p"]))) if t["miss"] == 0 else None)
                t["p"] = newp.copy(); t["miss"] = 0; t["age"] += 1
                self._yupdate(t, yaws[j])
                matched_t.add(i); matched_d.add(j)
        spd = [x for x in spd if x is not None]
        if spd:
            self.vtyp = 0.95 * self.vtyp + 0.05 * float(np.percentile(spd, 75))
        # stage 2: lost tracks re-acquire leftover detections (the number of containers is fixed)
        ut = [i for i in range(len(T)) if i not in matched_t]
        ud = [j for j in range(len(D)) if j not in matched_d]
        if ut and ud:
            P = np.array([T[i]["pred"] for i in ut]); Q = D[ud]
            C = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
            g2 = np.array([min(self.gate2, 0.03 + self.g2slope * self.vtyp * T[i]["miss"]) for i in ut])
            Cc = np.where(C < g2[:, None], C, 1e3)
            for a, i in enumerate(ut):
                for b, j in enumerate(ud):
                    if Cc[a, b] < 1e3:
                        yd, tol = self._ydiff(T[i], yaws[j])
                        if yd is not None:
                            Cc[a, b] = 1e3 if yd > tol + 4.0 else Cc[a, b] + 0.004 * yd
            r, c = linear_sum_assignment(Cc)
            for a, b in zip(r, c):
                if Cc[a, b] >= 1e3:
                    continue
                t = T[ut[a]]; t["p"] = Q[b].copy(); t["v"] = np.zeros(2); t["miss"] = 0; t["reacq"] = t.get("reacq", 0) + 1
                self._yupdate(t, yaws[ud[b]])
                matched_t.add(ut[a]); matched_d.add(ud[b])
        for i, t in enumerate(T):
            if i not in matched_t:
                t["p"] = t["pred"]; t["miss"] += 1; t["ymiss"] += 1
                t["v"] *= self.coast_decay
        return [d for j, d in enumerate(dets) if j not in matched_d]

    def get(self, tid):
        for t in self.tracks:
            if t["id"] == tid:
                return t
        return None


def dist_to_unseen(xy):
    """Distance (m) from xy to the nearest large region hidden from the front camera (inf if none)."""
    if FRONT_UNSEEN is None or not FRONT_UNSEEN.any():
        return np.inf
    D = ndimage.distance_transform_edt(~FRONT_UNSEEN) * CELL
    ix = int(np.clip((xy[0] - X0) / CELL, 0, NX - 1)); iy = int(np.clip((xy[1] - Y0) / CELL, 0, NY - 1))
    return float(D[ix, iy])
