"""Helpers for the StopCube controller: depth perception, arrival counting, arrival prediction, press-latency model.
All constants are measured from the demonstrations (see TOOLS.md)."""
import re
import numpy as np
from scipy import ndimage

# ---- measured constants (TOOLS.md) ----
OBJ_MIN_Z = 0.005        # m, above-table threshold (table z ~ 0.000-0.001 in demos)
OBJ_MAX_Z = 0.07         # m, objects are <= 0.033 tall; robot links above
ROBOT_BASE_MIN_ZMAX = 0.06  # static blob reaching higher than this = robot base (zmax 0.11 in demos)
CUBE_ABOVE_STATIC = 0.006   # m, cube pixel must exceed the static height map by this
R_IN, R_OUT = 0.025, 0.045  # m, arrival hysteresis on cube-target distance (true arrivals <=0.01, non-arrival passes >=0.06)
PRESS_ABOVE_CAP = 0.003     # press registers when TCP z < cap top + 0.003 (demos: 0.0354..0.0376 vs cap 0.033)
BUTTON_XY_OFFSET = np.array([-0.006, 0.0])  # demos: final TCP - cap centroid = (-0.010..-0.011, -0.004..0.003)
WARP = True
DYN = np.array([0.584, 0.382, -0.358])      # fitted TCP response model (rmse 0.05 mm per step)

ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
       "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20}
CARD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
        "eighteen": 18, "nineteen": 19, "twenty": 20}


def parse_count(goal):
    g = goal.lower()
    m = re.search(r"(\d+)\s*(st|nd|rd|th)\b", g)
    if m:
        return int(m.group(1))
    tens = {"twenty": 20, "thirty": 30, "forty": 40}
    m = re.search(r"\b(twenty|thirty|forty)[-\s]?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b", g)
    if m:
        return tens[m.group(1)] + ORD[m.group(2)]
    for w, n in (("thirtieth", 30), ("fortieth", 40)):
        if re.search(r"\b" + w + r"\b", g):
            return n
    for w, n in sorted(ORD.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + w + r"\b", g):
            return n
    if re.search(r"\bonce\b", g):
        return 1
    if re.search(r"\btwice\b", g):
        return 2
    m = re.search(r"\b(\d+)\s+times?\b", g)
    if m:
        return int(m.group(1))
    for w, n in CARD.items():
        if re.search(r"\b" + w + r"\s+times?\b", g):
            return n
    m = re.search(r"\b(\d+)\b", g)
    if m:
        return int(m.group(1))
    return 1


def cloud(depth_mm, K, E):
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[d <= 0] = np.nan
    return P


def static_objects(Hs, P):
    """Components of the static height map. Returns list of dicts (robot base removed)."""
    z = np.nan_to_num(Hs, nan=0.0)
    lab, n = ndimage.label(z > OBJ_MIN_Z)
    objs = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 15:
            continue
        zz = z[m]; zmax = float(zz.max())
        if zmax > ROBOT_BASE_MIN_ZMAX:
            continue
        xy = P[..., :2][m]
        ok = np.isfinite(xy).all(1)
        if ok.sum() < 5:
            continue
        xy = xy[ok]; zz = zz[ok]
        top = xy[zz > zmax - 0.004]
        ext = xy.max(0) - xy.min(0)
        f_mid = float(np.mean((zz > 0.4 * zmax) & (zz < 0.6 * zmax)))  # base plateau at ~half height (button)
        objs.append({"xy": xy.mean(0), "top_xy": top.mean(0), "zmax": zmax, "n": int(m.sum()), "f_mid": f_mid,
                     "radius": float(np.mean(ext) / 2), "mask": m})
    return objs


def find_cube(P, Hs, eef_xy=None, eef_z=1.0, excl=None):
    z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (z > OBJ_MIN_Z) & (z < OBJ_MAX_Z) & (z > np.nan_to_num(Hs, nan=0.0) + CUBE_ABOVE_STATIC)
    m &= np.isfinite(z)
    if eef_xy is not None and eef_z < 0.25:
        m &= np.hypot(P[..., 0] - eef_xy[0], P[..., 1] - eef_xy[1]) > 0.07
    if excl is not None:
        m &= ~excl
    if m.sum() < 4:
        return None
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    i = int(np.argmax(sizes)) + 1
    if sizes[i - 1] < 4:
        return None
    pts = P[lab == i]
    zmax = np.nanmax(pts[:, 2])
    top = pts[pts[:, 2] > zmax - 0.004]
    return top[:, :2].mean(0)


def seg_closest(p0, p1, g):
    """closest approach of segment p0->p1 to g: (dist, u in [0,1])."""
    d = p1 - p0; L2 = float(d @ d)
    u = 0.0 if L2 < 1e-12 else float(np.clip((g - p0) @ d / L2, 0, 1))
    return float(np.linalg.norm(p0 + u * d - g)), u


def arrivals(track, g):
    """track: (T,2) with NaN rows. Returns (list of arrival times (continuous, obs-time units), in_progress)."""
    T = len(track); out = []; state_in = False; best = None
    last = None
    for t in range(T):
        p = track[t]
        if not np.isfinite(p).all():
            continue
        if last is not None and t - last[0] <= 6:
            d, u = seg_closest(last[1], p, g); tc = last[0] + u * (t - last[0])
        else:
            d = float(np.linalg.norm(p - g)); tc = t
        dp = float(np.linalg.norm(p - g))
        if not state_in:
            if d < R_IN:
                state_in = True; best = (d, tc)
        elif d < best[0]:
            best = (d, tc)
        if state_in and dp > R_OUT:
            out.append(best[1]); state_in = False; best = None
        last = (t, p)
    if state_in:
        out.append(best[1])  # in progress (counted at entry)
    return out, state_in


def predict_next(track, arr, t, g, in_progress):
    """Predict time of the next arrival after t (obs-time units). Returns (t_next, method)."""
    p = track[t]
    if not np.isfinite(p).all():
        return None, "nopos"
    v = track[t] - track[t - 1] if t >= 1 and np.isfinite(track[t - 1]).all() else None
    done = arr[:-1] if in_progress else arr
    if len(done) >= 1 and v is not None:
        a_last = done[-1]
        best = None
        for s in range(int(np.floor(a_last)), 0, -1):
            ps, ps0 = track[s], track[s - 1]
            if not (np.isfinite(ps).all() and np.isfinite(ps0).all()):
                continue
            c = np.linalg.norm(ps - p) + 0.5 * np.linalg.norm((ps - ps0) - v)
            if best is None or c < best[0]:
                best = (c, s)
            if best[0] < 0.012 and s < best[1] - 3:
                break  # most recent good match found
        if best is not None and best[0] < 0.02:
            s = best[1]
            nxt = [a for a in done if a > s - 0.5]
            if nxt:
                frac = 0.0
                if s + 1 < len(track) and np.isfinite(track[s + 1]).all():
                    d = track[s + 1] - track[s]
                    if d @ d > 1e-12:
                        frac = float((p - track[s]) @ d / (d @ d))
                if frac <= 0.0:
                    d = track[s] - track[s - 1]
                    if d @ d > 1e-12:
                        frac = min(0.0, float((p - track[s]) @ d / (d @ d)))
                frac = float(np.clip(frac, -0.5, 0.5))
                tta = nxt[0] - (s + frac)
                # time-warp by the local speed ratio (cycle speeds differ by up to ~20% in the demos)
                ratio = 1.0
                if WARP and s >= 2 and t >= 2:
                    def spd(i):
                        a, b = track[i - 2], track[i]
                        return np.linalg.norm(b - a) / 2 if np.isfinite(a).all() and np.isfinite(b).all() else np.nan
                    vs_, vt_ = spd(s), spd(t)
                    if np.isfinite(vs_) and np.isfinite(vt_) and vt_ > 1e-4:
                        ratio = float(np.clip(vs_ / vt_, 0.7, 1.4))
                tta *= ratio
                if tta > 0.2:
                    return t + tta, "phase"
    if len(done) >= 2:
        per = done[-1] - done[-2]
        tn = done[-1] + per
        while tn <= t:
            tn += per
        return tn, "interval"
    if v is not None and v @ v > 1e-8:
        tc = float((g - p) @ v / (v @ v))
        miss = float(np.linalg.norm(p + tc * v - g))
        if 0 < tc <= 8 and miss < R_IN:
            return t + tc, "linear"
    return None, "none"


def press_steps(z0, vz0, z_th, rate=0.01, zmin=0.01, nmax=60):
    """Simulate descent with the fitted TCP model. Returns i: the press registers during action i (0 = trigger action),
    so the post-press observation time is trigger_step + i + 1."""
    z_prev, z = z0 - vz0, z0
    cmd_prev = z0
    for i in range(nmax):
        cmd = max(z0 - rate * (i + 1), zmin)
        zn = z + DYN @ [z - z_prev, cmd - z, cmd_prev - z]
        z_prev, z, cmd_prev = z, zn, cmd
        if z < z_th:
            return i
    return nmax


def find_blobs(P, Hs, eef_xy=None, eef_z=1.0, min_px=4, rgb=None):
    """All moving blobs (standing above the static map): list of (top-face xy centroid, n_pixels)."""
    z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (z > OBJ_MIN_Z) & (z < OBJ_MAX_Z) & (z > np.nan_to_num(Hs, nan=0.0) + CUBE_ABOVE_STATIC)
    m &= np.isfinite(z)
    if eef_xy is not None and eef_z < 0.25:
        m &= np.hypot(P[..., 0] - eef_xy[0], P[..., 1] - eef_xy[1]) > 0.07
    if m.sum() < min_px:
        return []
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        k = int(mm.sum())
        if k < min_px:
            continue
        pts = P[mm]
        zmax = np.nanmax(pts[:, 2])
        top = pts[pts[:, 2] > zmax - 0.004]
        col = None
        if rgb is not None:
            c = np.asarray(rgb, float)[mm] / 255.0
            col = c.mean(0) / max(c.mean(), 0.05)   # chromaticity (brightness-normalised)
        out.append((top[:, :2].mean(0), k, col))
    return out


class MultiTracker:
    """Nearest-neighbour association of moving blobs into tracks (handles moving distractors)."""
    GATE = 0.06      # m; cube moves <= 3.3 cm/step in the demos
    COLW = 0.1       # m per unit chromaticity difference
    MAX_AGE = 15     # steps a track may coast unseen (merges, occlusion)

    def __init__(self):
        self.tracks = []   # each: {"pos": list of xy or None per step, "last": (t, xy), "n": count}

    def _predict(self, tr, t):
        lt, lp = tr["last"]
        v = tr.get("vel")
        if v is None:
            return lp
        return lp + v * (t - lt)

    def update(self, t, blobs):
        for tr in self.tracks:
            tr["pos"].append(None)
        live = [tr for tr in self.tracks if t - tr["last"][0] <= self.MAX_AGE]
        from scipy.optimize import linear_sum_assignment
        nT, nB = len(live), len(blobs)
        used_t, used_b, merged_b = set(), set(), set()
        if nT and nB:
            cost = np.full((nT, nB), 1e3)
            for ti, tr in enumerate(live):
                pred = self._predict(tr, t)
                gate = self.GATE + 0.005 * (t - tr["last"][0] - 1)
                for bi in range(nB):
                    d = float(np.linalg.norm(blobs[bi][0] - pred))
                    if d < gate:
                        cdiff = 0.0
                        if tr.get("col") is not None and blobs[bi][2] is not None:
                            cdiff = float(np.linalg.norm(blobs[bi][2] - tr["col"]))
                        cost[ti, bi] = d + self.COLW * cdiff
            # merged blobs (much larger than the track's object): the track coasts on its prediction
            for ti, tr in enumerate(live):
                typ = tr.get("size")
                for bi in range(nB):
                    if cost[ti, bi] < 1e3 and typ is not None and tr["n"] >= 3 and blobs[bi][1] > 1.35 * typ + 8:
                        cost[ti, bi] = 1e3; merged_b.add(bi); used_t.add(ti)
            rows, cols = linear_sum_assignment(cost)
            for ti, bi in zip(rows, cols):
                if cost[ti, bi] >= 1e3 or ti in used_t:
                    continue
                used_t.add(ti); used_b.add(bi)
                tr = live[ti]; p, size, col = blobs[bi]
                lt, lp = tr["last"]
                vnew = (p - lp) / (t - lt)
                tr["vel"] = vnew if tr.get("vel") is None else 0.5 * vnew + 0.5 * tr["vel"]
                typ = tr.get("size")
                tr["size"] = float(size) if typ is None else 0.95 * typ + 0.05 * float(size)
                if col is not None:
                    tr["col"] = col if tr.get("col") is None else 0.9 * tr["col"] + 0.1 * col
                tr["pos"][t] = p; tr["last"] = (t, p); tr["n"] += 1
        for bi in range(len(blobs)):
            if bi not in used_b and bi not in merged_b:
                pos = [None] * (t + 1); pos[t] = blobs[bi][0]
                self.tracks.append({"pos": pos, "last": (t, blobs[bi][0]), "n": 1, "vel": None,
                                    "size": float(blobs[bi][1]), "col": blobs[bi][2]})

    def array(self, tr):
        return np.array([p if p is not None else (np.nan, np.nan) for p in tr["pos"]], float)

    def best_track(self, target_xy=None, min_n=10):
        """The cube: among long tracks, the one passing closest to the target (else the longest)."""
        cands = [tr for tr in self.tracks if tr["n"] >= min_n] or self.tracks
        if not cands:
            return None
        if target_xy is None:
            return max(cands, key=lambda tr: tr["n"])
        def score(tr):
            a = self.array(tr); ok = np.isfinite(a).all(1)
            if not ok.any():
                return (0, -1e9)
            d = np.linalg.norm(a[ok] - target_xy, axis=1)
            visits = int(np.sum((d[1:] < R_IN) & (d[:-1] >= R_IN))) + int(d[0] < R_IN)
            return (visits, -float(d.min()))
        return max(cands, key=score)
