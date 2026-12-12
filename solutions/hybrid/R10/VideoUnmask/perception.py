"""Perception helpers for VideoUnmask (pure numpy / cv2; no vision service needed).

Thresholds measured from the demonstrations (see TOOLS.md):
  table plane z ~ 0.000 m; cube pixels are raised 0.004..0.05 m; container tops ~0.06-0.08 m;
  cube hues (OpenCV 0..180): red 0-10, orange 20-30, yellow 30-40, green 60-70, blue 120-130, purple 140-150.
"""
import re

import cv2
import numpy as np

# container-top height band; set per episode by Controller.start() from estimate_top_z (demos: top 0.072 -> 0.055..0.11)
ZLO, ZHI = 0.055, 0.11

COLORS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple"]   # in hue order (used for neighbour fallback)
HUE = {"red": [(0, 9), (168, 180)], "orange": [(10, 24)], "yellow": [(25, 45)], "green": [(46, 84)], "cyan": [(85, 99)],
       "blue": [(100, 135)], "purple": [(136, 167)]}
SYNONYMS = {"violet": "purple", "magenta": "purple", "pink": "purple", "teal": "cyan", "aqua": "cyan", "turquoise": "cyan",
            "gold": "yellow", "golden": "yellow", "crimson": "red", "navy": "blue"}


def world_map(depth_mm, K, E):
    """(H,W) depth -> (H,W,3) world points; NaN where depth invalid."""
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[d <= 0] = np.nan
    return P


def hue_class(h):
    out = np.full(h.shape, -1, int)
    for i, c in enumerate(COLORS):
        for a, b in HUE[c]:
            out[(h >= a) & (h <= b)] = i
    return out


FP_RES, FP_X0 = 0.005, -0.6


def top_grid(P, zlo=None, zhi=None):
    """Top-view occupancy grid (5 mm) of container-top points (zlo<z<zhi, x<0.17) in one view."""
    zlo = ZLO if zlo is None else zlo; zhi = ZHI if zhi is None else zhi
    G = np.zeros((int(1.2 / FP_RES) + 2, int(1.2 / FP_RES) + 2), np.uint8)
    with np.errstate(invalid="ignore"):
        top = (P[..., 2] > zlo) & (P[..., 2] < zhi) & (P[..., 0] < 0.17)
    if top.sum():
        ij = np.floor((P[top][:, :2] - FP_X0) / FP_RES).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < G.shape[0]) & (ij[:, 1] < G.shape[1])
        G[ij[ok, 0], ij[ok, 1]] = 1
    return G


def footprint(P, G=None, dil=6):
    """Pixels whose world xy lies within ~3 cm (dil cells) of a container-top cell of grid G (default: this view only).
    Container walls/base reach 0.038 m from the centre; real cubes stay >= 0.083 m from other containers (demos)."""
    if G is None:
        G = top_grid(P)
    if not G.any():
        return np.zeros(P.shape[:2], bool)
    G = cv2.dilate(G, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
    Q = np.nan_to_num(P[..., :2], nan=-9.0)
    ij = np.floor((Q - FP_X0) / FP_RES).astype(int)
    ok = (ij >= 0).all(-1) & (ij[..., 0] < G.shape[0]) & (ij[..., 1] < G.shape[1])
    out = np.zeros(P.shape[:2], bool)
    out[ok] = G[ij[ok][:, 0], ij[ok][:, 1]] > 0
    return out


def cube_detections(rgb, depth_mm, K, E, zmin=0.004, zmax=None, min_pix=6, P=None, exclude_containers=True, G=None):
    """Saturated, slightly raised blobs (not under a container top) -> [(colour, xyz(3,), npix)]."""
    if P is None:
        P = world_map(depth_mm, K, E)
    zmax = 0.9 * ZLO if zmax is None else zmax   # below the container-top band (demos 0.05; cube tops 0.034)
    z = P[..., 2]
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(int); val = hsv[..., 2].astype(int)
    with np.errstate(invalid="ignore"):
        m = (z > zmin) & (z < zmax) & (sat > 110) & (val > 40) & (np.abs(P[..., 0]) < 0.6) & (np.abs(P[..., 1]) < 0.6)
    if exclude_containers:
        m &= ~footprint(P, G)
    cls = hue_class(hsv[..., 0].astype(int))
    out = []
    for i, c in enumerate(COLORS):
        mc = (m & (cls == i)).astype(np.uint8)
        if mc.sum() < min_pix:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(mc, connectivity=8)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] < min_pix:
                continue
            pts = P[lab == j]
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts) < min_pix:
                continue
            out.append((c, np.median(pts, 0), int(len(pts))))
    return out


def parse_goal(goal):
    """Task sentence -> ordered list of colours (order of first mention after the instruction verb)."""
    g = goal.lower()
    items = []
    words = COLORS + list(SYNONYMS)
    for m in re.finditer(r"\b(" + "|".join(words) + r")\b", g):
        c = SYNONYMS.get(m.group(1), m.group(1))
        if c not in items:
            items.append(c)
    return items


def cluster_detections(dets, radius=0.025):
    """dets: [(t, colour, xyz, npix)] -> cubes: list of dict(colour, xy, n, t_first, t_last)."""
    cubes = []
    for t, c, p, n in dets:
        best = None; bd = radius
        for cb in cubes:
            dd = np.linalg.norm(cb["xy"] - p[:2])
            if cb["colour"] == c and dd < bd:
                best = cb; bd = dd
        if best is None:
            cubes.append({"colour": c, "xy": p[:2].copy(), "sum": p[:2] * n, "w": n, "n": 1, "t_first": t, "t_last": t})
        else:
            best["sum"] = best["sum"] + p[:2] * n; best["w"] += n; best["xy"] = best["sum"] / best["w"]; best["n"] += 1
            best["t_last"] = max(best["t_last"], t)
    return cubes


def container_top(P, xy, radius=0.045, zmin=None, zmax=None):
    """P (...,3) world points; raised points near xy -> (centroid xy, top z, yaw, npts) or None.
    yaw = orientation of the top face (min-area rectangle) folded into [-pi/4, pi/4)."""
    zmin = ZLO - 0.03 if zmin is None else zmin      # demos: 0.025
    zmax = ZHI + 0.02 if zmax is None else zmax      # demos: 0.13
    Q = P.reshape(-1, 3)
    Q = Q[np.isfinite(Q).all(1)]
    dxy = np.linalg.norm(Q[:, :2] - np.asarray(xy)[None], axis=1)
    sel = Q[(dxy < radius) & (Q[:, 2] > zmin) & (Q[:, 2] < zmax)]
    if len(sel) < 15:
        return None
    ztop = np.percentile(sel[:, 2], 90)
    top = sel[sel[:, 2] > ztop - 0.012]
    if len(top) < 10:
        top = sel
    c = top[:, :2].mean(0)
    rect = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
    yaw = np.deg2rad(rect[2])
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return c, float(ztop), float(yaw), int(len(sel))


def container_blobs(clouds, zlo=None, zhi=None, res=0.005, x0=-0.4, y0=-0.45, amin=12, amax=400, xmax=0.17):
    """clouds: list of (N,3) world points (front, wrist...). Raised blobs (zlo<z<zhi) on a top-view grid ->
    list of centroids (2,) of container tops. Tall structures (pillars at x>=0.186) excluded by xmax."""
    zlo = ZLO if zlo is None else zlo; zhi = ZHI if zhi is None else zhi
    P = np.concatenate([c.reshape(-1, 3) for c in clouds])
    P = P[np.isfinite(P).all(1)]
    P = P[(P[:, 2] > zlo) & (P[:, 2] < zhi) & (P[:, 0] > x0) & (P[:, 0] < xmax) & (P[:, 1] > y0) & (P[:, 1] < -y0)]
    if len(P) < 10:
        return []
    ij = np.floor((P[:, :2] - [x0, y0]) / res).astype(int)
    G = np.zeros((int((xmax - x0) / res) + 2, int(-2 * y0 / res) + 2), np.uint8)
    G[ij[:, 0], ij[:, 1]] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(G, connectivity=8)
    out = []
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] < amin or st[j, cv2.CC_STAT_AREA] > amax:
            continue
        ii, jj = np.where(lab == j)
        out.append(np.array([x0 + (ii.mean() + 0.5) * res, y0 + (jj.mean() + 0.5) * res]))
    return out


def track_blobs(per_frame, gate=0.03, max_gap=15):
    """per_frame: list over t of lists of xy. Greedy nearest-neighbour tracking.
    Returns tracks: list of dict(t: [..], xy: [..])."""
    tracks = []
    for t, dets in enumerate(per_frame):
        used = set()
        live = [k for k, tr in enumerate(tracks) if t - tr["t"][-1] <= max_gap]
        pairs = sorted(((np.linalg.norm(tracks[k]["xy"][-1] - d), k, i) for k in live for i, d in enumerate(dets)),
                       key=lambda x: x[0])
        done_k = set()
        for dist, k, i in pairs:
            if dist > gate or k in done_k or i in used:
                continue
            tracks[k]["t"].append(t); tracks[k]["xy"].append(dets[i]); done_k.add(k); used.add(i)
        for i, d in enumerate(dets):
            if i not in used:
                tracks.append({"t": [t], "xy": [d]})
    return tracks


def wb_gains(rgb, P, target=190.0):
    """Per-channel gains that make the container tops (neutral gray in all demos, raised 0.055..0.11 m) gray with
    mean `target`. Undoes colour casts / global darkening. Returns ones if too few container pixels."""
    with np.errstate(invalid="ignore"):
        m = (P[..., 2] > ZLO) & (P[..., 2] < ZHI) & (P[..., 0] < 0.17)
    px = rgb[m].astype(np.float64)
    if len(px) < 100:
        return np.ones(3)
    px = px[(px.max(1) < 250) & (px.min(1) > 5)] if ((px.max(1) < 250) & (px.min(1) > 5)).sum() > 50 else px
    mu = np.maximum(px.mean(0), 1.0)
    g = target / mu
    return np.clip(g, 0.5, 4.0)


def apply_gains(rgb, g):
    return np.clip(rgb.astype(np.float32) * np.asarray(g, np.float32), 0, 255).astype(np.uint8)


def chroma_dist(ref):
    ref = np.maximum(np.asarray(ref, float), 1.0)
    return float(ref.max() / ref.min())


def hand_ref(rgb, P, eef_xy):
    """Mean RGB of the robot hand in the front view (points z>0.12, x<0.17, within 0.15 m of the TCP xy); None if few.
    Measured neutral in all demos (saturation median 4-8)."""
    with np.errstate(invalid="ignore"):
        m = (P[..., 2] > 0.12) & (P[..., 0] < 0.17) & (np.linalg.norm(P[..., :2] - np.asarray(eef_xy)[:2], axis=-1) < 0.15)
    px = rgb[m].astype(np.float64)
    px = px[(px.max(1) < 250) & (px.min(1) > 5)]
    return px.mean(0) if len(px) >= 500 else None


def container_ref(rgb, P):
    with np.errstate(invalid="ignore"):
        m = (P[..., 2] > ZLO) & (P[..., 2] < ZHI) & (P[..., 0] < 0.17)
    px = rgb[m].astype(np.float64)
    good = (px.max(1) < 250) & (px.min(1) > 5)
    if good.sum() > 50:
        px = px[good]
    return px.mean(0) if len(px) >= 100 else None


def goal_counts(goal):
    """colour -> 1 if the sentence names it in the singular ("... the red cube"), None (= all) if plural/unknown."""
    g = goal.lower(); out = {}
    words = COLORS + list(SYNONYMS)
    for m in re.finditer(r"\b(" + "|".join(words) + r")\b\s+(\w+)", g):
        c = SYNONYMS.get(m.group(1), m.group(1))
        nxt = m.group(2)
        if c in out:
            continue
        pre = g[max(0, m.start() - 40):m.start()]
        plural = nxt.endswith("s") or re.search(r"\b(all|every|each|both|containers|ones)\b", pre.split(",")[-1] if "," in pre else pre)
        out[c] = None if plural else (1 if nxt in ("cube", "block", "one") else None)
    return out


def estimate_top_z(clouds, default=0.072):
    """Dominant height of raised horizontal surfaces (container tops) in the last video frame: mode of a 5 mm
    histogram of points 0.045<z<0.25, x<0.17 (pillars excluded): highest bin with >= 30% of the peak count, then the
    median within +-1 cm. Demos: 0.072-0.073."""
    P = np.concatenate([c.reshape(-1, 3) for c in clouds])
    P = P[np.isfinite(P).all(1)]
    z = P[(P[:, 2] > 0.045) & (P[:, 2] < 0.25) & (P[:, 0] < 0.17) & (np.abs(P[:, 1]) < 0.45) & (P[:, 0] > -0.4), 2]
    if len(z) < 200:
        return default
    h, e = np.histogram(z, bins=np.arange(0.045, 0.2501, 0.005))
    ib = int(np.where(h >= 0.3 * h.max())[0].max())   # highest dense layer = the tops
    zc = 0.5 * (e[ib] + e[ib + 1])
    zz = z[np.abs(z - zc) < 0.01]
    return float(np.median(zz)) if len(zz) > 50 else default


def set_band(ztop):
    """Container-top band from the estimated top height (demos: 0.072 -> 0.055..0.11); kept above cube tops (0.034)."""
    global ZLO, ZHI
    ZLO = max(ztop - 0.017, 0.045)
    ZHI = ztop + 0.038
