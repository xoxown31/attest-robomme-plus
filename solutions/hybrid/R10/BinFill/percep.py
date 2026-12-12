"""Classical perception for BinFill: depth back-projection + colour classification (no learned model).
All numbers here were measured from the demonstrations (see TOOLS.md)."""
import numpy as np
import cv2

# palette hue centres in degrees (measured on demo cubes)
PALETTE = {"red": 0.0, "orange": 44.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "magenta": 300.0}
COLORS = list(PALETTE)


def points(depth_mm, K, E):
    """(H,W,3) world points; invalid depth -> nan."""
    H, W = depth_mm.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_mm.astype(np.float64) / 1000.0
    K = np.asarray(K, float); E = np.asarray(E, float)
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[z <= 0] = np.nan
    return P


def hue_of(rgb_pixels):
    """Hue (deg) of a set of pixels, using non-clipped pixels when possible (brightening clips channels)."""
    px = rgb_pixels.astype(np.float64)
    ok = px.max(1) < 248
    if ok.sum() >= max(5, 0.15 * len(px)):
        px = px[ok]
    m = px.mean(0)
    r, g, b = m
    mx, mn = m.max(), m.min()
    if mx - mn < 1e-6:
        return 0.0, 0.0
    if mx == r:
        h = (60 * (g - b) / (mx - mn)) % 360
    elif mx == g:
        h = 60 * (b - r) / (mx - mn) + 120
    else:
        h = 60 * (r - g) / (mx - mn) + 240
    return float(h), float((mx - mn) / mx)


def classify_hue(h, palette=PALETTE):
    best, bd = None, 1e9
    for name, c in palette.items():
        dd = abs((h - c + 180) % 360 - 180)
        if dd < bd:
            best, bd = name, dd
    return best, bd


_NAMES = np.array(COLORS, dtype=object)
_CENT = np.array([PALETTE[c] for c in COLORS])


def classify_hues(h):
    """Vectorised nearest-palette label for an array of hues (deg)."""
    d = np.abs((np.asarray(h)[:, None] - _CENT[None, :] + 180) % 360 - 180)
    return _NAMES[np.argmin(d, 1)]


def cube_mask(rgb, P, zmin=0.022, zmax=0.12, gains=None):
    """Saturated pixels (after white balance) above the support surfaces (table z=0, belt z~0.015).
    Measured: cube faces sat >= 0.95, bin rim 0.27, belt 0.15, robot/button ~0."""
    r = rgb.astype(np.float64) * (np.ones(3) if gains is None else np.asarray(gains, float))
    mx = r.max(2); mn = r.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (sat > 0.42) & (mx > 15) & (z > zmin) & (z < zmax)
    return m


def _pixel_hues(px):
    px = px.astype(np.float64)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    mx = px.max(1); mn = px.min(1); d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, (60 * (g - b) / d) % 360, np.where(mx == g, 60 * (b - r) / d + 120, 60 * (r - g) / d + 240))
    return h


def white_balance_gains(rgb, P):
    """Per-channel gains from the robot's grey/white body (pixels > 0.06 m high, weakly saturated).
    The robot is neutral grey in all demos (measured rgb ~(150,151,152))."""
    r = rgb.astype(np.float64)
    mx = r.max(2); mn = r.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    with np.errstate(invalid="ignore"):
        m = (P[..., 2] > 0.06) & (sat < 0.4) & (mx > 30) & (mx < 250)
    if m.sum() < 50:
        return np.ones(3)
    mean = r[m].mean(0)
    g = mean.mean() / np.maximum(mean, 1)
    return np.clip(g, 0.7, 1.4)


def detect_cubes(rgb, depth_mm, K, E, P=None, zmin=0.022, zmax=0.12, min_pix=12, gains=None):
    """Return list of cubes: dict(color, hue, xyz (top-face centre), yaw (rad, mod pi/2), npix, top_z, uv)."""
    if P is None:
        P = points(depth_mm, K, E)
    m = cube_mask(rgb, P, zmin, zmax, gains)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    g3 = np.ones(3) if gains is None else np.asarray(gains, float)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_pix:
            continue
        s = lab == i
        vv, uu = np.nonzero(s)
        Q = P[s]; px = rgb[s].astype(np.float64)
        good = np.isfinite(Q).all(1)
        Q = Q[good]; px = px[good]; vv = vv[good]; uu = uu[good]
        if len(Q) < min_pix:
            continue
        clip = px.max(1) >= 248
        pxb = px * g3
        lbl = classify_hues(_pixel_hues(pxb))
        if (~clip).sum() >= 5 and clip.any():   # clipped pixels take the label of the nearest unclipped pixel
            from scipy.spatial import cKDTree
            tr = cKDTree(np.c_[uu[~clip], vv[~clip]])
            _, j = tr.query(np.c_[uu[clip], vv[clip]])
            lbl[clip] = lbl[~clip][j]
        names, counts = np.unique(lbl.astype(str), return_counts=True)
        groups = [(c, lbl == c) for c, k in zip(names, counts) if k >= min_pix]
        if len(groups) <= 1:
            groups = [(None, np.ones(len(Q), bool))]
        for color, g in groups:
            Qg = Q[g]
            h, _ = hue_of(pxb[g] if not (~clip[g]).sum() >= 5 else pxb[g & ~clip])
            color = classify_hue(h)[0]
            zt = Qg[:, 2].max()
            top = Qg[Qg[:, 2] > zt - 0.006]
            if len(top) < 4:
                top = Qg
            sup = _support_z(P, s, m)
            for cl in _split_xy(top):
                c = cl.mean(0)
                out.append({"support_z": sup, "color": color, "hue": h, "xyz": c, "yaw": _yaw(cl), "npix": int(g.sum()), "top_z": float(zt),
                            "uv": (float(cen[i][0]), float(cen[i][1])), "ext": float(np.ptp(cl[:, :2], 0).max())})
    return out


def _support_z(P, comp, mask):
    """Height of the surface the cube rests on: median z of a thin ring of non-cube pixels around the component."""
    k = np.ones((5, 5), np.uint8)
    ring = (cv2.dilate(comp.astype(np.uint8), k, iterations=2) > 0) & ~(cv2.dilate(mask.astype(np.uint8), k) > 0)
    z = P[..., 2][ring]
    z = z[np.isfinite(z)]
    if len(z) < 5:
        return None
    return float(np.percentile(z, 30))


def _split_xy(top, size=0.04):
    """Split a top-face point set into several cubes if it is too large (adjacent same-colour cubes)."""
    ext = np.ptp(top[:, :2], 0)
    if ext.max() < 1.6 * size or len(top) < 8:
        return [top]
    k = int(np.clip(np.ceil(ext.max() / (1.3 * size)), 2, 4))
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(top[:, :2])
    return [top[km.labels_ == j] for j in range(k) if (km.labels_ == j).sum() >= 3]


def _yaw(top):
    xy = top[:, :2].astype(np.float32)
    if len(xy) < 5:
        return 0.0
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy * 1000.0)
    a = np.deg2rad(ang)
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def detect_bin(rgb, P, min_pix=15):
    """Bin: largest very dark (interior) region. Returns mean xyz of the dark region or None."""
    mx = rgb.astype(np.int16).max(2)
    thr = min(30.0, max(10.0, 0.3 * float(np.median(mx))))
    m = (mx < thr) & np.isfinite(P[..., 2])
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    if st[i, 4] < min_pix:
        return None
    Q = P[lab == i]
    return np.nanmean(Q, 0)


def detect_button(rgb, P, exclude_xy=None, gains=None):
    """Button: grey (unsaturated after white balance) component whose top is 0.02-0.06 m high. Returns top-face centre xyz or None.
    Measured: button sat ~0.0, bin rim (beige) sat ~0.27, robot base top > 0.06 m."""
    r = rgb.astype(np.float64) * (np.ones(3) if gains is None else np.asarray(gains, float))
    mx = r.max(2); mn = r.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (sat < 0.15) & (mx > 15) & (z > 0.005) & (z < 0.08)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    best = None
    for i in range(1, n):
        if st[i, 4] < 20:
            continue
        Q = P[lab == i]
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) < 20:
            continue
        zt = Q[:, 2].max()
        if zt > 0.06 or zt < 0.02:
            continue
        top = Q[Q[:, 2] > zt - 0.004]
        c = top.mean(0)
        if exclude_xy is not None and np.linalg.norm(c[:2] - np.asarray(exclude_xy)[:2]) < 0.08:
            continue
        if best is None or st[i, 4] > best[0]:
            best = (st[i, 4], c)
    return None if best is None else best[1]
