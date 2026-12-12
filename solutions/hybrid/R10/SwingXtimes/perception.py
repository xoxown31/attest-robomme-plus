"""Classical perception from the front RGB-D camera, using height bands above the table plane (z = 0).

All numbers below were measured on the demonstrations (see TOOLS.md):
  table z = 0.000, target disk top z = 0.008 (diameter ~0.078 m), button base top 0.015, button cap top 0.033,
  cube top 0.041 (edge ~0.040 m), robot base at x ~ -0.58.
"""
import numpy as np
from scipy import ndimage as ndi

TGT_ZLO, TGT_ZHI = 0.0045, 0.0115
TGT_R = 0.039            # measured disk radius (extent 0.075-0.080 m)
OBJ_ZLO, OBJ_ZHI = 0.013, 0.07
ROBOT_BASE_X = -0.45     # anything with x < this is the robot base / pedestal


def world_points(depth_mm, K, E):
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[d <= 0] = np.nan
    return P


def _mid(a, lo=2, hi=98):
    return 0.5 * (np.percentile(a, lo) + np.percentile(a, hi)), np.percentile(a, hi) - np.percentile(a, lo)


def table_z(P):
    """Table plane height: median z of the lower half of the front image (table only; demos: 0.0000-0.0005)."""
    z = P[P.shape[0] // 2:, :, 2]
    z = z[np.isfinite(z)]
    if z.size < 100:
        return 0.0
    t = float(np.median(z))
    return t if abs(t) < 0.05 else 0.0


def find_targets(P, rgb=None, min_px=25, z0=0.0, band=(TGT_ZLO, TGT_ZHI)):
    """Flat disks whose top is ~8 mm above the table. Returns [{xy, n, ext, red, uv}] sorted by size."""
    z = P[..., 2] - z0
    with np.errstate(invalid="ignore"):
        m = (z > band[0]) & (z < band[1])
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        cnt = int(mm.sum())
        if cnt < min_px:
            continue
        pts = P[mm]
        cx, ex = _mid(pts[:, 0]); cy, ey = _mid(pts[:, 1])
        if ex > 0.11 or ey > 0.11:      # not a disk (too large)
            continue
        # partial view (occluded far side): the near (+x, camera side) edge is the most reliable one
        if ex < 2 * TGT_R - 0.012:
            cx = np.percentile(pts[:, 0], 98) - TGT_R
        red = 0.0
        if rgb is not None:
            c = np.asarray(rgb, float)[mm]
            red = float(np.mean((c[:, 0] - np.maximum(c[:, 1], c[:, 2])) > 60))
        out.append({"xy": np.array([cx, cy]), "n": cnt, "ext": np.array([ex, ey]), "red": red,
                    "uv": np.argwhere(mm).mean(0)[::-1]})
    out.sort(key=lambda o: -o["n"])
    return out


def _hue_sat(rgb):
    c = np.asarray(rgb, float) / 255.0
    mx, mn = c.max(-1), c.min(-1); d = mx - mn + 1e-9
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def cube_yaw(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of a square footprint from its top-face points (min-area bounding box)."""
    best = (1e9, 0.0)
    for a in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(a), np.sin(a)
        q = xy @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best[0]:
            best = (area, a)
    return best[1]


def find_objects(P, rgb, z0=0.0):
    """Elevated objects (cubes, button). Returns (cubes, buttons). Heights (top) are relative to the table z0.
    cube: {xy, yaw, hue, sat, top, n}; button: {xy (cap), top, n}."""
    z = P[..., 2] - z0
    with np.errstate(invalid="ignore"):
        m = (z > OBJ_ZLO) & (z < OBJ_ZHI) & (P[..., 0] > ROBOT_BASE_X)
    lab, n = ndi.label(m)
    h, s, v = _hue_sat(rgb)
    cubes, buttons = [], []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < 15:
            continue
        pts = P[mm]
        top = float(np.nanpercentile(z[mm], 95))
        ext = np.nanpercentile(pts[:, :2], 98, 0) - np.nanpercentile(pts[:, :2], 2, 0)
        sat = float(np.median(s[mm]))
        # button: wide square base (~0.07 m) with a cap whose top is ~0.033 (lower than a cube top 0.041); any colour
        if ext.max() > 0.055 and 0.02 < top < 0.038:
            cap = mm & (z > top - 0.006)
            cp = P[cap] if cap.sum() >= 5 else pts
            cx, _ = _mid(cp[:, 0]); cy, _ = _mid(cp[:, 1])
            buttons.append({"xy": np.array([cx, cy]), "top": top, "n": int(mm.sum()), "ext": ext})
            continue
        if ext.max() > 0.075 or top < 0.03:
            continue
        topm = mm & (z > top - 0.006)
        tp = P[topm][:, :2] if topm.sum() >= 8 else pts[:, :2]
        cx, _ = _mid(tp[:, 0]); cy, _ = _mid(tp[:, 1])
        hh = h[mm]; ss = s[mm]
        good = ss > 0.25
        if good.sum() >= 5:
            ang = np.deg2rad(hh[good]); hue = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
        else:
            hue = -1.0
        cubes.append({"xy": np.array([cx, cy]), "yaw": cube_yaw(tp), "hue": hue, "sat": sat, "top": top,
                      "val": float(np.median(v[mm])),
                      "n": int(mm.sum()), "ext": ext})
    return cubes, buttons


ACHROMATIC = ("white", "black", "gray", "grey", "silver")
COLOR_HUE = {"red": 0, "orange": 30, "yellow": 60, "lime": 90, "green": 120, "cyan": 180, "teal": 170, "blue": 230,
             "purple": 280, "violet": 280, "magenta": 300, "pink": 330}


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def pick_cube(cubes, color):
    if not cubes:
        return None
    if color in ACHROMATIC:
        if color == "black":
            return min(cubes, key=lambda c: c.get("val", 1.0))
        if color == "white":
            return max(cubes, key=lambda c: c.get("val", 0.0) - c["sat"])
        return min(cubes, key=lambda c: c["sat"])
    if color in COLOR_HUE:
        ref = COLOR_HUE[color]
        sc = [hue_dist(c["hue"], ref) if c["hue"] >= 0 else 999 for c in cubes]
        return cubes[int(np.argmin(sc))]
    return max(cubes, key=lambda c: c["n"])


def red_frac(rgb, mask):
    c = np.asarray(rgb, float)[mask]
    return float(np.mean((c[:, 0] - np.maximum(c[:, 1], c[:, 2])) > 60)) if len(c) else 0.0


def sam_targets(rgb, P, min_score=0.6):
    """Fallback target detector (only used if the depth band finds no two disks): SAM3 text prompt 'round target'.
    Checked on demo frames 0/300 of all demos: both targets at scores 0.77-0.91, distractors <= 0.39."""
    import vision
    out = []
    for s in vision.segment(rgb, text="round target", threshold=0.3):
        if s["score"] < min_score or not (40 <= s["mask"].sum() <= 1500):
            continue
        p = P[s["mask"]]; p = p[np.isfinite(p[:, 0])]
        if len(p) < 20:
            continue
        cx, ex = _mid(p[:, 0]); cy, ey = _mid(p[:, 1])
        if ex > 0.12 or ey > 0.12:
            continue
        out.append({"xy": np.array([cx, cy]), "n": int(s["mask"].sum()), "ext": np.array([ex, ey]),
                    "red": red_frac(rgb, s["mask"]), "uv": np.argwhere(s["mask"]).mean(0)[::-1]})
    out.sort(key=lambda o: -o["n"])
    return out
