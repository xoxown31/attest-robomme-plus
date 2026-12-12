"""Cube detection (colour-agnostic geometry from depth, colour only to choose the goal cube)."""
import colorsys
import numpy as np
import cv2
from vpo_track import world_map

TOP = (0.036, 0.046)     # cube top-face height band (m); measured tops 0.040-0.041, button top 0.033-0.034
HUES = {"red": 0, "orange": 30, "yellow": 60, "lime": 90, "green": 120, "cyan": 180, "teal": 170, "blue": 230,
        "purple": 280, "violet": 280, "magenta": 310, "pink": 330, "brown": 25}


def cubes(rgb, depth_mm, K, E, x_min=-0.45):
    """Objects standing on the table (height-adaptive). List of dicts: xy (top-face centre), yaw (rad, in (-pi/4, pi/4]),
    rgb (mean top colour), n (top pixels), top (top height m), ext (top-face extent m)."""
    P = world_map(depth_mm, K, E)
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    m = ((z > 0.018) & (z < 0.12)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < 6:
            continue
        sel = lab == i
        zz = z[sel]
        top = float(np.percentile(zz, 90))
        tsel = sel & (z > top - 0.005) & (z < top + 0.006)
        q = P[tsel][:, :2]
        if len(q) < 5:
            continue
        c = q.mean(0)
        ext = np.ptp(q, axis=0).max()
        if c[0] < x_min or ext > 0.075 or ext < 0.015:
            continue
        rect = cv2.minAreaRect(q.astype(np.float32) * 1000.0)
        ang = np.deg2rad(rect[2])
        yaw = (ang + np.pi / 4) % (np.pi / 2) - np.pi / 4
        out.append({"xy": c, "yaw": float(yaw), "rgb": rgb[tsel].reshape(-1, 3).mean(0), "n": int(tsel.sum()),
                    "ext": float(ext), "top": top})
    return out


def colour_score(rgb_mean, word):
    """Lower is better match between a mean RGB and a colour word."""
    r, g, b = [float(x) / 255.0 for x in rgb_mean]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if word in ("white", "grey", "gray", "silver"):
        return s * 2 + (0 if word == "white" else abs(v - 0.5))
    if word == "black":
        return v * 2
    if word not in HUES:
        return 9.0
    dh = abs(h * 360 - HUES[word]) % 360
    dh = min(dh, 360 - dh) / 180.0
    return dh + (0.5 if s < 0.3 else 0.0)
