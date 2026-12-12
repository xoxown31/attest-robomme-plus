"""Geometric + colour perception for ButtonUnmask (no learned parts).

Objects are found as connected blobs of points above the table (world z>0) in either camera, classified by the
height of their top surface (measured in the demos), and described by the xy centroid of their top-face points
(less view bias than the centroid of all visible points).
"""
import numpy as np
import cv2


def world_points(depth_mm, K, E):
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[d <= 0] = np.nan
    return P


def color_name(rgb_mean):
    """Name a colour from its mean RGB (uint8 scale)."""
    c = np.uint8(np.clip(np.asarray(rgb_mean, float), 0, 255)).reshape(1, 1, 3)
    h, s, v = [float(x) for x in cv2.cvtColor(c, cv2.COLOR_RGB2HSV)[0, 0]]
    if v < 60:
        return "black"
    if s < 60:
        return "white" if v > 150 else "gray"
    h2 = h * 2.0  # degrees
    if h2 < 12 or h2 >= 335:
        return "red"
    if h2 < 40:
        return "orange"
    if h2 < 70:
        return "yellow"
    if h2 < 160:
        return "green"
    if h2 < 200:
        return "cyan"
    if h2 < 255:
        return "blue"
    if h2 < 300:
        return "purple"
    return "pink"


def blobs(rgb, P, zlo=0.006, zhi=0.12, exclude_xy=None, exclude_r=0.0, min_px=6):
    """Connected blobs of above-table pixels. Returns list of dicts (xy, ztop, color, npx, rgb, top_pts)."""
    z = P[..., 2]
    zz = np.nan_to_num(z, nan=-1.0)
    m = (zz > zlo) & (zz < zhi)
    if exclude_xy is not None and exclude_r > 0:
        dx = P[..., 0] - exclude_xy[0]; dy = P[..., 1] - exclude_xy[1]
        m &= ~(np.nan_to_num(dx * dx + dy * dy, nan=1e9) < exclude_r ** 2)
    m8 = m.astype(np.uint8)
    # split touching objects at height discontinuities
    edge = (np.abs(cv2.Sobel(zz, cv2.CV_64F, 1, 0, ksize=1)) + np.abs(cv2.Sobel(zz, cv2.CV_64F, 0, 1, ksize=1))) > 0.012
    m8[edge] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=4)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_px:
            continue
        mm = lab == i
        p = P[mm]
        zt = float(np.percentile(p[:, 2], 95))
        topm = mm & (zz > zt - 0.006)
        top = P[topm]
        ct = rgb[topm].astype(float).mean(0) if topm.sum() >= 3 else rgb[mm].astype(float).mean(0)
        out.append({"xy": top[:, :2].mean(0), "ztop": zt, "npx": int(st[i, 4]), "rgb": ct,
                    "color": color_name(ct), "top_pts": top[:, :2], "bbox": st[i, :4].tolist()})
    return out


def square_yaw(pts):
    """(yaw mod pi/2 in [-pi/4, pi/4), (w, h)) of a square from its xy points via minAreaRect."""
    if len(pts) < 5:
        return None, None
    r = cv2.minAreaRect((np.asarray(pts, np.float32) * 1000.0))
    a = np.deg2rad(r[2])
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4), (r[1][0] / 1000.0, r[1][1] / 1000.0)
