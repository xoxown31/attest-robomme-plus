"""Depth/colour perception from the fixed front camera (world frame), used by controller.py.
All numbers here were measured from the demonstrations (see TOOLS.md)."""
import numpy as np
import cv2

# measured: front-camera top-face/disc centre minus expert TCP xy at grasp/press/place = +0.011 m in x (n=7, 0.009..0.021)
X_BIAS = 0.011
TABLE_OBJ_Z = 0.012      # points above this are objects (target disc top is at z~0.008)
COLOR_HUE = {"red": 0, "orange": 15, "yellow": 30, "green": 60, "cyan": 90, "blue": 120,
             "purple": 140, "violet": 140, "magenta": 150, "pink": 160}


def world_grid(depth_mm, K, E):
    K = np.asarray(K, float); E = np.asarray(E, float)
    H, W = depth_mm.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_mm.astype(float) / 1000.0
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, depth_mm > 0


def hue_dist(h, h0):
    d = np.abs(np.asarray(h).astype(int) - int(h0)) % 180
    return np.minimum(d, 180 - d)


def objects(rgb, pw, valid):
    """Connected clusters of points above the table. Returns list of dicts."""
    m = (valid & (pw[..., 2] > TABLE_OBJ_Z) & (pw[..., 2] < 0.15)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    out = []
    for i in range(1, n):
        if st[i, 4] < 15:
            continue
        mm = lab == i; q = pw[mm]
        zmax = float(np.percentile(q[:, 2], 95))
        top = q[(q[:, 2] > zmax - 0.006) & (q[:, 2] < zmax + 0.01)]
        if len(top) < 5:
            top = q
        xy = np.median(top[:, :2], 0); xy[0] -= X_BIAS
        ang = 0.0
        if len(top) >= 8:
            rect = cv2.minAreaRect(top[:, :2].astype(np.float32))
            ang = float(np.deg2rad(rect[2]))
        out.append(dict(px=int(st[i, 4]), xy=xy, zmax=zmax, ext=np.ptp(q[:, :2], 0),
                        sat=float(np.median(hsv[..., 1][mm])), hue=float(np.median(hsv[..., 0][mm])), ang=ang))
    return out


def find_cube(objs, hue0, near=None, max_d=None, hue_tol=20):
    best, bs = None, 1e9
    for o in objs:
        if o["sat"] < 90 or not (0.02 < o["zmax"] < 0.07) or max(o["ext"]) > 0.09:
            continue
        hd = float(hue_dist(np.array([o["hue"]]), hue0)[0])
        if hd > hue_tol:
            continue
        s = hd
        if near is not None:
            dd = float(np.linalg.norm(o["xy"] - near))
            if max_d is not None and dd > max_d:
                continue
            s += 100 * dd
        if s < bs:
            best, bs = o, s
    return best


def find_button(objs):
    best, bs = None, 1e9
    for o in objs:
        if o["xy"][0] < -0.5 or o["sat"] > 70 or not (0.02 < o["zmax"] < 0.07):
            continue
        e = max(o["ext"])
        if not (0.045 < e < 0.11):
            continue
        s = abs(e - 0.074)
        if s < bs:
            best, bs = o, s
    return best


def target_mask(rgb, pw, valid, hue0, sat_min=60, tol=12):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    return valid & (hue_dist(hsv[..., 0], hue0) < tol) & (hsv[..., 1] > sat_min) & (pw[..., 2] < 0.02) & (pw[..., 2] > -0.01)


def target_obs(rgb, pw, valid, hue0):
    m = target_mask(rgb, pw, valid, hue0)
    n = int(m.sum())
    if n < 8:
        return None, n
    q = pw[m]
    xy = np.median(q[:, :2], 0); xy[0] -= X_BIAS
    return xy, n


def target_center_mid(rgb, pw, valid, hue0):
    """target centre robust to the cube covering its middle: midpoint of the 2-98 % extent of target pixels."""
    m = target_mask(rgb, pw, valid, hue0)
    if m.sum() < 8:
        return None, int(m.sum())
    q = pw[m][:, :2]
    xy = (np.percentile(q, 2, 0) + np.percentile(q, 98, 0)) / 2; xy[0] -= X_BIAS
    return xy, int(m.sum())
