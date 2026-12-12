"""Target (flat disc) detection and tracking in world table coordinates for VideoPlaceOrder.

Targets are detected colour-agnostically from depth: pixels whose world height lies in a thin band above the table
(disc tops measured at z ~ 0.008 m in all demos; table at z ~ 0). Tracking runs over the conditioning-video frames.
"""
import numpy as np
import cv2

BAND = (0.004, 0.013)      # disc-top height band (m), measured from demo depth (targets 0.0075-0.0084, table < 0.001)
DISC_R = 0.042             # measured disc radius (m): max pixel distance from component centroid 0.040-0.043


def world_map(depth_mm, K, E):
    """(H,W,3) world coordinates of every pixel (nan where depth invalid)."""
    H, W = depth_mm.shape
    vs, us = np.mgrid[0:H, 0:W]
    z = depth_mm.astype(np.float32) / 1000.0
    K = np.asarray(K, np.float32)
    pc = np.stack([(us + 0.5 - K[0][2]) / K[0][0] * z, (vs + 0.5 - K[1][2]) / K[1][1] * z, z], -1)
    E = np.asarray(E, np.float32)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[z <= 0] = np.nan
    return P


def band_mask(P):
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    m = ((z > BAND[0]) & (z < BAND[1])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def band_points(depth_mm, K, E):
    P = world_map(depth_mm, K, E)
    m = band_mask(P)
    return P[m > 0][:, :2].astype(np.float64)


def init_tracks(depth_mm, K, E):
    """Disc centres at a clean frame. Components larger than one disc are split by k-means."""
    P = world_map(depth_mm, K, E)
    m = band_mask(P)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    cents = []
    for i in range(1, n):
        if st[i, 4] < 40:
            continue
        q = P[lab == i][:, :2]
        c = q.mean(0)
        r = np.linalg.norm(q - c, axis=1).max()
        if r < 0.6 * DISC_R:      # too small to be a disc (cube edge, fragment)
            continue
        ext = np.ptp(q, axis=0).max()
        k = max(1, int(round(ext / (2 * DISC_R))))  # rough count of merged discs
        if k == 1:
            cents.append(c)
        else:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
            _, _, cc = cv2.kmeans(q.astype(np.float32), k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
            cents.extend(list(cc))
    return np.array(cents, float).reshape(-1, 2)


def track(frames, order, init, iters=3, min_pts=10, damp=0.85, gate=1.25):
    """Track N disc centres through frames visited in `order` (indices into frames).
    frames: list of (n_i,2) world-xy band points. init: (N,2) centres at frames[order[0]].
    Returns pos (len(frames), N, 2) and seen (len(frames), N) bool."""
    T = len(frames)
    N = len(init)
    pos = np.full((T, N, 2), np.nan)
    seen = np.zeros((T, N), bool)
    cur = np.array(init, float)
    vel = np.zeros_like(cur)
    pos[order[0]] = cur
    seen[order[0]] = True
    for t in order[1:]:
        pts = frames[t]
        pred = cur + vel
        c = pred.copy()
        ok = np.zeros(N, bool)
        if len(pts):
            for _ in range(iters):
                dd = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2)
                a = dd.argmin(1)
                dmin = dd[np.arange(len(pts)), a]
                newc = c.copy()
                ok[:] = False
                for j in range(N):
                    sel = (a == j) & (dmin < DISC_R * gate)
                    if sel.sum() >= min_pts:
                        newc[j] = pts[sel].mean(0)
                        ok[j] = True
                c = newc
        newpos = np.where(ok[:, None], c, pred)
        v_new = newpos - cur
        vel = np.where(ok[:, None], damp * v_new, damp * vel)
        cur = newpos
        pos[t] = cur
        seen[t] = ok
    return pos, seen


# ---------------------------------------------------------------- score-map tracker (v2)
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter

GRID = 0.005
GX = (-0.6, 0.45)
GY = (-0.6, 0.6)
_NX = int(round((GX[1] - GX[0]) / GRID))
_NY = int(round((GY[1] - GY[0]) / GRID))


def _disc_kernel(r_cells):
    n = int(np.ceil(r_cells))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    k = ((xx ** 2 + yy ** 2) <= r_cells ** 2).astype(np.float32)
    return k / k.sum()


_KER = _disc_kernel(DISC_R / GRID)


def score_map(pts):
    occ = np.zeros((_NX, _NY), np.float32)
    if len(pts):
        ix = np.floor((pts[:, 0] - GX[0]) / GRID).astype(int)
        iy = np.floor((pts[:, 1] - GY[0]) / GRID).astype(int)
        ok = (ix >= 0) & (ix < _NX) & (iy >= 0) & (iy < _NY)
        occ[ix[ok], iy[ok]] = 1.0
        occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    return cv2.filter2D(occ, -1, _KER, borderType=cv2.BORDER_CONSTANT)


def peaks(S, thr=0.25, nms=None):
    nms = nms or int(DISC_R / GRID * 0.8)
    mx = maximum_filter(S, size=2 * nms + 1)
    ix, iy = np.nonzero((S >= mx) & (S > thr))
    xy = np.stack([GX[0] + (ix + 0.5) * GRID, GY[0] + (iy + 0.5) * GRID], 1)
    return xy, S[ix, iy]


def track2(frames, order, init, damp=0.8, gate0=0.05, gate_v=2.0, sigma=0.03, w_score=1.0, c_miss=1.6, thr=0.25):
    """Track N discs through frames (list of (n,2) band points) visited in `order`; init (N,2) at order[0].
    Each frame: disc-template score map -> peaks -> Hungarian assignment to constant-velocity predictions."""
    T = len(frames)
    N = len(init)
    pos = np.full((T, N, 2), np.nan)
    seen = np.zeros((T, N), bool)
    cur = np.array(init, float)
    vel = np.zeros_like(cur)
    pos[order[0]] = cur
    seen[order[0]] = True
    for t in order[1:]:
        S = score_map(frames[t])
        pk, sc = peaks(S, thr)
        pred = cur + vel
        ok = np.zeros(N, bool)
        newpos = pred.copy()
        if len(pk):
            D = np.linalg.norm(pred[:, None, :] - pk[None, :, :], axis=2)
            gate = gate0 + gate_v * np.linalg.norm(vel, axis=1)
            C = D / sigma - w_score * sc[None, :]
            C = np.where(D <= gate[:, None], C, 1e6)
            # dummy columns = "missed" per track
            Cfull = np.concatenate([C, np.full((N, N), c_miss)], 1)
            r, c = linear_sum_assignment(Cfull)
            for i, j in zip(r, c):
                if j < len(pk) and Cfull[i, j] < 1e5:
                    newpos[i] = pk[j]
                    ok[i] = True
        v_new = newpos - cur
        vel = np.where(ok[:, None], damp * v_new + (1 - damp) * vel, damp * vel)
        cur = newpos
        pos[t] = cur
        seen[t] = ok
    return pos, seen
