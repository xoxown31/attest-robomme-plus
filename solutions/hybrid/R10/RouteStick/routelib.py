"""Perception + route helpers for RouteStick (depth-based, colour independent).

Scene model (measured from the demos, see TOOLS.md): a row of flat discs (top ~16 mm above the table) with tall
obstacles (top ~131 mm) between consecutive discs. The conditioning video's drawn path is expressed in a line frame
(s along the row in disc spacings, n across it) and re-mapped into the execution layout.
"""
import numpy as np
from scipy import ndimage


def backproject(depth_mm, K, E):
    d = np.asarray(depth_mm, float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    z = d / 1000.0
    K = np.asarray(K, float); E = np.asarray(E, float)
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    R, t = E[:, :3], E[:, 3]
    w = (pc - t) @ R
    return w, d > 0, d


def scene_points(fr):
    """World points of the scene from front + wrist depth, excluding the robot/stick (near the wrist camera / high)."""
    out = []
    w, valid, _ = backproject(fr["front_depth_mm"], fr["front_intrinsic"], fr["front_extrinsic"])
    out.append(w[valid])
    if "wrist_depth_mm" in fr:
        w, valid, d = backproject(fr["wrist_depth_mm"], fr["wrist_intrinsic"], fr["wrist_extrinsic"])
        out.append(w[valid & (d > 250)])
    P = np.concatenate(out, 0)
    return P[(P[:, 2] < 0.25) & (P[:, 2] > -0.05)]


def _clusters(P2, cell, min_pts):
    if len(P2) == 0:
        return []
    lo = P2.min(0)
    ij = np.floor((P2 - lo) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 1, bool); occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_dilation(occ, np.ones((3, 3), bool)))
    pl = lab[ij[:, 0], ij[:, 1]]
    return [idx for idx in (np.where(pl == k)[0] for k in range(1, n + 1)) if len(idx) >= min_pts]


def detect_layout(fr):
    """dict(discs=(N,2), obstacles=(M,2), obstacle_top, disc_top) in world xy (m)."""
    P = scene_points(fr)
    hi = P[P[:, 2] > 0.05]
    obs, tops = [], []
    for idx in _clusters(hi[:, :2], 0.004, 20):
        q = hi[idx]
        if np.ptp(q[:, :2], axis=0).max() > 0.15:
            continue
        top = np.percentile(q[:, 2], 95)
        qt = q[q[:, 2] > top - 0.015]
        obs.append(qt[:, :2].mean(0)); tops.append(top)
    lowp = P[(P[:, 2] > 0.006) & (P[:, 2] < 0.03)]
    discs, dtops = [], []
    for idx in _clusters(lowp[:, :2], 0.003, 8):
        q = lowp[idx]
        ext = np.ptp(q[:, :2], axis=0).max()
        if ext > 0.06 or ext < 0.01:
            continue
        c = q[:, :2].mean(0)
        if any(np.linalg.norm(c - o) < 0.035 for o in obs):
            continue
        top = np.percentile(q[:, 2], 90)
        qt = q[q[:, 2] > top - 0.004]
        discs.append(qt[:, :2].mean(0) if len(qt) >= 4 else c); dtops.append(top)
    return {"discs": np.array(discs).reshape(-1, 2), "obstacles": np.array(obs).reshape(-1, 2),
            "obstacle_top": float(np.median(tops)) if tops else 0.13, "disc_top": float(np.median(dtops)) if dtops else 0.016}


def line_frame(lay, ref_u=None):
    """origin (= disc index 0), unit direction u, left normal nv, disc spacing (m)."""
    D, O = lay["discs"], lay["obstacles"]
    pts = D if len(D) >= 3 else np.concatenate([D, O], 0)
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c)
    u = Vt[0] / np.linalg.norm(Vt[0])
    # drop objects far from the row (robot base etc.), then refit on discs + obstacles
    nv0 = np.array([-u[1], u[0]])
    O = O[np.abs((O - c) @ nv0) < 0.05] if len(O) else O
    D = D[np.abs((D - c) @ nv0) < 0.05]
    lay["obstacles"], lay["discs"] = O, D
    pts = np.concatenate([D, O], 0)
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c)
    u = Vt[0] / np.linalg.norm(Vt[0])
    if ref_u is not None:
        if u @ ref_u < 0:
            u = -u
    elif u[1] < 0:
        u = -u
    nv = np.array([-u[1], u[0]])
    sd = np.sort((D - c) @ u)
    so = np.sort((O - c) @ u)
    sp = None
    if len(so) >= 2:
        sp = float(np.median(np.diff(so)))
    if len(sd) >= 2:
        g = np.diff(sd)
        g0 = sp if sp else float(np.median(g))
        m = np.maximum(1, np.round(g / g0))
        sp_d = float(g.sum() / m.sum())
        sp = sp_d if sp is None or abs(sp_d - sp) < 0.3 * sp else sp
    if sp is None:
        sp = 0.15
    s_all = np.concatenate([sd, so - 0.5 * sp])
    base = s_all.min()
    k = np.round((s_all - base) / sp)
    s0 = float(np.mean(s_all - k * sp))
    return {"origin": c + s0 * u, "u": u, "nv": nv, "spacing": sp, "n_discs": int(k.max()) + 1}


def to_line(xy, F):
    r = np.asarray(xy, float) - F["origin"]
    return np.stack([r @ F["u"], r @ F["nv"]], -1) / F["spacing"]


def from_line(sn, F):
    sn = np.asarray(sn, float)
    return F["origin"] + F["spacing"] * (sn[..., :1] * F["u"] + sn[..., 1:2] * F["nv"])


def stick_offset(fr):
    """Height (m) of the stick's lowest visible point above the TCP, from wrist depth pixels closer than 25 cm."""
    w, valid, d = backproject(fr["wrist_depth_mm"], fr["wrist_intrinsic"], fr["wrist_extrinsic"])
    near = valid & (d < 250)
    if near.sum() < 20:
        return None
    return float(np.percentile(w[near][:, 2], 0.5) - float(np.asarray(fr["eef_state"], float)[2]))


def video_drawing_path(e):
    """e: (T,6) eef states of the conditioning video. Returns xy while drawing (z within 12 mm of the lowest), z, idx."""
    e = np.asarray(e, float)
    z = e[:, 2]
    zmin = np.percentile(z, 2)
    keep = np.where(z < zmin + 0.012)[0]
    return e[keep, :2], float(np.median(z[keep])), keep


def resample(p, step):
    p = np.asarray(p, float)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    if s[-1] < 1e-6:
        return p[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, p[:, i]) for i in range(p.shape[1])], -1)


def smooth(p, w=3):
    p = np.asarray(p, float)
    if len(p) < 2 * w + 1:
        return p
    k = np.ones(2 * w + 1) / (2 * w + 1)
    pad = np.concatenate([np.repeat(p[:1], w, 0), p, np.repeat(p[-1:], w, 0)], 0)
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(p.shape[1])], -1)
