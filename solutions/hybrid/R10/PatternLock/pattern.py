"""Extract the demonstrated button sequence (lattice indices) from the conditioning video."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import grid as G
import rod as RD

TIP_ABOVE_BUTTON = 0.057   # rod-end z - button top z at activation with rod vertical (6 demo phases, rod.estimate_tip: 0.0557..0.0578)


def frame_at(video, t):
    f = {k: video[k][t] for k in ("front_rgb", "wrist_rgb", "front_depth_mm", "wrist_depth_mm", "front_extrinsic",
                                  "wrist_extrinsic", "joint_state", "gripper_state", "eef_state")}
    f["front_intrinsic"], f["wrist_intrinsic"] = video["front_intrinsic"], video["wrist_intrinsic"]
    return f


def clean_buttons(c, top):
    """Keep components that look like buttons: top height near the median top (+-4 mm) and lying on one lattice
    (residual < 0.2 spacing); robust to stray objects on the table."""
    keep = np.abs(top - np.median(top)) < 0.004
    c, top = c[keep], top[keep]
    for _ in range(3):
        if len(c) < 4:
            break
        L = G.fit_lattice(c[:, :2])
        ok = L["resid"] < 0.2 * L["spacing"]
        if ok.all():
            break
        c, top = c[ok], top[ok]
    return c, top


def find_grid(frames):
    """Detect buttons over a few frames (robot may occlude some); return lattice dict + centres + tops."""
    best = None
    for f in frames:
        c, top, px = G.detect_buttons(f["front_depth_mm"], f["front_intrinsic"], f["front_extrinsic"])
        c, top = clean_buttons(c, top)
        if best is None or len(c) > len(best[0]):
            best = (c, top)
        if len(c) == 25:
            break
    c, top = best
    L = G.fit_lattice(c[:, :2])
    L = canonical(L)
    return L, c, top


def canonical(L):
    """Make basis a point most along +x and b along +y; recompute integer indices from origin."""
    a, b = np.asarray(L["a"]), np.asarray(L["b"])
    cands = [a, -a, b, -b]
    ax = max(cands, key=lambda v: v[0] / np.linalg.norm(v))
    by = max(cands, key=lambda v: v[1] / np.linalg.norm(v))
    xy = L["origin"] + L["idx"][:, :1] * a + L["idx"][:, 1:] * b
    M = np.stack([ax, by], 1)
    g = np.linalg.solve(M, (xy - xy.mean(0)).T).T
    g = np.round(g - g.min(0)).astype(int)
    A = np.c_[np.ones(len(g)), g]
    sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
    return dict(origin=sol[0], a=sol[1], b=sol[2], idx=g, spacing=L["spacing"])


def tip_track(video, tip_tool):
    e = np.asarray(video["eef_state"], float)
    R = Rot.from_euler("xyz", e[:, 3:]).as_matrix()
    return e[:, :3] + np.einsum("nij,j->ni", R, tip_tool)


def estimate_tip_from(frames, max_frames=12):
    sets = []
    for f in frames:
        if f["eef_state"][2] > 0.35:
            continue
        q = RD.rod_points(f)
        if len(q) >= 15:
            sets.append(q)
        if len(sets) >= max_frames:
            break
    return RD.estimate_tip(sets)


def extract_sequence(tips, cells_xy, cells_top, idx, spacing, stop_frac=0.3, rad_frac=0.17):
    """tips (T,3) world tip track. Returns list of (cell (i,j), frame index)."""
    T = len(tips)
    disp = np.r_[np.linalg.norm(np.diff(tips[:, :2], axis=0), axis=1), 0]
    disp = np.maximum(disp, np.r_[0, disp[:-1]])
    moving = disp[disp > 1e-4]
    vref = np.percentile(moving, 90) if len(moving) else 1.0
    stopped = disp < stop_frac * vref
    seq = []
    for t in range(T):
        if not stopped[t]:
            continue
        d = np.linalg.norm(cells_xy - tips[t, :2], axis=1)
        j = int(d.argmin())
        if d[j] > rad_frac * spacing:
            continue
        if tips[t, 2] - cells_top[j] > TIP_ABOVE_BUTTON + 0.02:
            continue
        cell = tuple(int(x) for x in idx[j])
        if not seq or seq[-1][0] != cell:
            seq.append([cell, t, 1])
        else:
            seq[-1][2] += 1
    return [(c, t) for c, t, n in seq]


def video_pattern(video):
    n = len(video["eef_state"])
    frames = [frame_at(video, t) for t in range(n)]
    L, c, top = find_grid(frames[:5] + frames[-3:])
    tip, info = estimate_tip_from(frames)
    if tip is None:
        tip = np.array([0.006, 0.001, -0.002])   # standard rod (measured in all demo videos)
    tips = tip_track(video, tip)
    cells_xy = L["origin"] + L["idx"][:, :1] * L["a"] + L["idx"][:, 1:] * L["b"]
    # map each detected button to its own centre (use detection, more precise than lattice fit)
    seq = extract_sequence(tips, c[:, :2], top, L["idx"], L["spacing"])
    return seq, dict(lattice=L, tip=tip, tip_info=info)
