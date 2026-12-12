"""Button-grid perception for PatternLock: detect raised buttons in the front depth image, fit a 2-D lattice."""
import numpy as np
from scipy import ndimage


def depth_points(depth_mm, K, E):
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    P[d <= 0] = np.nan
    return P


def detect_buttons(depth_mm, K, E, zlo=0.004, zhi=0.05, rmax=0.75, min_px=3, max_px=400):
    """Returns (N,3) button centres (world) and (N,) top heights, (N,) pixel counts."""
    P = depth_points(depth_mm, K, E)
    z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (z > zlo) & (z < zhi) & (np.hypot(P[..., 0], P[..., 1]) < rmax) & (P[..., 0] > -0.5)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        s = lab == i
        c = int(s.sum())
        if c < min_px or c > max_px:
            continue
        p = P[s]
        out.append((*p.mean(0), np.nanmax(p[:, 2]), c))
    out = np.array(out).reshape(-1, 5)
    return out[:, :3], out[:, 3], out[:, 4]


def fit_lattice(xy):
    """Fit xy ~ origin + i*a + j*b for a square-ish lattice. Returns dict with a,b,origin, idx (N,2) ints, resid."""
    xy = np.asarray(xy, float)
    n = len(xy)
    D = xy[None] - xy[:, None]
    dist = np.linalg.norm(D, axis=-1) + np.eye(n) * 9
    nn = dist.min(1)
    s = np.median(nn)
    # candidate neighbour vectors ~ spacing s
    vecs = D[(dist > 0.7 * s) & (dist < 1.3 * s)]
    ang = np.arctan2(vecs[:, 1], vecs[:, 0]) % (np.pi / 2)
    # circular mean with period pi/2
    th = np.angle(np.mean(np.exp(4j * ang))) / 4
    # refine: rotate and estimate spacings
    best = None
    for th0 in (th,):
        R = np.array([[np.cos(th0), np.sin(th0)], [-np.sin(th0), np.cos(th0)]])  # world -> lattice frame
        q = xy @ R.T
        c = q.mean(0)
        g = np.round((q - c) / s)
        g -= g.min(0)
        # least squares origin + basis
        A = np.c_[np.ones(n), g]
        sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
        res = np.linalg.norm(A @ sol - xy, axis=1)
        best = dict(origin=sol[0], a=sol[1], b=sol[2], idx=g.astype(int), resid=res, theta=th0, spacing=s)
    return best
