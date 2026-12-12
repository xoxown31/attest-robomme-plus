"""Hole detector on the wrist depth image (used by controller.py; validated in TOOLS.md)."""
import numpy as np


def world_points(dep, K, E):
    H, W = dep.shape
    vv, uu = np.mgrid[0:H, 0:W]
    z = dep.astype(float) / 1000.0
    pc = np.stack([(uu + 0.5 - K[0][2]) / K[0][0] * z, (vv + 0.5 - K[1][2]) / K[1][1] * z, z], -1).reshape(-1, 3)
    E = np.asarray(E, float)
    P = ((pc - E[:3, 3]) @ E[:3, :3]).reshape(H, W, 3)
    P[dep <= 0] = np.nan
    return P


def find_hole(dep, K, E, tcp, ax, zmin=0.015, deep=0.006, lat_win=0.04):
    """Returns dict(lat, zbot, ztop, n, wface) in world terms: lat = coordinate along the horizontal axis
    perpendicular to the insertion axis ax (unit, horizontal), zbot = lowest z of the hole recess, or None.
    Face = box surface facing the peg (points above the table, nearest along ax beyond the peg)."""
    P = world_points(np.asarray(dep), np.asarray(K, float), E)
    ax = np.array([ax[0], ax[1], 0.0]); ax /= np.linalg.norm(ax)
    lat = np.array([-ax[1], ax[0], 0.0])
    rel = P - np.asarray(tcp[:3], float)
    w = rel @ ax; u = rel @ lat; z = P[..., 2]
    ok = np.isfinite(w) & (z > zmin) & (np.abs(u) < lat_win) & (w > 0.06) & (w < 0.30)
    if ok.sum() < 30:
        return None
    # face distance: most common w (1 mm bins) among candidate points
    hist, edges = np.histogram(w[ok], bins=np.arange(0.06, 0.30, 0.002))
    wf = edges[np.argmax(hist)] + 0.001
    face = ok & (np.abs(w - wf) < 0.004)
    if face.sum() < 30:
        return None
    ftop = np.percentile(z[face], 98)          # top edge of the visible face (box top)
    hole = ok & (w > wf + deep) & (w < wf + 0.08) & (z < ftop - 0.004)
    # the hole must be surrounded by face: keep hole pixels whose row has face pixels on both sides
    if hole.sum() < 10:
        return None
    hu, hz = u[hole], z[hole]
    # reject floor-like stragglers: keep the dominant lateral cluster
    med = np.median(hu)
    keep = np.abs(hu - med) < 0.02
    hu, hz = hu[keep], hz[keep]
    if len(hu) < 10:
        return None
    lo, hi = np.percentile(hu, [2, 98])
    if hi - lo < 0.008:        # junk slivers (edges) are ~1-2 mm wide; the hole is ~2 cm
        return None
    base_lat = float(np.asarray(tcp[:3], float) @ lat)
    return {"lat": base_lat + 0.5 * (lo + hi), "lat_lo": base_lat + lo, "lat_hi": base_lat + hi,
            "zbot": float(np.percentile(hz, 2)), "ztop": float(np.percentile(hz, 98)), "n": int(len(hu)),
            "wface": float(wf), "nface": int(face.sum()), "ftop": float(ftop)}
