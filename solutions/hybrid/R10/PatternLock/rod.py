"""Drawing-rod tip estimation (tool frame) from the front depth camera."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy import ndimage
from grid import depth_points

EDGE_MM = 0   # edge-pixel filter tested (10, 30 mm): made the tip estimate worse, off

HAND_BOTTOM_Z = -0.078
NOMINAL_ATTACH = np.array([0.004, 0.002, -0.078])  # rod attachment under the hand, median over demo point clouds   # tool-frame z below which only the rod is present (measured from demo point clouds)


def rod_points(frame, zmin_world=0.022, edge_mm=EDGE_MM):
    D = np.asarray(frame["front_depth_mm"], np.float64)
    P = depth_points(D, frame["front_intrinsic"], frame["front_extrinsic"])
    if edge_mm:
        # drop mixed / edge pixels: depth range in the 3x3 neighbourhood above edge_mm
        rng = ndimage.maximum_filter(D, 3) - ndimage.minimum_filter(D, 3)
        P[rng > edge_mm] = np.nan
    P = P.reshape(-1, 3)
    P = P[~np.isnan(P[:, 0])]
    P = P[P[:, 2] > zmin_world]
    e = np.asarray(frame["eef_state"], float)
    R = Rot.from_euler("xyz", e[3:]).as_matrix()
    Q = (P - e[:3]) @ R
    m = (Q[:, 2] > HAND_BOTTOM_Z) & (Q[:, 2] < 0.10) & (np.abs(Q[:, 0]) < 0.10) & (np.abs(Q[:, 1]) < 0.10)
    return Q[m]


def estimate_tip(point_sets, min_pts=15):
    """point_sets: list of (N,3) tool-frame rod points. Returns (tip(3,), info) or (None, info).
    Rod points: below the hand's bottom face slab (z > HAND_BOTTOM_Z + 0.004) and within 0.06 m (xy) of the pivot.
    Tip = median of the voxels within 4 mm of the 95th-percentile distance from the rod pivot."""
    Q = np.concatenate([p for p in point_sets if len(p)] or [np.zeros((0, 3))])
    Q = Q[(Q[:, 2] > HAND_BOTTOM_Z + 0.004) & (np.linalg.norm(Q[:, :2] - PIVOT[:2], axis=1) < 0.06)]
    info = {"n": int(len(Q))}
    if len(Q) < min_pts:
        return None, info
    vox = np.unique(np.round(Q / 0.002).astype(int), axis=0) * 0.002
    info["nvox"] = int(len(vox))
    dist = np.linalg.norm(vox - PIVOT, axis=1)
    far = np.percentile(dist, 95)
    tip = np.median(vox[dist >= far - 0.004], 0)
    info.update(tip=tip.round(4).tolist(), length=float(np.linalg.norm(tip - PIVOT)))
    return tip, info


# Rod pivot in the tool frame: least-squares intersection of the three demo rod lines (video rod: vertical through its end;
# demo1/demo2 exec rods: through their estimated ends along the axis the expert made vertical). Residuals 0.6-1.2 mm.
PIVOT = np.array([0.0054, 0.0016, -0.0936])


def rod_axis(tip):
    """Unit rod direction (tool frame, pointing from the pivot to the tip). Demo check: 0.5-1.1 deg from the expert's axis."""
    u = np.asarray(tip, float) - PIVOT
    n = np.linalg.norm(u)
    if n < 0.02:
        return np.array([0.0, 0.0, 1.0])
    return u / n


def hand_rotation_for_vertical_rod(tip, R0):
    """Rotation of the hand (world) closest to R0 that makes the rod axis point straight down (world -z)."""
    u_w = R0 @ rod_axis(tip)
    down = np.array([0.0, 0.0, -1.0])
    ax = np.cross(u_w, down)
    s, c = np.linalg.norm(ax), float(u_w @ down)
    if s < 1e-9:
        return R0.copy()
    Ralign = Rot.from_rotvec(ax / s * np.arctan2(s, c)).as_matrix()
    return Ralign @ R0
