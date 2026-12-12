"""Run-time perception helpers: locate the cube and the target in world coordinates from front RGB-D."""
import numpy as np
import cv2

try:
    import vision
except Exception:  # pragma: no cover
    vision = None


def backproject_all(depth_mm, K, E):
    """Full-image world points (H,W,3) (nan where depth invalid)."""
    H, W = depth_mm.shape
    z = depth_mm.astype(float) / 1000.0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    K = np.asarray(K, float); E = np.asarray(E, float)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    R, t = E[:3, :3], E[:3, 3]
    P = (pc - t) @ R
    P[z <= 0] = np.nan
    return P


TABLE_RGB_REF = np.array([187.0, 112.0, 70.0])   # median table RGB (image rows 150-255) in 10 demo frames (+-3)


def normalise(rgb):
    """Per-channel gain so the table's median colour matches the demos (brightness and white-balance shifts)."""
    rgb = np.ascontiguousarray(rgb)
    med = np.median(rgb[150:, :, :].reshape(-1, 3), axis=0).astype(np.float32)
    if np.any(med < 15):
        return rgb
    gain = TABLE_RGB_REF / med
    if np.all(np.abs(gain - 1.0) < 0.04) or np.any(gain < 0.4) or np.any(gain > 2.5):
        return rgb
    return np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _hsv(rgb):
    return cv2.cvtColor(normalise(rgb), cv2.COLOR_RGB2HSV).astype(int)


def red_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 4) | (h >= 172)) & (s > 150) & (v > 40)


def purple_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 125) & (h <= 165) & (s > 60) & (v > 80)


def _components(mask, min_px=8):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [lab == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]


def _seg(rgb, text):
    if vision is None:
        return []
    try:
        return vision.segment(rgb, text=text)
    except Exception:
        return []


def cube_candidates(frame, use_sam=True):
    """List of {xy, top, yaw, n, src} for red-cube-like blobs (world frame)."""
    rgb = frame['front_rgb']
    P = backproject_all(frame['front_depth_mm'], frame['front_intrinsic'], frame['front_extrinsic'])
    masks = []
    if use_sam:
        masks += [(r['mask'], 'sam%.2f' % r['score']) for r in _seg(rgb, 'red cube') if r['score'] > 0.3]
    masks += [(m, 'color') for m in _components(red_mask(rgb))]
    out = []
    for m, src in masks:
        pts = P[m]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 5:
            continue
        top = np.percentile(pts[:, 2], 95)
        if not (0.02 < top < 0.09):
            continue
        if np.ptp(pts[:, :2], 0).max() > 0.09:
            continue
        tf = pts[pts[:, 2] > top - 0.006]
        if len(tf) < 3:
            tf = pts
        xy = np.median(tf[:, :2], 0)
        yaw = 0.0
        if len(tf) >= 5:
            yaw = np.deg2rad(cv2.minAreaRect(tf[:, :2].astype(np.float32))[2])
        out.append({'xy': xy, 'top': float(top), 'yaw': float(yaw), 'n': int(len(pts)), 'src': src})
    return out


def target_candidates(frame, use_sam=True):
    rgb = frame['front_rgb']
    P = backproject_all(frame['front_depth_mm'], frame['front_intrinsic'], frame['front_extrinsic'])
    masks = []
    if use_sam:
        masks += [(r['mask'], 'sam%.2f' % r['score']) for r in _seg(rgb, 'purple target') if r['score'] > 0.3]
    masks += [(m, 'color') for m in _components(purple_mask(rgb))]
    out = []
    for m, src in masks:
        pts = P[m]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 5 or np.median(pts[:, 2]) > 0.03 or np.ptp(pts[:, :2], 0).max() > 0.12:
            continue
        out.append({'xy': np.median(pts[:, :2], 0), 'n': int(len(pts)), 'src': src})
    return out


def pick_best(cands):
    if not cands:
        return None
    return sorted(cands, key=lambda c: (-('sam' in c['src']), -c['n']))[0]


def teal_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 84) & (h <= 98) & (s > 95) & (s < 175) & (v > 55)


def slate_mask(rgb):
    """Lever (striker) handle: dark slate grey-blue."""
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 95) & (h <= 112) & (s > 30) & (s < 80) & (v > 50) & (v < 150)


def shaft_mask(rgb):
    hsv = _hsv(rgb); s, v = hsv[..., 1], hsv[..., 2]
    return (s < 70) & (v > 90)


def handles(frame, kind='teal'):
    """Tool handles: list of {c (xy centre), top, axis (unit xy, pointing to the shaft side), len, n}."""
    rgb = frame['front_rgb']
    P = backproject_all(frame['front_depth_mm'], frame['front_intrinsic'], frame['front_extrinsic'])
    m = teal_mask(rgb) if kind == 'teal' else slate_mask(rgb)
    sh = shaft_mask(rgb)
    SP = P[sh]; SP = SP[np.isfinite(SP).all(1)]
    SP = SP[(SP[:, 2] > 0.004) & (SP[:, 2] < 0.06)]
    out = []
    for comp in _components(m, 6):
        pts = P[comp]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 6:
            continue
        top = float(np.percentile(pts[:, 2], 95))
        if kind == 'teal' and not (0.008 < top < 0.06):
            continue
        if kind == 'slate' and not (0.08 < top < 0.2):
            continue
        sel = pts if kind == 'teal' else pts[pts[:, 2] > top - 0.03]
        xy = sel[:, :2]; c = np.median(xy, 0)
        C = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2)
        w, V = np.linalg.eigh(C); ax = V[:, 1]
        L = float(np.ptp((xy - c) @ ax))
        # orient the axis toward the shaft (grey pixels within a corridor)
        if len(SP):
            r = SP[:, :2] - c; al = r @ ax; pe = np.abs(r @ np.array([-ax[1], ax[0]]))
            corr = (pe < 0.012) & (np.abs(al) > 0.04) & (np.abs(al) < 0.30)
            if corr.sum():
                if np.sum(al[corr] > 0) < np.sum(al[corr] < 0):
                    ax = -ax
        out.append({'c': c, 'top': top, 'axis': ax, 'len': L, 'n': int(len(pts))})
    return out


def cyan_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 80) & (h <= 100) & (s > 100) & (v > 150)


def blobs(frame, mask, zlo=-1, zhi=1, min_px=3):
    P = backproject_all(frame['front_depth_mm'], frame['front_intrinsic'], frame['front_extrinsic'])
    out = []
    for comp in _components(mask, min_px):
        pts = P[comp]; pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < min_px:
            continue
        z = float(np.median(pts[:, 2]))
        if zlo < z < zhi:
            out.append({'xy': np.median(pts[:, :2], 0), 'z': z, 'top': float(np.percentile(pts[:, 2], 95)), 'n': int(len(pts)), 'pts': pts})
    return out


def lever_parts(frame):
    """Lever/striker: slate handle top (elevated) and its cyan tip on the table. Returns (handle_xy, top_z, tip_xy or None)."""
    hs = blobs(frame, slate_mask(frame['front_rgb']), 0.05, 0.25, 15)
    if not hs:
        return None
    h = max(hs, key=lambda b: b['n'])
    pts = h['pts']; top = float(np.percentile(pts[:, 2], 95))
    hxy = np.median(pts[pts[:, 2] > top - 0.03][:, :2], 0)
    tips = blobs(frame, cyan_mask(frame['front_rgb']), 0.0, 0.05, 3)
    best = None
    for t in tips:
        dd = np.linalg.norm(t['xy'] - hxy)
        if 0.24 < dd < 0.42 and (best is None or abs(dd - 0.32) < abs(np.linalg.norm(best - hxy) - 0.32)):
            best = t['xy']
    return hxy, top, best


def pink_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 12) | (h >= 165)) & (s > 40) & (s < 125) & (v > 150)


def tool_ends(frame):
    """Pink tool ends: list of {xy, top, kind: 'ball' | 'flat', n, ext}."""
    out = []
    for b in blobs(frame, pink_mask(frame['front_rgb']), -0.01, 0.06, 4):
        ext = np.ptp(b['pts'][:, :2], 0)
        if ext.max() > 0.15:
            continue
        kind = 'ball' if b['top'] > 0.022 else 'flat'
        out.append({'xy': b['xy'], 'top': b['top'], 'kind': kind, 'n': b['n'], 'ext': ext, 'pts': b['pts']})
    return out


def find_tool(frame, end_kind, dmin, dmax):
    """Pair a teal handle with a pink end of the given kind at handle-end distance in [dmin, dmax].
    Returns (handle dict, end dict) or None."""
    hs = handles(frame, 'teal'); es = [e for e in tool_ends(frame) if e['kind'] == end_kind]
    best = None
    for h in hs:
        for e in es:
            dd = np.linalg.norm(e['xy'] - h['c'])
            if dmin < dd < dmax:
                # end should lie roughly along the handle axis
                ax = (e['xy'] - h['c']) / dd
                al = abs(float(ax @ h['axis']))
                score = al + 0.001 * e['n']
                if best is None or score > best[0]:
                    best = (score, h, e)
    return None if best is None else (best[1], best[2])


def yellow_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 20) & (h <= 35) & (s > 120) & (v > 100)


def obstacles(frame):
    """xy of other movable objects (yellow balls, teal handles, slate lever handles) seen by the front camera."""
    pts = [b['xy'] for b in blobs(frame, yellow_mask(frame['front_rgb']), 0.0, 0.08, 5)]
    pts += [h['c'] for h in handles(frame, 'teal')]
    pts += [b['xy'] for b in blobs(frame, slate_mask(frame['front_rgb']), 0.05, 0.25, 15)]
    return pts


def blue_mask(rgb):
    hsv = _hsv(rgb); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 95) & (h <= 115) & (s > 60) & (v > 60)


def ramp_model(frame):
    """Largest blue component: plane fit of its upper surface. Returns dict(pts, a, b, c, down (unit xy)) or None."""
    P = backproject_all(frame['front_depth_mm'], frame['front_intrinsic'], frame['front_extrinsic'])
    comps = _components(blue_mask(frame['front_rgb']), 200)
    if not comps:
        return None
    m = max(comps, key=lambda c: c.sum())
    pts = P[m]; pts = pts[np.isfinite(pts).all(1)]
    pts = pts[pts[:, 2] > 0.008]
    if len(pts) < 100:
        return None
    A = np.c_[pts[:, :2], np.ones(len(pts))]
    w = np.ones(len(pts))
    for _ in range(4):  # robust reweighting (side faces are outliers)
        coef = np.linalg.lstsq(A * w[:, None], pts[:, 2] * w, rcond=None)[0]
        r = np.abs(A @ coef - pts[:, 2]); w = 1.0 / (1.0 + (r / 0.005) ** 2)
    a, b, c = coef
    g = -np.array([a, b]); ng = np.linalg.norm(g)
    if ng < 0.05:
        return None
    return {'pts': pts, 'a': a, 'b': b, 'c': c, 'down': g / ng, 'slope': ng}


def yellow_ball(frame):
    bs = blobs(frame, yellow_mask(frame['front_rgb']), 0.0, 0.08, 5)
    if not bs:
        return None
    b = max(bs, key=lambda x: x['n'])
    return {'xy': b['xy'], 'top': b['top']}
