"""Perception helpers for PickHighlight: depth-based cube / button detection in the front camera,
highlight scoring by change against a reference frame, and a simple multi-object tracker."""
import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import linear_sum_assignment

_GRID = {}


def world_points(dep, K, E):
    H, W = dep.shape
    if (H, W) not in _GRID:
        _GRID[(H, W)] = np.mgrid[0:H, 0:W]
    v, u = _GRID[(H, W)]
    z = dep.astype(np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    return (pc - E[:3, 3]) @ E[:3, :3]


def project(P, K, E):
    P = np.asarray(P, float) @ np.asarray(E, float)[:3, :3].T + np.asarray(E, float)[:3, 3]
    uv = P[:, :2] / P[:, 2:3] * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
    return uv, P[:, 2]


def blobs(pw, valid, zlo, zhi, minpx, xmin=-0.45):
    """Connected components of pixels whose world z lies in (zlo, zhi). Returns (list of dicts, label image)."""
    Z = pw[..., 2]
    m = valid & (Z > zlo) & (Z < zhi) & (pw[..., 0] > xmin)
    lab, n = ndi.label(m)
    if n == 0:
        return [], lab
    idx = np.arange(1, n + 1)
    cnt = ndi.sum(np.ones_like(Z), lab, idx)
    mx = ndi.mean(pw[..., 0], lab, idx); my = ndi.mean(pw[..., 1], lab, idx); mz = ndi.mean(Z, lab, idx)
    out = []
    for i in range(n):
        if cnt[i] >= minpx:
            out.append({"xy": np.array([mx[i], my[i]]), "n": int(cnt[i]), "z": float(mz[i]), "label": i + 1})
    return out, lab


def cube_yaw(pts):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square top face from its xy points (4th-harmonic of corner angles)."""
    p = np.asarray(pts)[:, :2]
    if len(p) < 10:
        return 0.0
    c = p - p.mean(0)
    ang = np.arctan2(c[:, 1], c[:, 0]); r2 = (c ** 2).sum(1)
    s = (r2 ** 2 * np.sin(4 * ang)).sum(); co = (r2 ** 2 * np.cos(4 * ang)).sum()
    yaw = (np.arctan2(s, co) - np.pi) / 4.0  # corners at yaw + pi/4 + k pi/2
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class Tracker:
    """Track N objects (xy) frame to frame with constant-velocity prediction and Hungarian assignment."""

    def __init__(self, xys, gate=0.03):
        self.p = np.array(xys, float).reshape(-1, 2)
        self.v = np.zeros_like(self.p)
        self.miss = np.zeros(len(self.p), int)
        self.gate = gate

    def update(self, dets, frozen=()):
        dets = np.asarray(dets, float).reshape(-1, 2)
        fz = np.zeros(len(self.p), bool)
        for i in frozen:
            fz[i] = True
        if fz.any():
            keep = np.where(~fz)[0]
            sub = Tracker(self.p[keep], self.gate); sub.v = self.v[keep]; sub.miss = self.miss[keep]
            sub.update(dets)
            self.p[keep] = sub.p; self.v[keep] = sub.v; self.miss[keep] = sub.miss
            self.v[fz] = 0
            return
        pred = self.p + self.v
        if len(dets) == 0 or len(pred) == 0:
            self.p = pred; self.v *= 0.8; self.miss += 1
            return
        C = np.linalg.norm(pred[:, None] - dets[None], axis=-1)
        r, c = linear_sum_assignment(C)
        got = np.zeros(len(pred), bool)
        for i, j in zip(r, c):
            if C[i, j] < self.gate:
                nv = dets[j] - self.p[i]
                self.v[i] = 0.5 * self.v[i] + 0.5 * nv
                self.p[i] = dets[j]; got[i] = True; self.miss[i] = 0
        # second pass: re-acquire missing tracks with a gate that grows with the time unseen
        used = set(int(j) for i, j in zip(r, c) if got[i])
        ui = np.where(~got)[0]; uj = np.array([j for j in range(len(dets)) if j not in used], int)
        if len(ui) and len(uj):
            C2 = np.linalg.norm(self.p[ui][:, None] - dets[uj][None], axis=-1)
            r2, c2 = linear_sum_assignment(C2)
            for a, b in zip(r2, c2):
                i, j = ui[a], uj[b]
                if C2[a, b] < (min(0.03 + 0.004 * self.miss[i], 0.10) if self.miss[i] <= 15 else 1.0):
                    self.v[i] = 0; self.p[i] = dets[j]; got[i] = True; self.miss[i] = 0
        for i in np.where(~got)[0]:
            self.p[i] = pred[i]; self.miss[i] += 1
            self.v[i] *= 0.7 if self.miss[i] <= 4 else 0.0
        self.last_seen = getattr(self, "last_seen", self.p.copy())
        self.last_seen[got] = self.p[got]


def split_blob(p, maxext=0.068):
    """Split xy points of a merged top-face blob into single-cube clusters (2-means, recursive)."""
    if len(p) < 20:
        return [p]
    ext = max(np.ptp(p @ np.array([np.cos(a), np.sin(a)])) for a in np.linspace(0, np.pi, 8, endpoint=False))
    if ext < maxext:
        return [p]
    c = p - p.mean(0)
    w, V = np.linalg.eigh(c.T @ c)
    s = c @ V[:, -1]
    a, b = p[s < 0], p[s >= 0]
    for _ in range(8):
        if len(a) == 0 or len(b) == 0:
            return [p]
        ca, cb = a.mean(0), b.mean(0)
        da = np.linalg.norm(p - ca, axis=1); db = np.linalg.norm(p - cb, axis=1)
        a, b = p[da <= db], p[da > db]
    if len(a) < 8 or len(b) < 8:
        return [p]
    return split_blob(a, maxext) + split_blob(b, maxext)


class Perceiver:
    """Front-camera cube tracking + highlight scoring. Feed every frame through update()."""

    CUBE_TOP = 0.0405  # measured top-face height of cubes in demos (m)

    def __init__(self, frame):
        K, E, dep = frame["front_intrinsic"], frame["front_extrinsic"], frame["front_depth_mm"]
        pw = world_points(dep, K, E)
        allb, lab = blobs(pw, dep > 0, 0.01, 0.08, 15)
        self.cube_top = self.CUBE_TOP
        tops = []
        self.button = None
        zmaxes = []
        for b in allb:
            m = lab == b["label"]
            zmax = float(np.percentile(pw[..., 2][m], 97))
            zmaxes.append(zmax)
        if zmaxes:
            self.cube_top = float(np.median(zmaxes))
        cands = []
        for b, zmax in zip(allb, zmaxes):
            m = lab == b["label"]
            if zmax < self.cube_top - 0.004:
                cands.append((m.sum(), zmax, b))
        if cands:
            n, zmax, b = max(cands, key=lambda c: c[0])
            m = lab == b["label"]
            top = m & (pw[..., 2] > zmax - 0.004)
            self.button = np.r_[pw[top][:, :2].mean(0), zmax]
        dets, yaws = self.detect(frame, pw)
        self.trk = Tracker([d for d in dets])
        self.yaw = np.array(yaws)
        self.n = len(dets)
        self.ref = frame["front_rgb"].astype(np.float32)
        self.ref_dep = dep.astype(np.int32)
        self.ref_pw = pw
        self.init_xy = self.trk.p.copy()
        self.hl = np.zeros(self.n)        # max highlight score seen
        self.hl_hist = []
        self.static = True
        self.moved_any = False

    def detect(self, frame, pw=None, eef=None):
        K, E, dep = frame["front_intrinsic"], frame["front_extrinsic"], frame["front_depth_mm"]
        if pw is None:
            pw = world_points(dep, K, E)
        valid = dep > 0
        if eef is not None and eef[2] < 0.12:   # gripper fingers can enter the cube-top height band
            r = np.linalg.norm(pw[..., :2] - np.asarray(eef[:2]), axis=-1)
            valid &= r > 0.06
        lo = self.cube_top - 0.006 if hasattr(self, "cube_top") else 0.03
        b, lab = blobs(pw, valid, lo, self.cube_top + 0.01 if hasattr(self, "cube_top") else 0.05, 12)
        dets, yaws = [], []
        # occluders: anything clearly above the cube tops (robot arm, lifted cube) or invalid depth
        high = (dep <= 0) | (pw[..., 2] > self.cube_top + 0.02) if hasattr(self, "cube_top") else (dep <= 0)
        if eef is not None and eef[2] < 0.12:
            high |= ~valid & (dep > 0)
        highd = ndi.binary_dilation(high, iterations=2)
        bad = set(np.unique(lab[highd]).tolist())
        for x in b:
            if x["label"] in bad:
                continue
            if self.button is not None and np.linalg.norm(x["xy"] - self.button[:2]) < 0.03 and x["z"] < self.cube_top - 0.004:
                continue
            p = pw[lab == x["label"]]
            for q in split_blob(p[:, :2]):
                if len(q) >= 12:
                    dets.append(q.mean(0)); yaws.append(cube_yaw(q))
        return dets, yaws

    def highlight_scores(self, frame):
        """Per-track count of changed table/cube pixels (vs the reference frame), Voronoi-assigned to tracks."""
        rgb = frame["front_rgb"].astype(np.float32)
        dep = frame["front_depth_mm"].astype(np.int32)
        ok = (dep > 0) & (np.abs(dep - self.ref_dep) < 15) & (self.ref_pw[..., 2] < self.cube_top + 0.01)
        if ok.sum() < 100:
            return np.zeros(self.n)
        gain = np.median(rgb[ok] + 1, axis=0) / np.median(self.ref[ok] + 1, axis=0)
        cur = rgb / gain
        dif = cur - self.ref
        mag = np.abs(dif).sum(-1)
        # uniform darkening = shadow, ignore
        ratio = (cur + 5) / (self.ref + 5)
        shadow = (dif.max(-1) < 0) & (ratio.std(-1) < 0.06)
        ch = ok & (mag > 60) & ~shadow
        sc = np.zeros(self.n); den = np.zeros(self.n)
        if ch.sum() == 0 or self.n == 0:
            return sc
        P = self.ref_pw[ok][:, :2]; c = ch[ok]
        D = np.linalg.norm(P[:, None] - self.init_xy[None], axis=-1)
        j = D.argmin(1); near = D.min(1) < 0.06
        np.add.at(den, j[near], 1)
        np.add.at(sc, j[near & c], 1)
        return sc / np.maximum(den, 30)

    def update(self, frame, eef=None, frozen=(), use_wrist=True):
        dets, yaws = self.detect(frame, eef=eef)
        self.n_front = len(dets)
        if use_wrist and eef is not None and eef[2] > 0.08 and "wrist_depth_mm" in frame:
            try:
                for xy, yw, npx in wrist_cubes(frame, self.cube_top):
                    if self.button is not None and np.linalg.norm(xy - self.button[:2]) < 0.03:
                        continue
                    if not dets or min(np.linalg.norm(np.asarray(dets) - xy, axis=1)) > 0.025:
                        dets.append(xy); yaws.append(yw)
            except Exception:
                pass
        old = self.trk.p.copy()
        self.trk.update(dets, frozen)
        seen = self.trk.miss == 0
        step = np.linalg.norm(self.trk.p - old, axis=1)
        self.last_motion = float(step[seen].max()) if seen.any() else 0.0
        self.n_seen = int(seen.sum())
        if len(dets):
            D = np.linalg.norm(self.trk.p[:, None] - np.asarray(dets)[None], axis=-1)
            for i in range(self.n):
                j = D[i].argmin()
                if D[i, j] < 0.004:
                    self.yaw[i] = yaws[j]
        disp = np.linalg.norm(self.trk.p - self.init_xy, axis=1)
        if self.static and disp.max() > 0.004 and (self.trk.miss == 0).all():
            self.static = False
        if self.static:
            s = self.highlight_scores(frame)
            self.hl_hist.append(s)
            self.hl = np.maximum(self.hl, s)

    def reset_reference(self, frame):
        """Restart highlight observation from the current frame (used if no highlight was seen before the press)."""
        self.ref = frame["front_rgb"].astype(np.float32)
        self.ref_dep = frame["front_depth_mm"].astype(np.int32)
        self.ref_pw = world_points(frame["front_depth_mm"], frame["front_intrinsic"], frame["front_extrinsic"])
        self.init_xy = self.trk.p.copy()
        self.hl = np.zeros(self.n); self.static = True

    def highlighted(self, min_frac=0.05, rel=0.12):
        if self.hl.max() < min_frac:
            return np.zeros(self.n, bool)
        return self.hl >= max(min_frac, rel * self.hl.max())


def wrist_cubes(frame, cube_top, zlo=None, zhi=None, minpx=30):
    """Top faces seen by the wrist camera: list of (xy, yaw, npx). Default band = cube tops."""
    dep = frame["wrist_depth_mm"]
    pw = world_points(dep, frame["wrist_intrinsic"], frame["wrist_extrinsic"])
    lo = cube_top - 0.006 if zlo is None else zlo
    hi = cube_top + 0.008 if zhi is None else zhi
    b, lab = blobs(pw, dep > 0, lo, hi, minpx, xmin=-10)
    H, W = dep.shape
    border = np.zeros_like(dep, bool); border[[0, -1], :] = True; border[:, [0, -1]] = True
    bad = set(np.unique(lab[border]).tolist())
    out = []
    for x in b:
        if x["label"] in bad:
            continue
        p = pw[lab == x["label"]]
        for q in split_blob(p[:, :2]):
            if len(q) >= minpx:
                out.append((q.mean(0), cube_yaw(q), len(q)))
    return out
