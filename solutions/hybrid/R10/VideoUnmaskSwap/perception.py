"""Depth-based perception for VideoUnmaskSwap: cubes, container tops, tracking through the conditioning video.

Thresholds measured from the demonstrations (see TOOLS.md):
  cube top z ~0.030-0.034 m, container top surfaces z ~0.050-0.075 m, container top footprint ~5.5 cm.
"""
import numpy as np
import scipy.ndimage as nd

CUBE_ZMIN, CUBE_ZMAX = 0.008, 0.045
TOP_ZMIN, TOP_ZMAX = 0.045, 0.13
XMAX = 0.25          # workspace bound (camera side)
R_ASSIGN = 0.040     # point -> track assignment radius (m)
MIN_FRAC = 0.45      # fraction of a full top-point count needed to trust a measured centroid


def world_points(depth_mm, K, E):
    depth_mm = np.asarray(depth_mm)
    K = np.asarray(K, float); E = np.asarray(E, float)
    H, W = depth_mm.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_mm.astype(float) / 1000.0
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    P = (pc - E[:3, 3]) @ E[:3, :3]
    return P, depth_mm > 0


def top_points(get, cams=("front",)):
    """World points of container tops. get(key) -> array for that key of one frame."""
    out = []
    for c in cams:
        try:
            P, ok = world_points(get(c + "_depth_mm"), get(c + "_intrinsic"), get(c + "_extrinsic"))
        except Exception:
            continue
        z = P[..., 2]
        m = ok & (z > TOP_ZMIN) & (z < TOP_ZMAX) & (P[..., 0] < XMAX)
        out.append(P[m])
    if not out:
        return np.zeros((0, 3))
    return np.concatenate(out, 0)


def occupancy_points(P, res=0.005):
    """Unique top-down cells (centres) occupied by points P: density-independent fusion of cameras."""
    if len(P) == 0:
        return np.zeros((0, 2))
    q = np.unique(np.floor(P[:, :2] / res).astype(np.int64), axis=0)
    return (q + 0.5) * res


def grid_blobs(P, res=0.005, min_cells=20):
    """Top-down occupancy blobs of points P (N,3). Returns list of dict(xy, cells)."""
    if len(P) == 0:
        return []
    x0, y0 = P[:, 0].min() - 0.01, P[:, 1].min() - 0.01
    ix = ((P[:, 0] - x0) / res).astype(int); iy = ((P[:, 1] - y0) / res).astype(int)
    G = np.zeros((ix.max() + 2, iy.max() + 2), bool); G[ix, iy] = True
    G = nd.binary_closing(G, iterations=1)
    lab, n = nd.label(G)
    out = []
    for i in range(1, n + 1):
        c = np.argwhere(lab == i)
        if len(c) < min_cells:
            continue
        out.append({"xy": np.array([x0 + (c[:, 0].mean() + 0.5) * res, y0 + (c[:, 1].mean() + 0.5) * res]), "cells": len(c)})
    return out


def detect_cubes(rgb, depth_mm, K, E, min_px=12):
    """Cubes on the table (before containers cover them). Returns list of dict(xy, rgb, npx)."""
    P, ok = world_points(depth_mm, K, E)
    z = P[..., 2]
    m = ok & (z > CUBE_ZMIN) & (z < CUBE_ZMAX) & (P[..., 0] < XMAX)
    lab, n = nd.label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < min_px:
            continue
        top = mm & (z > 0.022)
        if top.sum() < 3:
            top = mm
        out.append({"xy": P[mm][:, :2].mean(0), "rgb": np.asarray(rgb)[top].astype(float).mean(0), "npx": int(mm.sum())})
    return out


def count_top_points(depth_mm, K, E):
    P, ok = world_points(depth_mm, K, E)
    z = P[..., 2]
    return int((ok & (z > TOP_ZMIN) & (z < TOP_ZMAX) & (P[..., 0] < XMAX)).sum())


class Tracker:
    """Tracks N identical containers in the top-down plane.

    Each frame: predict (damped constant velocity), assign points to the nearest predicted centre within R_ASSIGN
    (Voronoi split separates touching containers), a few mean-shift iterations, accept a measured centre only if the
    track got enough points (else coast / partial blend)."""

    def __init__(self, centers):
        self.c = np.array(centers, float).reshape(-1, 2)
        self.v = np.zeros_like(self.c)
        self.full = None
        self.coast = np.zeros(len(self.c), int)
        self.cnt = np.zeros(len(self.c))

    def step(self, P, dt=1.0):
        if len(self.c) == 0:
            return
        pred = self.c + self.v * dt
        xy = occupancy_points(P)
        cen = pred.copy()
        cnt = np.zeros(len(cen))
        for _ in range(3):
            if len(xy) == 0:
                break
            D = np.linalg.norm(xy[:, None] - cen[None], axis=2)
            a = D.argmin(1); dm = D[np.arange(len(xy)), a]
            new = cen.copy()
            for i in range(len(cen)):
                sel = (a == i) & (dm < R_ASSIGN)
                cnt[i] = sel.sum()
                if cnt[i] > 0:
                    new[i] = xy[sel].mean(0)
            cen = new
        if self.full is None:
            self.full = float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 1.0
        good = cnt >= MIN_FRAC * self.full
        w = np.clip(cnt / max(self.full, 1.0), 0, 1)[:, None] * 0.5
        meas = np.where(good[:, None], cen, pred * (1 - w) + cen * w)
        vnew = (meas - self.c) / dt
        self.v = np.where(good[:, None], 0.5 * self.v + 0.5 * vnew, 0.8 * self.v)
        self.c = meas
        self.coast = np.where(good, 0, self.coast + 1)
        self.cnt = cnt
        if good.any():
            self.full = 0.95 * self.full + 0.05 * float(np.median(cnt[good]))


def occupancy_blobs(xy, res=0.005):
    """Connected components of occupancy cell centres xy (M,2). Returns list of index arrays into xy."""
    if len(xy) == 0:
        return []
    q = np.floor(xy / res).astype(int)
    q0 = q.min(0) - 2
    G = np.zeros(tuple(q.max(0) - q0 + 3), bool)
    G[q[:, 0] - q0[0], q[:, 1] - q0[1]] = True
    G = nd.binary_closing(G, iterations=1)
    lab, n = nd.label(G)
    L = lab[q[:, 0] - q0[0], q[:, 1] - q0[1]]
    return [np.flatnonzero(L == i) for i in range(1, n + 1)]


class BlobTracker(Tracker):
    """Tracker with a one-container-per-track constraint.

    Each frame the occupancy cells are split into connected blobs; a blob of c cells holds k = round(c / full) containers
    (>= 1). Tracks are assigned to blob slots by Hungarian matching on predicted-position distance (gate 9 cm), so two
    tracks can only share a blob that is big enough for two containers. Inside a blob the cells are split among its
    tracks by Voronoi mean-shift (as in Tracker)."""

    GATE = 0.09

    def step(self, P, dt=1.0):
        from scipy.optimize import linear_sum_assignment
        n = len(self.c)
        if n == 0:
            return
        pred = self.c + self.v * dt
        xy = occupancy_points(P)
        blobs = [b for b in occupancy_blobs(xy) if len(b) >= 8]
        if self.full is None:
            sizes = [len(b) for b in blobs]
            self.full = float(np.median(sizes)) if sizes else 100.0
        slots, scen = [], []
        for bi, b in enumerate(blobs):
            k = max(1, int(round(len(b) / max(self.full, 1.0))))
            cb = xy[b].mean(0)
            for _ in range(k):
                slots.append(bi); scen.append(cb)
        meas = pred.copy(); cnt = np.zeros(n); good = np.zeros(n, bool)
        if slots:
            # cost: distance from prediction to the closest cell of the blob (works for big / partial blobs)
            C = np.zeros((n, len(slots)))
            for j, bi in enumerate(slots):
                pts = xy[blobs[bi]]
                C[:, j] = np.sqrt(((pts[None] - pred[:, None]) ** 2).sum(-1)).min(1)
            C = C + 1e-3 * np.linalg.norm(pred[:, None] - np.array(scen)[None], axis=2)
            r, cidx = linear_sum_assignment(C)
            groups = {}
            for i, j in zip(r, cidx):
                if C[i, j] < self.GATE:
                    groups.setdefault(slots[j], []).append(i)
            for bi, tids in groups.items():
                pts = xy[blobs[bi]]
                cen = pred[tids].copy()
                for _ in range(4):
                    D = np.linalg.norm(pts[:, None] - cen[None], axis=2)
                    a = D.argmin(1)
                    for m_, i in enumerate(tids):
                        sel = a == m_
                        cnt[i] = sel.sum()
                        if cnt[i] > 0:
                            cen[m_] = pts[sel].mean(0)
                for m_, i in enumerate(tids):
                    meas[i] = cen[m_]
        good = cnt >= MIN_FRAC * self.full
        w = np.clip(cnt / max(self.full, 1.0), 0, 1)[:, None] * 0.5
        newc = np.where(good[:, None], meas, pred * (1 - w) + meas * w)
        vnew = (newc - self.c) / dt
        self.v = np.where(good[:, None], 0.5 * self.v + 0.5 * vnew, 0.8 * self.v)
        self.c = newc
        self.coast = np.where(good, 0, self.coast + 1)
        self.cnt = cnt
        if good.any():
            self.full = 0.95 * self.full + 0.05 * float(np.median(cnt[good]))
