"""Depth-based top-down perception for VideoRepick (no learned parts).

World frame: table surface at z ~ 0 (measured from demo depth: median z of valid front pixels = 0.000 m).
Objects = connected groups of grid cells containing points ZMIN < z < ZTOP. Both cameras can be fused.
"""
import numpy as np
from scipy import ndimage

X0, X1, Y0, Y1, RES = -0.42, 0.42, -0.45, 0.45, 0.004
NX, NY = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
ZMIN, ZTOP, ZTALL = 0.004, 0.085, 0.10


def cam_points(depth_mm, K, E, stride=1):
    d = np.asarray(depth_mm, np.float64)[::stride, ::stride] / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    u = u * stride + 0.5; v = v * stride + 0.5
    ok = d > 0
    z = d[ok]; u = u[ok]; v = v[ok]
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return (pc - E[:3, 3]) @ E[:3, :3]


def to_cells(p):
    ix = np.floor((p[:, 0] - X0) / RES).astype(int); iy = np.floor((p[:, 1] - Y0) / RES).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return ix, iy, ok


def cell_xy(ix, iy):
    return np.stack([X0 + (np.asarray(ix) + 0.5) * RES, Y0 + (np.asarray(iy) + 0.5) * RES], -1)


def maps(frame, cams=("front", "wrist"), idx=None):
    """(band_count, zmax_band, tall) grids for one frame. idx selects a time index if arrays are stacked."""
    cnt = np.zeros((NX, NY), np.int32); zmx = np.zeros((NX, NY), np.float32); tall = np.zeros((NX, NY), bool)
    for c in cams:
        dep = frame[f"{c}_depth_mm"]; E = frame[f"{c}_extrinsic"]
        if idx is not None:
            dep = dep[idx]; E = E[idx]
        p = cam_points(dep, frame[f"{c}_intrinsic"], E)
        ix, iy, ok = to_cells(p)
        z = p[:, 2]
        b = ok & (z > ZMIN) & (z < ZTOP)
        np.add.at(cnt, (ix[b], iy[b]), 1)
        np.maximum.at(zmx, (ix[b], iy[b]), z[b].astype(np.float32))
        if c == "front":
            tb = ok & (z >= ZTALL) & (z < 0.6)
            tall[ix[tb], iy[tb]] = True
    return cnt, zmx, tall


def blobs(cnt, zmx, exclude=None, min_cells=6, min_pts=1):
    occ = cnt >= min_pts
    if exclude is not None:
        occ &= ~exclude
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), bool))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i
        nc = int(m.sum())
        if nc < min_cells:
            continue
        ix, iy = np.nonzero(m); ix = ix + sl[0].start; iy = iy + sl[1].start
        xy = cell_xy(ix, iy); w = np.sqrt(cnt[ix, iy].astype(float))
        c = (xy * w[:, None]).sum(0) / w.sum()
        out.append({"xy": c, "n": nc, "zmax": float(zmx[ix, iy].max()), "cells": (ix, iy)})
    return out


def principal_yaw(cells):
    """Angle (rad, world frame) of the long axis of a blob's footprint, and elongation ratio."""
    ix, iy = cells
    xy = cell_xy(ix, iy)
    if len(xy) < 3:
        return 0.0, 1.0
    C = np.cov((xy - xy.mean(0)).T)
    w, V = np.linalg.eigh(C)
    a = V[:, 1]
    return float(np.arctan2(a[1], a[0])), float(np.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12)))


def image_blobs(depth_mm, K, E, zmin=ZMIN, ztop=ZTOP, min_px=8, close=1):
    """Connected components of elevated pixels in one camera image.
    Returns list of dicts: xy (world centroid of points), n (pixels), zmax, pts (N,3), mask (bool HxW), tall (touches z>ZTALL)."""
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(E, np.float64)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
    pw = (pc - E[:3, 3]) @ E[:3, :3]
    z = pw[..., 2]
    valid = d > 0
    band = valid & (z > zmin) & (z < ztop)
    tallm = valid & (z >= ZTALL)
    if close:
        band = ndimage.binary_closing(band, structure=np.ones((3, 3), bool), iterations=close) & valid & (z > zmin)
    lab, n = ndimage.label(band, structure=np.ones((3, 3), bool))
    talld = ndimage.binary_dilation(tallm, structure=np.ones((3, 3), bool), iterations=2)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        m = np.zeros_like(band); m[sl] = lab[sl] == i
        npx = int(m.sum())
        if npx < min_px:
            continue
        p = pw[m]
        out.append({"xy": np.median(p[:, :2], 0), "n": npx, "zmax": float(p[:, 2].max()), "pts": p, "mask": m,
                    "tall": bool((m & talld).any()), "uv": np.array(ndimage.center_of_mass(m))[::-1]})
    return out, pw


def height_occ(frame, idx=None, cams=("front", "wrist"), zmin=0.012, ztop=ZTOP):
    """Fused top-down occupancy (cells with points in the object height band) and a tall-structure mask."""
    occ = np.zeros((NX, NY), bool); tall = np.zeros((NX, NY), bool); zmx = np.zeros((NX, NY), np.float32)
    for c in cams:
        dep = frame[f"{c}_depth_mm"]; E = frame[f"{c}_extrinsic"]
        if idx is not None:
            dep = dep[idx]; E = E[idx]
        p = cam_points(dep, frame[f"{c}_intrinsic"], E)
        ix, iy, ok = to_cells(p)
        z = p[:, 2]
        b = ok & (z > zmin) & (z < ztop)
        occ[ix[b], iy[b]] = True
        np.maximum.at(zmx, (ix[b], iy[b]), z[b].astype(np.float32))
        tb = ok & (z >= 0.088) & (z < 0.13)   # ground-standing tall structures pass this band; the hovering robot does not
        tall[ix[tb], iy[tb]] = True
    return occ, tall, zmx


def occ_blobs(occ, exclude=None, min_cells=8, close_it=2):
    o = occ.copy()
    if exclude is not None:
        o &= ~exclude
    o = ndimage.binary_closing(o, structure=np.ones((3, 3), bool), iterations=close_it)
    if exclude is not None:
        o &= ~exclude
    lab, n = ndimage.label(o, structure=np.ones((3, 3), bool))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i
        if m.sum() < min_cells:
            continue
        ix, iy = np.nonzero(m); ix = ix + sl[0].start; iy = iy + sl[1].start
        xy = cell_xy(ix, iy)
        out.append({"xy": xy.mean(0), "n": len(ix), "cellxy": xy})
    return out
