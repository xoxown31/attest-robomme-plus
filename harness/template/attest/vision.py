"""(s14 copy, adds embed: DINOv2-base CLS + mean patch features.)
Vision tools for the memory layer (classical models served by a separate process; no VLM).

segment(rgb, text=None, box=None, threshold=0.3) -> [{"mask": bool HxW, "score": float, "box_xyxy": [x0,y0,x1,y1]}]
    SAM3 open-vocabulary segmentation (text phrase and/or pixel box prompt). Sorted by score.
detect(rgb, text, box_threshold=0.35, text_threshold=0.25) -> [{"box_xyxy": [...], "score": float, "label": str}]
    Grounding DINO (base) open-vocabulary detection. text: lower-case phrases separated by " . " e.g. "red cube . button ."
track(video, queries) -> {"tracks": float32 (T, N, 2) pixel (x, y), "visible": bool (T, N)}
    CoTracker3 (offline). video: uint8 (T, H, W, 3); queries: [[t, x, y], ...] pixel coords at frame t (N <= 256).
depth_to_points(depth_mm, K, extrinsic, mask=None, stride=1) -> (N, 3) world-frame points (m) of valid depth pixels.
    depth_mm: int16 HxW (0 = invalid); K: 3x3; extrinsic: 3x4 world->camera (OpenCV).
Timeouts: segment/detect wait at most `timeout` s (default 3), track at most 30 s; then they raise VisionTimeout
(a TimeoutError). The service is shared and can be slow when busy, so catch it and fall back.
STATS counts calls / timeouts / errors in this process; the harness reports it per episode.
"""
from __future__ import annotations

import json
import os
from multiprocessing.connection import Client

import numpy as np

_SOCK = os.environ.get("VISION_SOCK", "vision.sock")


DEFAULT_TIMEOUT = float(os.environ.get("VISION_TIMEOUT", "3")) or None  # unit: s (harness default; 0 = wait forever)
TRACK_TIMEOUT = 10 * DEFAULT_TIMEOUT if DEFAULT_TIMEOUT else None  # unit: s (harness default)
STATS = {"calls": 0, "timeouts": 0, "errors": 0, "wait_s": 0.0}


class VisionTimeout(TimeoutError):
    pass


def _call(header, body: bytes, timeout=DEFAULT_TIMEOUT):
    import time
    STATS["calls"] += 1; t0 = time.time()
    try:
        c = Client(_SOCK, family="AF_UNIX")
        try:
            c.send_bytes(json.dumps(header).encode()); c.send_bytes(body)
            if not c.poll(timeout):
                STATS["timeouts"] += 1
                raise VisionTimeout(f"vision {header.get('op')} > {timeout} s")
            status, value = c.recv()
        finally:
            c.close()
    except VisionTimeout:
        raise
    except Exception:
        STATS["errors"] += 1
        raise
    finally:
        STATS["wait_s"] += time.time() - t0
    if status != "ok":
        STATS["errors"] += 1
        raise RuntimeError(value)
    return value


def _img(rgb):
    return np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3])


def segment(rgb, text=None, box=None, threshold: float = 0.3, timeout: float = DEFAULT_TIMEOUT):
    im = _img(rgb)
    r = _call({"op": "segment", "h": im.shape[0], "w": im.shape[1], "text": text,
               "box": None if box is None else [float(v) for v in box], "threshold": float(threshold)}, im.tobytes(), timeout)
    out = []
    for d in r:
        h, w = d["hw"]
        out.append({"mask": np.unpackbits(np.frombuffer(d["mask_bits"], np.uint8), count=h * w).reshape(h, w).astype(bool),
                    "score": float(d["score"]), "box_xyxy": list(d["box_xyxy"])})
    return out


def detect(rgb, text: str, box_threshold: float = 0.35, text_threshold: float = 0.25, timeout: float = DEFAULT_TIMEOUT):
    im = _img(rgb)
    return _call({"op": "detect", "h": im.shape[0], "w": im.shape[1], "text": str(text),
                  "box_threshold": float(box_threshold), "text_threshold": float(text_threshold)}, im.tobytes(), timeout)


def track(video, queries, timeout: float = TRACK_TIMEOUT):
    v = np.ascontiguousarray(np.asarray(video, np.uint8)[..., :3])
    r = _call({"op": "track", "t": v.shape[0], "h": v.shape[1], "w": v.shape[2],
               "queries": [[float(x) for x in q] for q in queries]}, v.tobytes(), timeout)
    return {"tracks": np.asarray(r["tracks"], np.float32), "visible": np.asarray(r["visible"], bool)}


def depth_to_points(depth_mm, K, extrinsic, mask=None, stride: int = 1):
    d = np.asarray(depth_mm, np.float64) / 1000.0
    K = np.asarray(K, np.float64); E = np.asarray(extrinsic, np.float64)
    v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    z = d[v, u]; ok = z > 0
    if mask is not None:
        ok &= np.asarray(mask, bool)[v, u]
    u, v, z = u[ok] + 0.5, v[ok] + 0.5, z[ok]
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    R, t = E[:3, :3], E[:3, 3]
    return (pc - t) @ R  # camera -> world: R^T (p - t)


def embed(rgbs, timeout: float = DEFAULT_TIMEOUT):
    """Frozen DINOv2-base image features for one image (H,W,3) or a batch (N,H,W,3), uint8 RGB.
    Returns float32 (N, 1536): [CLS token (768), mean of patch tokens (768)]. Up to 64 images per call."""
    v = np.asarray(rgbs, np.uint8)
    if v.ndim == 3:
        v = v[None]
    v = np.ascontiguousarray(v[..., :3])
    r = _call({"op": "embed", "n": v.shape[0], "h": v.shape[1], "w": v.shape[2]}, v.tobytes(), timeout)
    return np.asarray(r, np.float32)
