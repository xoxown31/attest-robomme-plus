"""Multi-object tracker in world xy over the conditioning video (front + wrist depth blobs)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import perception as P

OBJ_ZMIN, OBJ_ZMAX = 0.012, 0.08   # object blob top height band (objects measured 0.040-0.041 m, button 0.033)
BASE_XMIN = -0.40                  # robot base appears at x=-0.565 in the front camera


def detections(frame, idx=None, cams=("wrist", "front"), exclude_xy=None, exclude_r=0.0, robot_xy=None, robot_r=0.0):
    """Fused object detections: list of (xy, weight, source)."""
    dets = []
    for c in cams:
        dep = frame[f"{c}_depth_mm"]; E = frame[f"{c}_extrinsic"]
        if idx is not None:
            dep = dep[idx]; E = E[idx]
        bl, _ = P.image_blobs(dep, frame[f"{c}_intrinsic"], E, min_px=10 if c == "front" else 40)
        for b in bl:
            if b["tall"] or b["xy"][0] < BASE_XMIN or not (OBJ_ZMIN < b["zmax"] < OBJ_ZMAX):
                continue
            if exclude_xy is not None and np.linalg.norm(b["xy"] - exclude_xy) < exclude_r:
                continue
            if robot_xy is not None and np.linalg.norm(b["xy"] - robot_xy) < robot_r:
                continue
            xy = b["xy"]
            if c == "wrist":
                # top surface centroid is less biased by side faces
                p = b["pts"]; top = p[p[:, 2] > b["zmax"] - 0.012]
                if len(top) > 5:
                    xy = top[:, :2].mean(0)
            dets.append({"xy": np.asarray(xy, float), "src": c, "n": b["n"], "blob": b})
    # merge front detections that duplicate a wrist detection
    out = [d for d in dets if d["src"] == "wrist"]
    for d in dets:
        if d["src"] != "front":
            continue
        if any(np.linalg.norm(d["xy"] - w["xy"]) < 0.035 for w in out if w["src"] == "wrist"):
            continue
        out.append(d)
    return out


class MOT:
    def __init__(self, init_xy, gate=0.05, spawn=False):
        self.spawn = spawn
        self.p = [np.asarray(x, float) for x in init_xy]
        self.v = [np.zeros(2) for _ in init_xy]
        self.miss = [0 for _ in init_xy]
        self.gate = gate

    def step(self, dets, dt=1.0):
        n = len(self.p)
        pred = [self.p[i] + self.v[i] * dt for i in range(n)]
        if dets and n:
            D = np.array([[np.linalg.norm(pred[i] - d["xy"]) for d in dets] for i in range(n)])
            C = np.where(D < self.gate * (1 + 0.5 * np.minimum(np.array(self.miss), 4))[:, None], D, 1e3)
            r, c = linear_sum_assignment(C)
            assigned = {}
            for i, j in zip(r, c):
                if C[i, j] < 1e3:
                    assigned[i] = j
        else:
            assigned = {}
        for i in range(n):
            if i in assigned:
                x = dets[assigned[i]]["xy"]
                nv = (x - self.p[i]) / dt
                self.v[i] = 0.5 * self.v[i] + 0.5 * nv
                self.p[i] = x; self.miss[i] = 0
            else:
                self.p[i] = pred[i]; self.v[i] = self.v[i] * 0.7; self.miss[i] += 1
        if self.spawn and dets:
            used = set(assigned.values())
            for j, d in enumerate(dets):
                if j in used:
                    continue
                if min(np.linalg.norm(d["xy"] - q) for q in self.p) > 0.03:
                    self.p.append(np.asarray(d["xy"], float)); self.v.append(np.zeros(2)); self.miss.append(0)
        return assigned


def static_mask(video, idxs, frac=0.8):
    s = np.zeros((P.NX, P.NY))
    for t in idxs:
        s += P.height_occ(video, t)[0]
    return s / max(len(idxs), 1) > frac


def occ_detections(frame, idx=None, static=None, cams=("front", "wrist"), area1=None, extra_exclude=None):
    occ, tall, _ = P.height_occ(frame, idx, cams)
    ex = tall if static is None else (tall | static)
    if extra_exclude is not None:
        ex = ex | extra_exclude
    ex = P.ndimage.binary_dilation(ex, iterations=2)
    bl = [b for b in P.occ_blobs(occ, exclude=ex) if b["xy"][0] > BASE_XMIN]
    out = []
    for b in bl:
        k = 1 if not area1 else int(np.clip(np.round(b["n"] / area1), 1, 4))
        if k == 1:
            out.append({"xy": b["xy"], "n": b["n"], "k": 1, "cellxy": b["cellxy"]})
        else:
            from sklearn.cluster import KMeans
            km = KMeans(k, n_init=3, random_state=0).fit(b["cellxy"])
            for j in range(k):
                out.append({"xy": km.cluster_centers_[j], "n": int((km.labels_ == j).sum()), "k": k, "cellxy": b["cellxy"][km.labels_ == j]})
    return out
