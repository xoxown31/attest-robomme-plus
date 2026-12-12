"""Conditioning-video analysis: which container hides which cube, and where each container ends up."""
import re
import numpy as np
import perception as pc
TRACKER = "blob"   # "blob" (one track per container, BlobTracker) or "voronoi" (Tracker); see TOOLS.md

COLOR_PROTOS = {  # mean top-face RGB measured on the demonstrations' cubes (TOOLS.md)
    "red": (214, 4, 4), "green": (5, 212, 5), "blue": (5, 5, 204), "yellow": (206, 204, 6),
    "orange": (205, 146, 6), "purple": (160, 74, 196), "white": (197, 197, 197), "black": (49, 49, 49),
}
EXTRA_WORDS = ["pink", "cyan", "brown", "gray", "grey", "magenta"]
EXTRA_PROTOS = {"pink": (230, 120, 180), "cyan": (5, 200, 200), "brown": (120, 70, 20), "gray": (128, 128, 128),
                "grey": (128, 128, 128), "magenta": (210, 5, 210)}
ALL_PROTOS = {**COLOR_PROTOS, **EXTRA_PROTOS}


def color_feat(rgb):
    rgb = np.asarray(rgb, float) + 1.0
    s = rgb.sum()
    chrom = rgb / s                       # brightness-invariant chromaticity
    return chrom, s


def classify(rgb, candidates):
    """Nearest colour name among candidates, chromaticity first; achromatic names by brightness."""
    chrom, s = color_feat(rgb)
    best, bd = None, 1e9
    for name in candidates:
        pch, ps = color_feat(ALL_PROTOS[name])
        d = np.linalg.norm(chrom - pch) * 3.0
        if name in ("white", "black", "gray", "grey"):
            d += 0.6 * abs(np.log(s / ps))
        if d < bd:
            best, bd = name, d
    return best, bd


def normalise(rgb, ref):
    """Express rgb relative to the (neutral) container colour ref, scaled so a 231-grey container maps to 231."""
    ref = np.asarray(ref, float)
    chrom = ref / ref.sum()
    if np.abs(chrom - 1 / 3).max() < 0.08:      # neutral-ish reference: full white balance
        return np.asarray(rgb, float) / ref * 231.0
    return np.asarray(rgb, float) / ref.mean() * 231.0   # coloured containers: brightness only


def parse_goal(goal):
    """Ordered list of (colour, all_flag) from the task sentence."""
    words = list(ALL_PROTOS.keys())
    g = goal.lower()
    out = []
    for m in re.finditer(r"\b(" + "|".join(words) + r")\b", g):
        start = max(0, m.start() - 40)
        ctx = g[start:m.start()]
        seg = re.split(r",|;|\bthen\b|\bfollowed by\b|\band\b|\bafter\b|\bnext\b", ctx)[-1]
        after = g[m.end():m.end() + 12]
        all_flag = (bool(re.search(r"\ball\b|\bevery\b|\beach\b|\bboth\b|\bcontainers\b|\bcups\b|\bboxes\b", seg))
                    or after.startswith(" cubes") or after.startswith(" blocks") or after.startswith(" ones"))
        out.append((m.group(1), all_flag))
    return out


class ShellMemory:
    """Online: cubes at reveal -> tracks through the video and the first execution steps until the shuffle stops."""

    def __init__(self, cams=("front", "wrist")):
        self.cams = cams
        self.cubes, self.tr, self.info = [], None, {}
        self.still = 0
        self.hist = []

    def start(self, video):
        T = len(video["front_depth_mm"])
        K = video["front_intrinsic"]
        get = lambda t: (lambda k: video[k] if k.endswith("intrinsic") else video[k][t])
        ntop = np.array([pc.count_top_points(video["front_depth_mm"][t], K, video["front_extrinsic"][t]) for t in range(T)])
        thr = 0.3 * ntop.max() if ntop.max() > 0 else 1
        tc = int(np.argmax(ntop > thr)) if (ntop > thr).any() else 0
        best, bcubes = None, []
        for t in range(max(0, tc - 12), max(tc - 1, 1)):
            cubes = []
            for cam in ("front", "wrist"):
                try:
                    cs = pc.detect_cubes(video[cam + "_rgb"][t], video[cam + "_depth_mm"][t], video[cam + "_intrinsic"],
                                         video[cam + "_extrinsic"][t])
                except Exception:
                    cs = []
                med = float(np.median([c["npx"] for c in cs])) if cs else 1.0
                for c in cs:
                    c["cam"] = cam
                    c["q"] = c["npx"] / max(med, 1.0)  # visibility relative to this camera's typical cube
                    # two cubes cannot be closer than a container width (~5.5 cm): same cube seen twice
                    dup = [j for j, o in enumerate(cubes) if np.linalg.norm(c["xy"] - o["xy"]) < 0.045]
                    if not dup:
                        cubes.append(c)
                    elif c["q"] > cubes[dup[0]]["q"]:
                        cubes[dup[0]] = c
            if len(cubes) >= len(bcubes):
                best, bcubes = t, cubes
        # a cube is real only if container-top points appear over it when the containers drop
        # (static scenery such as a pillar has high points both before and after)
        Pb = pc.top_points(get(max(best - 1, 0) if best is not None else 0), cams=self.cams)
        Pa = np.concatenate([pc.top_points(get(min(tc + j, T - 1)), cams=self.cams) for j in (0, 1)], 0)
        def near(P, xy, r=0.03):
            return int((np.linalg.norm(P[:, :2] - xy, axis=1) < r).sum()) if len(P) else 0
        if len(Pa):
            keep = [c for c in bcubes if near(Pa, c["xy"]) >= 10 and near(Pb, c["xy"]) < 0.3 * near(Pa, c["xy"])]
            # containers with no visible cube under them: track them too (unknown colour)
            P0 = pc.top_points(get(tc), cams=self.cams)
            for b in pc.grid_blobs(P0):
                if b["cells"] >= 60 and all(np.linalg.norm(b["xy"] - c["xy"]) > 0.05 for c in keep) and near(Pb, b["xy"]) < 10:
                    keep.append({"xy": b["xy"], "rgb": None, "npx": 0, "cam": None})
            bcubes = keep
        # white balance: container tops are the same neutral material in every frame of the episode, so cube colours
        # are expressed relative to them (cancels global brightness / colour casts)
        tref = min(tc + 2, T - 1)
        self.ref = {}
        for cam in ("front", "wrist"):
            try:
                P, ok = pc.world_points(video[cam + "_depth_mm"][tref], video[cam + "_intrinsic"], video[cam + "_extrinsic"][tref])
                m = ok & (P[..., 2] > 0.06) & (P[..., 2] < pc.TOP_ZMAX) & (P[..., 0] < pc.XMAX)
                if m.sum() > 50:
                    self.ref[cam] = np.median(np.asarray(video[cam + "_rgb"][tref])[m].astype(float), 0) + 1.0
            except Exception:
                pass
        for c in bcubes:
            c["rgb_raw"] = c["rgb"]
            if c["rgb"] is not None and c.get("cam") in self.ref:
                c["rgb"] = normalise(c["rgb"], self.ref[c["cam"]])
        self.cubes = bcubes
        self.tr = (pc.BlobTracker if TRACKER == "blob" else pc.Tracker)([c["xy"] for c in bcubes])
        # video frames are uniformly subsampled (<=512 of the native frames); native video length measured on demos = 756
        self.dt_video = 1.0
        if "timestamp" in video:
            ts = np.asarray(video["timestamp"], float)
            if len(ts) > 2 and np.all(np.diff(ts) > 0):
                self.dt_video = float(np.median(np.diff(ts[:-1])) * 20.0) if ts[-1] < 1e3 else 1.0
        elif T < 700:
            self.dt_video = 755.0 / max(T - 2, 1)
        for t in range(tc, T):
            self.tr.step(pc.top_points(get(t), cams=self.cams), dt=self.dt_video)
            self.hist.append(self.tr.c.copy())
        self.info = {"tc": tc, "cube_frame": best, "n_cubes": len(bcubes), "T": T, "dt": round(self.dt_video, 3)}

    def update(self, frame):
        if self.tr is None or len(self.tr.c) == 0:
            return
        prev = self.tr.c.copy()
        self.tr.step(pc.top_points(lambda k: frame[k], cams=self.cams), dt=1.0)
        mv = np.linalg.norm(self.tr.c - prev, axis=1).max()
        self.still = self.still + 1 if mv < 0.0015 else 0
        self.hist.append(self.tr.c.copy())

    def colors(self, candidates=None):
        cand = candidates or list(COLOR_PROTOS.keys())
        return [classify(c["rgb"], cand)[0] if c["rgb"] is not None else None for c in self.cubes]
