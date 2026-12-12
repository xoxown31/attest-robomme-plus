"""Perception + memory for VideoPlaceButton (shell-game targets).
All numbers below were measured from the released demonstrations (see TOOLS.md).
"""
import re

import cv2
import numpy as np


def pix_to_world(depth_mm, K, E):
    """Back-project every pixel -> world (H,W,3); invalid depth -> nan."""
    H, W = depth_mm.shape
    z = depth_mm.astype(np.float64) / 1000.0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pc = np.stack([(u - K[0][2]) / K[0][0] * z, (v - K[1][2]) / K[1][1] * z, z], -1)
    R, t = np.asarray(E, float)[:3, :3], np.asarray(E, float)[:3, 3]
    pw = (pc - t) @ R
    pw[z <= 0] = np.nan
    return pw


def table_roi(pw):
    x, y = pw[..., 0], pw[..., 1]
    with np.errstate(invalid="ignore"):
        return (np.abs(y) < 0.45) & (x > -0.5) & (x < 0.3)


# ---------------------------------------------------------------- targets

def target_mask(rgb, pw):
    im = rgb.astype(np.int32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    m = (B > 1.15 * G + 3) & (R > 0.45 * B) & (B > 30)   # pink / magenta / purple rings (ratio test: light-invariant)
    z = np.nan_to_num(pw[..., 2], nan=1.0)
    m &= z < 0.02                                  # flat discs on the table
    m &= table_roi(pw)
    return m


DETECTOR = {"mode": "colour"}


def generic_target_mask(rgb, pw):
    """Fallback for unseen target colours: flat pixels whose chromaticity differs from the table's."""
    z = np.nan_to_num(pw[..., 2], nan=1.0)
    flat = (z < 0.010) & table_roi(pw)
    im = rgb.astype(np.float64) + 1.0
    ch = im / im.sum(-1, keepdims=True)
    ref = np.median(ch[flat], 0) if flat.sum() > 100 else np.array([1 / 3] * 3)
    dist = np.linalg.norm(ch - ref, axis=-1)
    return flat & (dist > 0.07)


def detect_targets(rgb, depth, K, E, min_area=15, pw=None, mode=None):
    if pw is None:
        pw = pix_to_world(depth, K, E)
    mode = mode or DETECTOR["mode"]
    m = (target_mask(rgb, pw) if mode == "colour" else generic_target_mask(rgb, pw)).astype(np.uint8)
    if mode != "colour":
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        min_area = max(min_area, 60)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_area:
            continue
        p = pw[lab == i]
        p = p[np.isfinite(p[:, 0])]
        if len(p) < 5:
            continue
        xy = np.median(p[:, :2], 0)
        out.append((float(xy[0]), float(xy[1]), int(st[i, 4])))
    return out


def find_slots(dets_per_frame, tol=0.006, min_frac=0.15):
    """Rest positions = detections that stay put between consecutive frames; cluster them."""
    pts = []
    prev = None
    for dets in dets_per_frame:
        cur = np.array([d[:2] for d in dets]) if dets else np.zeros((0, 2))
        if prev is not None and len(cur) and len(prev):
            dd = np.linalg.norm(cur[:, None] - prev[None], axis=2).min(1)
            pts += list(cur[dd < tol])
        prev = cur
    if not pts:
        return np.zeros((0, 2))
    pts = np.array(pts)
    slots = []
    used = np.zeros(len(pts), bool)
    while (~used).any():
        best, bi = -1, None
        cand = np.where(~used)[0]
        for i in cand[:: max(1, len(cand) // 400)]:
            c = (~used) & (np.linalg.norm(pts - pts[i], axis=1) < 0.03)
            if c.sum() > best:
                best, bi = c.sum(), c
        if best < max(5, min_frac * len(dets_per_frame)):
            break
        slots.append(np.median(pts[bi], 0))
        used |= bi
    return np.array(slots)


def swap_hits(dets_per_frame, times, slots, far=0.03, res_tol=0.015):
    S = len(slots)
    pairs = [(i, j) for i in range(S) for j in range(i + 1, S)]
    hits = []
    for dets, t in zip(dets_per_frame, times):
        for d in dets:
            p = np.array(d[:2])
            if S and np.linalg.norm(slots - p, axis=1).min() < far:
                continue
            best, bp = res_tol, None
            for (i, j) in pairs:
                m = (slots[i] + slots[j]) / 2
                r = np.linalg.norm(slots[i] - slots[j]) / 2
                res = abs(np.linalg.norm(p - m) - r)
                if res < best:
                    best, bp = res, (i, j)
            hits.append((float(t), bp, p))
    return hits


def swap_events(dets_per_frame, times, slots, gap=25, **kw):
    """Pairwise swaps: a target off every slot lying on the circle whose diameter joins two slots.
    Returns [(t_start, t_end, i, j, n_hits)]."""
    hits = swap_hits(dets_per_frame, times, slots, **kw)
    byp = {}
    for t, bp, p in hits:
        if bp is not None:
            byp.setdefault(bp, []).append(t)
    ev = []
    for p, ts in byp.items():
        ts = sorted(set(ts))
        s = ts[0]; last = ts[0]; n = 1
        for t in ts[1:]:
            if t - last > gap:
                ev.append((s, last, p[0], p[1], n)); s = t; n = 0
            last = t; n += 1
        ev.append((s, last, p[0], p[1], n))
    ev = [e for e in ev if e[4] >= 2]
    return sorted(ev)


# ---------------------------------------------------------------- cubes

COLOR_HUE = {"red": 0, "orange": 25, "yellow": 55, "green": 120, "cyan": 180, "blue": 230,
             "purple": 275, "magenta": 300, "pink": 330}


def goal_color(goal):
    g = goal.lower()
    m = re.search(r"\b(" + "|".join(COLOR_HUE) + r")\b\s+(cube|block|box)", g)
    if m:
        return m.group(1)
    for c in COLOR_HUE:
        if re.search(r"\b" + c + r"\b", g):
            return c
    return None   # no colour word: the cube the video's robot moved is used (see analyse_video2)


ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
            "last": -1, "final": -1, "most recently": -1, "latest": -1}


def goal_relation(goal):
    """('after'|'before', ordinal index; -1 = last). Default: first placement after the press."""
    g = goal.lower()
    rel = "before" if re.search(r"\bbefore\b[^.]*\bbutton", g) else "after"
    ordn = None
    for w, o in ORDINALS.items():
        if re.search(r"\b" + w + r"\b[^.]*\bplaced|\bplaced\b\s+(\w+\s+)?" + w + r"\b", g):
            ordn = o
            break
    if ordn is None:
        ordn = 0 if rel == "after" else -1
    return rel, ordn


def cube_blobs(rgb, depth, K, E, min_area=12, pw=None):
    """Saturated blobs standing above the table (cube faces) -> [(x, y, ztop, hue_deg, area, mask)]"""
    if pw is None:
        pw = pix_to_world(depth, K, E)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    S = hsv[..., 1].astype(int); V = hsv[..., 2].astype(int)
    z = np.nan_to_num(pw[..., 2], nan=-1)
    m = (S > 110) & (V > 40) & (z > 0.012) & (z < 0.07) & table_roi(pw)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_area:
            continue
        sel = lab == i
        ang = np.deg2rad(hsv[..., 0][sel].astype(float) * 2.0)
        hue = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
        p = pw[sel]; p = p[np.isfinite(p[:, 0])]
        if len(p) < 5:
            continue
        ztop = float(np.percentile(p[:, 2], 90))
        top = p[p[:, 2] > ztop - 0.006]
        if len(top) < 4:
            top = p
        out.append((float(np.median(top[:, 0])), float(np.median(top[:, 1])), ztop, hue, int(st[i, 4]), sel))
    return out


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def pick_named(blobs, color, max_d=45, hue=None):
    if not blobs:
        return None
    h = hue if hue is not None else COLOR_HUE.get(color, 0)
    best = min(blobs, key=lambda b: hue_dist(b[3], h) - 1e-4 * b[4])
    return best if hue_dist(best[3], h) <= max_d else None


def cube_yaw(blob, pw):
    """Yaw of the cube's top-face edges (mod pi/2, in [-pi/4, pi/4))."""
    p = pw[blob[5]]
    p = p[np.isfinite(p[:, 0])]
    top = p[p[:, 2] > blob[2] - 0.006]
    if len(top) < 8:
        return None
    rect = cv2.minAreaRect(top[:, :2].astype(np.float32) * 1000)
    a = np.deg2rad(rect[2])
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


# ---------------------------------------------------------------- robot-state events in the video

def robot_events(eef, grip_w, times):
    """Grasps, releases and button presses from the robot's own state in the video.
    Summed finger width: holding a cube ~0.037, closed empty ~0.0, open 0.08 (measured in demos)."""
    ev = []
    n = len(times)

    def cls(k):
        w = grip_w[k]
        return "open" if w > 0.06 else ("hold" if w > 0.015 else "closed")
    state = cls(0)
    for k in range(1, n):
        new = cls(k)
        if new == "hold" and cls(min(k + 2, n - 1)) == "closed":
            new = "closed"   # passing through while closing on nothing
        if new != state:
            if state == "hold" and new == "open":
                ev.append(("place", float(times[k]), eef[k, :3].copy(), k))
            elif new == "hold" and state == "open":
                ev.append(("grasp", float(times[k]), eef[k, :3].copy(), k))
            state = new
        if state == "closed" and eef[k, 2] < 0.08:
            if not ev or ev[-1][0] != "press" or times[k] - ev[-1][1] > 40:
                ev.append(("press", float(times[k]), eef[k, :3].copy(), k))
    if not any(e[0] == "press" for e in ev):
        ev += open_press_candidates(eef, grip_w, times, ev)[:1]
        ev.sort(key=lambda e: e[1])
    return ev


def open_press_candidates(eef, grip_w, times, ev):
    """Fallback (not seen in demos): TCP low with an open gripper, away from any grasp/release."""
    gt = [e[1] for e in ev if e[0] == "grasp"]
    pt = [e[1] for e in ev if e[0] == "place"]
    out = []
    for k in range(len(times)):
        t = times[k]
        if grip_w[k] > 0.06 and eef[k, 2] < 0.06 and \
                not any(-5 <= g - t <= 60 for g in gt) and not any(0 <= t - p <= 60 for p in pt):
            if not out or t - out[-1][1] > 40:
                out.append(("press", float(t), eef[k, :3].copy(), k))
    return out


def _E(v, k):
    E = v["front_extrinsic"]
    return E[k] if np.ndim(E) == 3 else E


def _K(v):
    K = v["front_intrinsic"]
    return K if np.ndim(K) == 2 else K[0]


def analyse_video(video, goal):
    T = len(video["front_rgb"])
    times = np.asarray(video["timestamps"], float) if "timestamps" in video else np.arange(T, dtype=float)
    K = _K(video)
    dets = [detect_targets(video["front_rgb"][t], video["front_depth_mm"][t], K, _E(video, t)) for t in range(T)]
    slots = find_slots(dets)
    swaps = swap_events(dets, times, slots)
    color = goal_color(goal)
    eef = np.asarray(video["eef_state"], float)
    grip_w = np.asarray(video["gripper_state"], float).sum(1)
    revs = robot_events(eef, grip_w, times)
    press = [e for e in revs if e[0] == "press"]
    t_press = press[0][1] if press else None
    info = {"slots": np.round(slots, 3).tolist(), "swaps": [[e[0], e[1], int(e[2]), int(e[3]), int(e[4])] for e in swaps],
            "color": color, "t_press": t_press,
            "events": [(e[0], e[1], [round(float(x), 3) for x in e[2]]) for e in revs], "place_checks": []}
    chosen = None
    places = [e for e in revs if e[0] == "place"]
    grasps = [e for e in revs if e[0] == "grasp"]
    h0 = COLOR_HUE.get(color, 0)
    for pe in places:
        if t_press is not None and pe[1] < t_press:
            continue
        L = pe[2][:2]
        if len(slots) == 0:
            break
        ds = np.linalg.norm(slots - L, axis=1)
        if ds.min() > 0.04:
            info["place_checks"].append((pe[1], -1, 0, 0))
            continue   # not on a target
        nxt = [g[3] for g in grasps if g[3] > pe[3]]
        k_end = min(nxt[0] if nxt else T, pe[3] + 80)
        votes = 0; checked = 0
        for k in range(pe[3] + 1, k_end):
            if eef[k, 2] < 0.09:
                continue   # gripper still around the cube
            bl = cube_blobs(video["front_rgb"][k], video["front_depth_mm"][k], K, _E(video, k))
            near = [b for b in bl if np.hypot(b[0] - L[0], b[1] - L[1]) < 0.035]
            if not near:
                continue
            checked += 1
            if min(hue_dist(b[3], h0) for b in near) < 45:
                votes += 1
            if checked >= 5:
                break
        info["place_checks"].append((pe[1], int(ds.argmin()), checked, votes))
        if checked and votes * 2 > checked:
            chosen = (pe[1], int(ds.argmin()))
            break
    if chosen is None:
        info["final_slot"] = None
        return info
    t_place, s = chosen
    s0 = s
    for e in swaps:
        if e[0] > t_place:
            if s == e[2]:
                s = e[3]
            elif s == e[3]:
                s = e[2]
    info.update(t_place=float(t_place), place_slot=s0, final_slot=int(s), target_xy=slots[s].tolist())
    return info


# ---------------------------------------------------------------- multi-target tracking (Hungarian, constant velocity)

def track_targets(dets_per_frame, times, init_xy, gate=0.06, far_gate=0.35, decay=0.7):
    """Track N identical targets through the frames in the given order (may be reversed time).
    init_xy: (N,2) positions at the first given frame. Returns list of (N,2) positions per frame."""
    from scipy.optimize import linear_sum_assignment
    P = np.array(init_xy, float).copy()
    V = np.zeros_like(P)
    lost = np.zeros(len(P), bool)
    out = [P.copy()]
    for k in range(1, len(dets_per_frame)):
        dt = abs(times[k] - times[k - 1]) or 1.0
        D = np.array([d[:2] for d in dets_per_frame[k]]) if dets_per_frame[k] else np.zeros((0, 2))
        pred = P + V * dt
        newP = pred.copy()
        matched_t = np.zeros(len(P), bool)
        if len(D):
            C = np.linalg.norm(pred[:, None] - D[None], axis=2)
            spd = np.linalg.norm(V, axis=1) * dt
            g = gate + 0.5 * spd
            Cg = np.where(C < g[:, None], C, 1e3)
            r, c = linear_sum_assignment(Cg)
            used_d = np.zeros(len(D), bool)
            for i, j in zip(r, c):
                if Cg[i, j] < 1e3:
                    newV = (D[j] - P[i]) / dt
                    V[i] = 0.5 * V[i] + 0.5 * newV if not lost[i] else newV * 0.5
                    newP[i] = D[j]; matched_t[i] = True; used_d[j] = True
            # second pass: leftover detections -> leftover tracks (re-acquire after occlusion)
            ld = np.where(~used_d)[0]; lt = np.where(~matched_t)[0]
            if len(ld) and len(lt):
                C2 = np.linalg.norm(pred[lt][:, None] - D[ld][None], axis=2)
                r2, c2 = linear_sum_assignment(C2)
                for i, j in zip(r2, c2):
                    if C2[i, j] < far_gate:
                        ti, dj = lt[i], ld[j]
                        newP[ti] = D[dj]; V[ti] = 0; matched_t[ti] = True
        for i in np.where(~matched_t)[0]:
            V[i] *= decay   # occluded: coast, slowing down
            lost[i] = np.linalg.norm(V[i]) > 1e-4
        lost[matched_t] = False
        P = newP
        out.append(P.copy())
    return out


def final_slot_of(dets, times, slots, k_place, s_place):
    """Identity tracking from the last frame back to the placement frame.
    Returns the slot index (at the end of the video) of the target that was at slot s_place at frame k_place."""
    T = len(dets)
    last = dets[-1]
    D = np.array([d[:2] for d in last]) if last else np.zeros((0, 2))
    init = slots.copy()   # at the end everything rests on the slots
    order = list(range(T - 1, k_place - 1, -1))
    tr = track_targets([dets[k] for k in order], [times[k] for k in order], init)
    Pp = tr[-1]
    # which track sits at the placement slot at k_place?
    i = int(np.argmin(np.linalg.norm(Pp - slots[s_place], axis=1)))
    return i, float(np.linalg.norm(Pp[i] - slots[s_place])), tr


# ---------------------------------------------------------------- slot occupancy -> swap events

def project(pts, K, E):
    P = np.asarray(pts, float) @ np.asarray(E, float)[:3, :3].T + np.asarray(E, float)[:3, 3]
    uv = P[:, :2] / P[:, 2:3] * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
    return uv, P[:, 2]


def slot_states(dets, depth, K, E, slots, near=0.025, occ_margin=0.02):
    """Per slot: 1 = target there, 0 = empty, -1 = view blocked (something nearer the camera)."""
    st = np.zeros(len(slots), int)
    D = np.array([d[:2] for d in dets]) if dets else np.zeros((0, 2))
    pts = np.c_[slots, np.full(len(slots), 0.007)]
    uv, zc = project(pts, K, E)
    H, W = depth.shape
    for i in range(len(slots)):
        if len(D) and np.linalg.norm(D - slots[i], axis=1).min() < near:
            st[i] = 1
            continue
        u, v = int(uv[i, 0]), int(uv[i, 1])
        win = depth[max(0, v - 3):v + 4, max(0, u - 4):u + 5].astype(float) / 1000.0
        win = win[win > 0]
        if len(win) == 0 or np.median(win) < zc[i] - occ_margin:
            st[i] = -1
    return st


def empty_runs(S, times, min_len=3):
    """S: (T, N) slot states. Runs of 'empty' per slot; blocked frames inside a run are bridged.
    Returns [(slot, t_start, t_end, k_start, k_end)]"""
    T, N = S.shape
    runs = []
    for i in range(N):
        k = 0
        while k < T:
            if S[k, i] == 0:
                a = k; b = k
                j = k + 1
                while j < T and S[j, i] != 1:
                    if S[j, i] == 0:
                        b = j
                    j += 1
                # extend start backwards over blocked frames
                a0 = a
                while a0 - 1 >= 0 and S[a0 - 1, i] == -1:
                    a0 -= 1
                if b - a + 1 >= min_len:
                    runs.append((i, float(times[a]), float(times[b]), a, b, float(times[a0]), float(times[min(j, T - 1)])))
                k = j
            else:
                k += 1
    return sorted(runs, key=lambda r: r[1])


def pair_score(dets_slice, slots, i, j, far=0.03):
    """How well the moving blobs in these frames look like targets travelling between slots i and j
    (two blobs point-symmetric about the midpoint, or one blob at the right distance from it)."""
    m = (slots[i] + slots[j]) / 2
    r = np.linalg.norm(slots[i] - slots[j]) / 2
    sc = 0.0
    for dets in dets_slice:
        mv = [np.array(d[:2]) for d in dets if np.linalg.norm(slots - np.array(d[:2]), axis=1).min() > far]
        best = 0.0
        for a in range(len(mv)):
            for b in range(a + 1, len(mv)):
                if np.linalg.norm((mv[a] + mv[b]) / 2 - m) < 0.025 and abs(np.linalg.norm(mv[a] - mv[b]) / 2 - r) < 0.05:
                    best = 1.0
        if best == 0:
            for p in mv:
                if abs(np.linalg.norm(p - m) - r) < 0.03:
                    best = max(best, 0.25)
        sc += best
    return sc


LONE_ON = [True]
SHORT_DUR = 6          # shortest empty run considered (frames)
SHORT_MIN_SCORE = 2.0  # symmetric-pair evidence required for runs shorter than min_dur
LONE_LOG = []   # swaps recovered with a hidden partner (debug)


def swap_events_occ(dets, S, times, slots, min_dur=18, tol=5):
    """Swaps from slot occupancy: groups of slots emptied together for about a swap duration."""
    allr = [r for r in empty_runs(S, times) if r[2] - r[1] >= SHORT_DUR]
    runs = []
    for r in allr:
        if r[2] - r[1] >= min_dur:
            runs.append(r)
            continue
        # short run (faster swaps than in the demos?): keep only if another slot was emptied at the same time
        # and the moving blobs are point-symmetric about the two slots' midpoint
        for q in allr:
            if q is not r and abs(q[1] - r[1]) <= tol and abs(q[2] - r[2]) <= tol and \
                    pair_score(dets[min(r[3], q[3]):max(r[4], q[4]) + 1], slots, r[0], q[0]) >= SHORT_MIN_SCORE:
                runs.append(r)
                break
    used = [False] * len(runs)
    info_lone = LONE_LOG
    del info_lone[:]
    events = []
    for a in range(len(runs)):
        if used[a]:
            continue
        grp = [a]
        for b in range(a + 1, len(runs)):
            if not used[b] and abs(runs[b][1] - runs[a][1]) <= tol and abs(runs[b][2] - runs[a][2]) <= tol:
                grp.append(b)
        for g in grp:
            used[g] = True
        sl = [runs[g][0] for g in grp]
        ka, kb = min(runs[g][3] for g in grp), max(runs[g][4] for g in grp)
        ds = dets[ka:kb + 1]
        # best perfect matching (greedy on scores; groups are small)
        cand = sorted(((pair_score(ds, slots, sl[x], sl[y]), sl[x], sl[y]) for x in range(len(sl)) for y in range(x + 1, len(sl))),
                      reverse=True)
        taken = set()
        for sc, i, j in cand:
            if i in taken or j in taken:
                continue
            if len(sl) > 2 and sc <= 0:
                continue
            taken |= {i, j}
            events.append((float(runs[a][1]), float(runs[a][2]), int(i), int(j), float(sc)))
        # a slot left alone: its partner may have been hidden (arm) for the whole swap
        for i in ([x for x in sl if x not in taken] if LONE_ON[0] else []):
            win = S[ka + 1:kb, :]
            hidden = [j for j in range(len(slots)) if j not in sl and len(win) and not (win[:, j] == 1).any()
                      and (win[:, j] == -1).any()]
            sc = [(pair_score(ds, slots, i, j), j) for j in hidden]
            sc = [x for x in sc if x[0] >= 2.0]
            if sc:
                best = max(sc)
                events.append((float(runs[a][1]), float(runs[a][2]), int(min(i, best[1])), int(max(i, best[1])),
                               float(best[0])))
                info_lone.append((runs[a][1], i, best[1], best[0]))
    return sorted(events)


def apply_swaps(s, events, t_after):
    for e in events:
        if e[0] > t_after:
            if s == e[2]:
                s = e[3]
            elif s == e[3]:
                s = e[2]
    return s


# ---------------------------------------------------------------- full analysis (v2: occupancy-based swaps)

FULL_RATE_P90_SPEED = 0.0113   # m per frame, 90th pct of TCP speed in the demos' videos (0.0110-0.0116)


def video_times(video):
    T = len(video["front_rgb"])
    for key in ("timestamps", "timestamp", "time_index", "frame_index", "native_step", "steps", "t"):
        if key in video:
            ts = np.asarray(video[key], float).reshape(-1)
            if len(ts) == T and np.all(np.diff(ts) > 0):
                return ts / max(np.median(np.diff(ts)), 1e-9) * _stride_guess(video) if key in ("timestamp",) else ts
    return np.arange(T, dtype=float) * _stride_guess(video)


def _stride_guess(video):
    e = np.asarray(video["eef_state"], float)[:, :3]
    if len(e) < 20:
        return 1.0
    s = np.linalg.norm(np.diff(e, axis=0), axis=1)
    st = float(np.percentile(s, 90)) / FULL_RATE_P90_SPEED
    return max(1.0, st) if st > 1.4 else 1.0


def reference_hue(video, K, color, grasps, eef):
    """Hue of the named cube as it looks in THIS scene (robust to lighting / colour shifts).
    Named colour: the cube in the last video frame closest to the canonical hue (within 60 deg).
    No colour word: the cube under the video robot's first grasp, seen before the gripper came down."""
    T = len(video["front_rgb"])
    if color is not None:
        bl = cube_blobs(video["front_rgb"][T - 1], video["front_depth_mm"][T - 1], K, _E(video, T - 1))
        b = pick_named(bl, color, max_d=60)
        return b[3] if b is not None else COLOR_HUE.get(color, 0)
    for g in grasps:
        L = g[2][:2]
        for k in range(g[3] - 1, -1, -1):
            if eef[k, 2] < 0.12:
                continue
            bl = cube_blobs(video["front_rgb"][k], video["front_depth_mm"][k], K, _E(video, k))
            near = [b for b in bl if np.hypot(b[0] - 0.010 - L[0], b[1] - L[1]) < 0.035]
            if near:
                return max(near, key=lambda b: b[4])[3]
            if g[3] - k > 80:
                break
    return None


def analyse_video2(video, goal, force_generic=False):
    T = len(video["front_rgb"])
    times = video_times(video)
    K = _K(video)
    pws = []
    dets = []
    for t in range(T):
        pw = pix_to_world(video["front_depth_mm"][t], K, _E(video, t))
        dets.append(detect_targets(video["front_rgb"][t], video["front_depth_mm"][t], K, _E(video, t), pw=pw))
    slots = find_slots(dets)
    DETECTOR["mode"] = "colour"
    if len(slots) < 3 or force_generic:
        DETECTOR["mode"] = "generic"
        dets = [detect_targets(video["front_rgb"][t], video["front_depth_mm"][t], K, _E(video, t)) for t in range(T)]
        slots = find_slots(dets)
    info = {"slots": np.round(slots, 4).tolist(), "T": T, "detector": DETECTOR["mode"], "stride": float(np.median(np.diff(times))) if T > 1 else 1.0}
    color = goal_color(goal)
    info["color"] = color
    if len(slots) == 0:
        info["final_slot"] = None
        return info
    S = np.array([slot_states(dets[t], video["front_depth_mm"][t], K, _E(video, t), slots) for t in range(T)])
    swaps = swap_events_occ(dets, S, times, slots)
    info["swaps"] = [[round(e[0]), round(e[1]), e[2], e[3], round(e[4], 1)] for e in swaps]
    eef = np.asarray(video["eef_state"], float)
    grip_w = np.asarray(video["gripper_state"], float).sum(1)
    revs = robot_events(eef, grip_w, times)
    info["events"] = [(e[0], round(e[1]), [round(float(x), 3) for x in e[2]]) for e in revs]
    press = [e for e in revs if e[0] == "press"]
    t_press = press[0][1] if press else None
    info["t_press"] = t_press
    places = [e for e in revs if e[0] == "place"]
    grasps = [e for e in revs if e[0] == "grasp"]
    h0 = reference_hue(video, K, color, grasps, eef)
    info["hue"] = h0
    rel, ordn = goal_relation(goal)
    info["relation"] = [rel, ordn]
    checks = []
    cands = []       # placements of the named cube on a target: (t, slot)
    anyc = []        # placements on a target, colour not confirmed
    for pe in places:
        if t_press is not None and rel == "after" and pe[1] < t_press:
            continue
        if t_press is not None and rel == "before" and pe[1] > t_press:
            continue
        if rel == "after" and ordn >= 0 and len(cands) > ordn:
            break
        L = pe[2][:2]
        ds = np.linalg.norm(slots - L, axis=1)
        if ds.min() > 0.04:
            checks.append((round(pe[1]), -1, 0, 0))
            continue   # not on a target
        nxt = [g[3] for g in grasps if g[3] > pe[3]]
        k_end = min(nxt[0] if nxt else T, pe[3] + 40)
        votes = 0; checked = 0
        for k in range(pe[3] + 1, k_end):
            if eef[k, 2] < 0.09:
                continue
            bl = cube_blobs(video["front_rgb"][k], video["front_depth_mm"][k], K, _E(video, k))
            near = [b for b in bl if np.hypot(b[0] - 0.010 - L[0], b[1] - L[1]) < 0.035]
            if not near:
                continue
            checked += 1
            if h0 is None or min(hue_dist(b[3], h0) for b in near) < 30:
                votes += 1
            if checked >= 5:
                break
        checks.append((round(pe[1]), int(ds.argmin()), checked, votes))
        anyc.append((pe[1], int(ds.argmin())))
        if checked and votes * 2 > checked:
            cands.append((pe[1], int(ds.argmin())))
    info["place_checks"] = checks
    pool = cands if cands else anyc
    if not cands and anyc:
        info["used_fallback"] = True
    chosen = None
    if pool:
        o = ordn if ordn >= 0 else len(pool) + ordn
        chosen = pool[min(max(o, 0), len(pool) - 1)]
    if chosen is None:
        info["final_slot"] = None
        return info
    t_place, s0 = chosen
    s = apply_swaps(s0, swaps, t_place)
    info.update(t_place=float(t_place), place_slot=s0, final_slot=int(s), target_xy=slots[s].tolist())
    return info
