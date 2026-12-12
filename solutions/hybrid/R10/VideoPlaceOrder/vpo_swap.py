"""Slot-swap model of the VideoPlaceOrder targets (measured from the demonstrations, see TOOLS.md):
- between motions every target disc sits on one of a fixed set of slots (the disc centres in the last video frame);
- a motion swaps the discs of slot pairs (a, b); during the swap the two discs are point-symmetric about the
  midpoint of the two slots (measured: pair midpoint error < 5 mm in demo0 frames 100/106).
We detect swaps from per-frame disc detections and propagate a slot index through them."""
import numpy as np
import cv2
from vpo_track import world_map, band_mask, DISC_R


def detections(depth_mm, K, E):
    """Disc-like components of the height-band mask -> list of world-xy centres (merged pairs split by k-means)."""
    P = world_map(depth_mm, K, E)
    m = band_mask(P)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < 30:
            continue
        q = P[lab == i][:, :2]
        q = q[np.isfinite(q).all(1)]
        if len(q) < 20:
            continue
        half = np.ptp(q, axis=0).max() / 2
        if half < 0.022:           # fragment (cube edge, finger tip)
            continue
        if half > 1.2 * DISC_R:    # two overlapping discs
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
            _, _, cc = cv2.kmeans(q.astype(np.float32), 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
            out.extend([np.asarray(c, float) for c in cc])
        else:
            out.append(q.mean(0))
    return np.array(out, float).reshape(-1, 2)


def slots_from(depth_mm, K, E):
    return detections(depth_mm, K, E)


def pair_support(dets, slots, off_thr=0.04, sym_tol=0.03):
    """For one frame: candidate (error, a, b, i, j): off-slot detections i, j symmetric about the midpoint of slots a, b."""
    if len(dets) < 2:
        return []
    ds = np.linalg.norm(dets[:, None, :] - slots[None, :, :], axis=2).min(1)
    oi = np.where(ds > off_thr)[0]
    if len(oi) < 2:
        return []
    off = dets[oi]
    N = len(slots)
    cands = []
    for a in range(N):
        for b in range(a + 1, N):
            m = (slots[a] + slots[b]) / 2
            h = np.linalg.norm(slots[a] - slots[b]) / 2
            r = np.linalg.norm(off - m, axis=1)
            for i in range(len(off)):
                for j in range(i + 1, len(off)):
                    e = float(np.linalg.norm(off[i] + off[j] - 2 * m))
                    if e < sym_tol and r[i] > 0.5 * h and r[j] > 0.5 * h:
                        cands.append((e, a, b, int(oi[i]), int(oi[j])))
    return cands


def frame_pairs(dets, slots):
    """Greedy (by symmetry error) slot- and detection-disjoint pairs for one frame -> list of (a, b, err)."""
    used_s, used_d, out = set(), set(), []
    for e, a, b, i, j in sorted(pair_support(dets, slots)):
        if a in used_s or b in used_s or i in used_d or j in used_d:
            continue
        used_s |= {a, b}; used_d |= {i, j}
        out.append((a, b, e))
    return out


def find_swaps(det_list, times, slots, max_gap=30, min_frames=2, margin=5):
    """det_list: per sampled frame detections; times: original frame index of each sample.
    Returns list of (t_mid, a, b, n_support) swap events sorted in time."""
    chosen = []
    occupied = []          # per frame: set of slots with an on-slot detection
    for f, dets in enumerate(det_list):
        for a, b, e in frame_pairs(dets, slots):
            chosen.append((f, a, b))
        if len(dets):
            D = np.linalg.norm(slots[:, None, :] - dets[None, :, :], axis=2)
            occupied.append(set(np.where(D.min(1) < 0.02)[0].tolist()))
        else:
            occupied.append(set())
    # group consecutive supports of the same pair into one swap; a frame in between where both slots are
    # occupied (discs back home) separates two swaps of the same pair
    swaps = []
    by_pair = {}
    for f, a, b in chosen:
        by_pair.setdefault((a, b), []).append(f)
    for (a, b), fs in by_pair.items():
        fs = sorted(fs)
        grp = [fs[0]]
        for f in fs[1:]:
            back = any({a, b} <= occupied[g] for g in range(grp[-1] + 1, f))
            if f - grp[-1] <= max_gap and not back:
                grp.append(f)
            else:
                swaps.append((grp, a, b)); grp = [f]
        swaps.append((grp, a, b))
    cand = [(min(g), max(g), a, b, len(g)) for g, a, b in swaps if len(g) >= min_frames]

    def settled_between(c1, c2):
        """A frame strictly between the two instances where the earlier instance's slots are both occupied."""
        first, second = (c1, c2) if c1[1] <= c2[0] else (c2, c1)
        return any({first[2], first[3]} <= occupied[g] for g in range(first[1] + 1, second[0]))

    # conflict: instances sharing a slot, close in time (<= margin samples apart or overlapping) and with no settled
    # frame between them -> keep the better supported one (removes wrong pairings at the start of multi-pair moves)
    acc = []
    for c in sorted(cand, key=lambda c: -c[4]):
        lo, hi, a, b, n = c
        clash = False
        for c2 in acc:
            lo2, hi2, a2, b2, _ = c2
            if not ({a, b} & {a2, b2}):
                continue
            overlap = not (hi + margin < lo2 or hi2 + margin < lo)
            if overlap and not settled_between(c, c2):
                clash = True
                break
        if not clash:
            acc.append(c)
    return sorted([((times[lo] + times[hi]) / 2.0, a, b, n) for lo, hi, a, b, n in acc])


def propagate(slot, t0, swaps):
    """Slot index of the disc that was at `slot` at time t0, after all swaps later than t0."""
    s = slot
    for t, a, b, n in swaps:
        if t <= t0:
            continue
        if s == a:
            s = b
        elif s == b:
            s = a
    return s
