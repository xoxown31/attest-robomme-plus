"""Video analysis for VideoPlaceOrder: gripper events, cube identity chain, target slot tracking -> goal target xy."""
import re
import numpy as np
import vpo_swap as VS
import vpo_cube as VC

ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "ninth": 9, "tenth": 10, "last": -1, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7,
       "8th": 8, "9th": 9, "10th": 10, "once": 1, "twice": 2}
COLOURS = list(VC.HUES.keys()) + ["white", "grey", "gray", "black", "silver"]


def parse_goal(goal):
    g = goal.lower()
    colour = None
    m = re.search(r"\b(" + "|".join(COLOURS) + r")\b\s+(cube|block|box|object)", g)
    if m:
        colour = m.group(1)
    else:
        for c in COLOURS:
            if re.search(r"\b" + c + r"\b", g):
                colour = c
                break
    # all ordinal mentions with positions; prefer one adjacent to target/time/place words, else the last one
    found = []
    for w, v in ORD.items():
        for m in re.finditer(r"\b" + w + r"\b", g):
            found.append((m.start(), m.end(), v))
    for m in re.finditer(r"\b(\d+)\s*(st|nd|rd|th)?\b", g):
        found.append((m.start(), m.end(), int(m.group(1))))
    n = None
    if found:
        near = [f for f in found if re.match(r"\s*(-\s*)?(target|time|place|placement|position|spot|disc|one|location)",
                                             g[f[1]:]) or re.search(r"(target|time|placed|place|visited)\s*$", g[:f[0]])]
        n = (near[-1] if near else sorted(found)[-1])[2]
    return colour, (n if n is not None else 1)


def gripper_events(w, z, xy):
    """From finger widths w (T,), TCP z (T,), xy (T,2): list of (t, 'grasp'|'release', xy).
    Holding a cube: width 0.008-0.032 (measured 0.018); open: > 0.035 (0.040); empty close: < 0.005."""
    hold = (w > 0.008) & (w < 0.032)
    ev = []
    state = "open"
    for t in range(len(w)):
        if state == "open" and hold[t] and z[t] < 0.08:
            # require it to persist (a closing gripper passes through this range on the way to 0)
            nxt = hold[t:t + 3]
            if len(nxt) >= 2 and nxt.all() or (t == len(w) - 1):
                state = "hold"
                ev.append((t, "grasp", xy[t].copy()))
        elif state == "hold" and w[t] > 0.033:
            state = "open"
            tt = t if z[t] <= z[max(0, t - 1)] else max(0, t - 1)   # the lower of the two frames = at the target
            ev.append((tt, "release", xy[tt].copy()))
        elif state == "hold" and w[t] < 0.005:
            state = "open"   # lost the cube
    return ev


class VideoPlan:
    def __init__(self, goal):
        self.colour, self.nth = parse_goal(goal)
        self.info = {"colour": self.colour, "nth": self.nth}

    def analyse(self, video):
        K = np.asarray(video["front_intrinsic"], float)
        T = len(video["front_rgb"])
        dets = [VS.detections(video["front_depth_mm"][i], K, video["front_extrinsic"][i]) for i in range(T)]
        slots = dets[-1]
        times = np.arange(T)
        # coarse sampling (long video squeezed into <=512 frames) leaves few mid-swap frames: accept single-frame
        # support. Frames per sample estimated from TCP motion: full-rate p95 step 0.0125-0.0153 m (demos).
        st = np.linalg.norm(np.diff(np.asarray(video["eef_state"], float)[:, :3], axis=0), axis=1)
        p95 = float(np.percentile(st, 95)) if len(st) else 0.0
        mf = 1 if p95 > 0.09 else 2
        swaps = VS.find_swaps(dets, times, slots, max_gap=12, min_frames=mf, margin=1)
        self.info["p95_step"] = round(p95, 4)
        self.info["min_frames"] = mf
        self.slots, self.swaps = slots, swaps
        # cubes at the first video frame
        c0 = VC.cubes(video["front_rgb"][0], video["front_depth_mm"][0], K, video["front_extrinsic"][0])
        cubes_last = VC.cubes(video["front_rgb"][-1], video["front_depth_mm"][-1], K, video["front_extrinsic"][-1])
        pos = [c["xy"].copy() for c in c0]
        w = np.asarray(video["gripper_state"], float).mean(1)
        eef = np.asarray(video["eef_state"], float)
        ev = gripper_events(w, eef[:, 2], eef[:, :2])
        held = None
        releases = {i: [] for i in range(len(pos))}
        for t, kind, xy in ev:
            if kind == "grasp":
                if pos:
                    dd = [np.linalg.norm(p - xy) for p in pos]
                    j = int(np.argmin(dd))
                    held = j if dd[j] < 0.06 else None
                else:
                    held = None
            elif kind == "release" and held is not None:
                pos[held] = xy.copy()
                releases[held].append((t, xy.copy()))
                held = None
        # goal cube by colour (first frame appearance)
        goal_cube = None
        if c0:
            if self.colour is not None:
                moved = [i for i in releases if releases[i]] or list(range(len(c0)))   # prefer cubes the video moved
                sc = [VC.colour_score(c0[i]["rgb"], self.colour) for i in moved]
                goal_cube = moved[int(np.argmin(sc))]
            else:
                moved = [i for i in releases if releases[i]]
                goal_cube = moved[0] if moved else 0
        self.info.update({"n_frames": T, "n_slots": len(slots), "n_swaps": len(swaps), "n_events": len(ev),
                          "n_cubes": len(c0), "goal_cube": goal_cube})
        # releases of the goal cube that landed on a target slot (returns to the cube's home are not targets)
        on_slot = []
        if goal_cube is not None and len(slots):
            for t, xy in releases[goal_cube]:
                ds = np.linalg.norm(slots - xy, axis=1)
                s = int(ds.argmin())
                if ds[s] < 0.05:
                    on_slot.append((t, s))
        self.on_slot = on_slot
        target = None
        if on_slot and len(slots):
            n = self.nth
            idx = len(on_slot) - 1 if n == -1 or n > len(on_slot) else n - 1
            t, s = on_slot[idx]
            f = VS.propagate(s, t, swaps)
            target = slots[f].copy()
            self.info.update({"release_t": int(t), "slot_at_release": s, "final_slot": int(f)})
        elif len(slots):
            target = slots[0].copy()
            self.info["fallback_target"] = True
        self.target = target
        # goal cube position now: nearest last-frame cube to the chain position
        self.cube_xy = pos[goal_cube].copy() if goal_cube is not None else None
        if cubes_last and self.cube_xy is not None:
            dd = [np.linalg.norm(c["xy"] - self.cube_xy) for c in cubes_last]
            j = int(np.argmin(dd))
            if dd[j] < 0.08:
                self.cube_xy = cubes_last[j]["xy"].copy()
                self.cube_yaw = cubes_last[j]["yaw"]
                self.cube_top = cubes_last[j]["top"]
        self.info["n_on_slot"] = len(on_slot)
        return self
