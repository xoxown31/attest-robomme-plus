"""VideoUnmaskSwap controller: remember which container hides which cube from the conditioning video, keep tracking
the containers while they keep shuffling after the video, then pick them up in the order of the task sentence.

Numbers come from the demonstrations (TOOLS.md / NOTES.md)."""
import time
import numpy as np
import cv2

import memory
import perception as pc

# measured from demos (eef_state at grasp events, eef_action step sizes)
Z_HOVER = 0.20          # expert hover / lift height
Z_GRASP = 0.063         # TCP z at close (0.060-0.065 over 11 grasps); default if the top height cannot be measured
GRASP_BELOW_TOP = 0.0096  # measured container top (p95 z, 0.0725-0.0728) minus expert grasp TCP z, mean of 11 grasps
RELEASE_ABOVE_GRASP = 0.005
Z_RETREAT = 0.15        # expert height after release
GRASP_OFF = np.array([-0.006, -0.0004])  # grasp point minus lid-rectangle centre (11 grasps, sd 0.3/1.0 mm)
STEP_POS = 0.012        # m per control step (expert p99 0.013-0.015)
STEP_YAW = 0.03         # rad per step (expert max 0.015-0.039)
CLOSE_STEPS = 10        # expert: width reaches 0.018 within ~6 steps
OPEN_STEPS = 10
HELD_WIDTH = (0.008, 0.035)
STILL_STEPS = 20       # all tracks still for 1 s before acting (demo shuffle never pauses; ends at exec step ~60)  # finger width while holding a container lid (expert 0.018)


def wrap_q(a):
    return ((a + np.pi / 4) % (np.pi / 2)) - np.pi / 4


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = str(task_goal)
        self.goal = memory.parse_goal(self.task_goal)
        self.mem = memory.ShellMemory()
        self.phase = "wait"
        self.k = 0
        self.dbg = {}
        self.plan = []
        self.cur = None
        self.sub = None
        self.sub_t = 0
        self.retries = 0
        self.target_pose = None
        self.cmd = None
        self.grip = 1.0

    # ------------------------------------------------------------------ video
    def start(self, video: dict) -> None:
        t0 = time.time()
        self.home = np.asarray(video["eef_state"][-1], float)
        self.cmd = self.home.copy()
        try:
            self.mem.start(video)
        except Exception as e:  # keep going with no memory
            self.dbg["start_err"] = repr(e)[:200]
        self.dbg.update({"video_info": self.mem.info, "start_s": round(time.time() - t0, 2)})

    # ------------------------------------------------------------------ planning
    def make_plan(self):
        tr = self.mem.tr
        cubes = self.mem.cubes
        n = 0 if tr is None else len(tr.c)
        cand = list(dict.fromkeys(list(memory.COLOR_PROTOS.keys()) + [c for c, _ in self.goal]))
        names, dists = [], []
        for c in cubes:
            if c.get("rgb") is None:
                names.append(None); dists.append(9.0)
            else:
                nm, dd = memory.classify(c["rgb"], cand); names.append(nm); dists.append(dd)
        used, plan = set(), []
        for color, all_flag in self.goal:
            idx = [i for i in range(n) if names[i] == color and i not in used]
            if not idx:
                # fallback: a near match (< 0.3; own-colour distances on demos <= 0.167 incl. appearance variants),
                # else a container whose cube was never seen (the hidden cube is likely the missing colour),
                # else the closest colour
                sc = []
                for i in range(n):
                    if i in used:
                        continue
                    if cubes[i].get("rgb") is None:
                        sc.append((0.3, i))
                    else:
                        sc.append((memory.classify(cubes[i]["rgb"], [color])[1], i))
                idx = [min(sc)[1]] if sc else []
                self.dbg.setdefault("fallback", []).append([color, list(idx)])
            elif not all_flag and len(idx) > 1:
                idx = [min(idx, key=lambda i: memory.classify(cubes[i]["rgb"], [color])[1])]
            # several containers for one phrase ("all containers hiding green cubes"): nearest-first from the last one
            pos = tr.c[plan[-1]] if plan else self.home[:2]
            while idx:
                j = min(idx, key=lambda i: np.linalg.norm(tr.c[i] - pos))
                idx.remove(j); used.add(j); plan.append(j); pos = tr.c[j]
        self.plan = plan
        self.dbg["names"] = names
        self.dbg["plan"] = plan

    # ------------------------------------------------------------------ measurement of one container
    def measure(self, frame, i, radius=0.035):
        """Lid centre + yaw of container i near its tracked position, from fused top points (z > 0.06)."""
        P = pc.top_points(lambda k: frame[k], cams=("front", "wrist"))
        P = P[P[:, 2] > 0.06] if len(P) else P
        c = self.mem.tr.c[i]
        if len(P) == 0:
            return None
        Q = pc.occupancy_points(P, res=0.0025)
        sel = np.linalg.norm(Q - c, axis=1) < radius
        if sel.sum() < 30:
            return None
        # recentre once and reselect (avoid neighbours' points)
        c2 = Q[sel].mean(0)
        sel = np.linalg.norm(Q - c2, axis=1) < radius
        q = (Q[sel] * 1000).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(q)
        near = np.linalg.norm(P[:, :2] - c2, axis=1) < 0.025
        top = float(np.percentile(P[near, 2], 95)) if near.sum() >= 20 else None
        return np.array([cx, cy]) / 1000.0, wrap_q(np.deg2rad(ang)), int(sel.sum()), (w, h), top

    # ------------------------------------------------------------------ motion helper
    def move_to(self, target, grip):
        """Step the command toward target (x,y,z,yaw); returns True when reached."""
        cur = self.cmd
        d = target[:3] - cur[:3]
        dist = np.linalg.norm(d)
        new = cur.copy()
        new[:3] = cur[:3] + (d if dist <= STEP_POS else d / dist * STEP_POS)
        dy = (target[3] - cur[5])
        new[5] = cur[5] + np.clip(dy, -STEP_YAW, STEP_YAW)
        new[3], new[4] = self.home[3], self.home[4]
        self.cmd = new
        self.grip = grip
        return dist <= 1e-4 + STEP_POS * 0.01 and abs(dy) < 1e-3

    def out(self):
        return [float(v) for v in self.cmd[:6]] + [float(self.grip)]

    # ------------------------------------------------------------------ control
    def act(self, frame: dict):
        self.k += 1
        try:
            return self._act(frame)
        except Exception as e:
            self.dbg["err"] = repr(e)[:200]
            return self.out()

    def _act(self, frame):
        if self.phase == "wait":
            self.mem.update(frame)
            if (self.mem.still >= STILL_STEPS and self.k >= 15) or self.k >= 220:
                self.make_plan()
                self.phase = "pick"
                self.pi = 0
                self.start_pick(frame)
            return self.out()
        if self.phase == "pick":
            return self.pick_step(frame)
        # done: hold
        return self.out()

    def start_pick(self, frame):
        if self.pi >= len(self.plan):
            self.phase = "done"
            return
        self.cur = self.plan[self.pi]
        self.z_grasp = Z_GRASP
        self.sub = "approach"
        self.sub_t = 0
        m = self.measure(frame, self.cur)
        self.set_target(m)

    def set_target(self, m):
        if m is not None:
            ctr, yaw, npts, wh, top = m
            self.mem.tr.c[self.cur] = ctr
            if top is not None:
                self.z_grasp = float(np.clip(top - GRASP_BELOW_TOP, 0.02, 0.15))
            self.grasp_xy = ctr + GRASP_OFF
            self.grasp_yaw = self.choose_yaw(ctr, yaw)
        else:
            self.grasp_xy = self.mem.tr.c[self.cur] + GRASP_OFF
            self.grasp_yaw = getattr(self, "grasp_yaw", 0.0) if False else 0.0
        self.dbg["zg"] = round(float(self.z_grasp), 4)
        self.dbg["target"] = [int(self.cur), [round(float(v), 4) for v in self.grasp_xy], round(float(self.grasp_yaw), 3),
                              None if m is None else int(m[2])]

    def choose_yaw(self, ctr, yaw):
        """Lid is square: yaw and yaw +- pi/2 are equivalent grasps. Fingers close along (sin yaw, -cos yaw)
        (wrist-camera x axis, checked on demo frames). Switch only if an open finger would land near another
        container (demo layouts: >= 52 mm clearance either way, so the switch never fires there)."""
        others = np.delete(self.mem.tr.c, self.cur, 0)
        if len(others) == 0:
            return yaw
        def clear(y):
            ax = np.array([np.sin(y), -np.cos(y)])
            f = np.array([ctr + 0.045 * ax, ctr - 0.045 * ax])
            return float(np.linalg.norm(f[:, None] - others[None], axis=2).min())
        alt = yaw - np.pi / 2 if yaw > 0 else yaw + np.pi / 2
        c0, c1 = clear(yaw), clear(alt)
        self.dbg["clear"] = [round(c0, 3), round(c1, 3)]
        return alt if (c0 < 0.035 and c1 > c0 + 0.005) else yaw

    def pick_step(self, frame):
        self.sub_t += 1
        gx, gy = self.grasp_xy
        last = self.pi == len(self.plan) - 1
        if self.sub == "approach":
            # rise first if low, then travel at hover height
            if self.cmd[2] < Z_HOVER - 0.03 and np.linalg.norm(self.cmd[:2] - self.grasp_xy) > 0.01:
                self.move_to(np.array([self.cmd[0], self.cmd[1], Z_HOVER, self.cmd[5]]), 1.0)
            elif self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), 1.0):
                self.sub, self.sub_t = "remeasure", 0
        elif self.sub == "remeasure":
            self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), 1.0)
            if self.sub_t >= 4:
                m = self.measure(frame, self.cur)
                if m is not None and np.linalg.norm(m[0] + GRASP_OFF - self.grasp_xy) < 0.03:
                    self.set_target(m)
                self.sub, self.sub_t = "align", 0
        elif self.sub == "align":
            if self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), 1.0) or self.sub_t > 30:
                self.sub, self.sub_t = "descend", 0
        elif self.sub == "descend":
            if self.move_to(np.array([gx, gy, self.z_grasp, self.grasp_yaw]), 1.0) and self.sub_t > 3:
                self.sub, self.sub_t = "settle", 0
        elif self.sub == "settle":
            self.move_to(np.array([gx, gy, self.z_grasp, self.grasp_yaw]), 1.0)
            e = np.asarray(frame["eef_state"], float)
            if (self.sub_t >= 3 and abs(e[2] - self.z_grasp) < 0.004 and np.linalg.norm(e[:2] - self.grasp_xy) < 0.004) or self.sub_t >= 15:
                self.sub, self.sub_t = "close", 0
        elif self.sub == "close":
            self.move_to(np.array([gx, gy, self.z_grasp, self.grasp_yaw]), -1.0)
            if self.sub_t >= CLOSE_STEPS:
                self.sub, self.sub_t = "lift", 0
        elif self.sub == "lift":
            done = self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), -1.0)
            if done and self.sub_t > 3:
                w = float(np.mean(frame["gripper_state"]))
                self.dbg["held_w"] = round(w, 4)
                if not (HELD_WIDTH[0] <= w <= HELD_WIDTH[1]) and self.retries < 2:
                    self.retries += 1
                    self.sub, self.sub_t = "regrasp_open", 0
                else:
                    self.sub, self.sub_t = ("hold" if last else "hold_up"), 0
        elif self.sub == "regrasp_open":
            self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), 1.0)
            if self.sub_t >= OPEN_STEPS:
                m = self.measure(frame, self.cur, radius=0.04)
                self.set_target(m)
                self.sub, self.sub_t = "align", 0
        elif self.sub == "hold_up":
            self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), -1.0)
            if self.sub_t >= 5:
                self.sub, self.sub_t = "lower", 0
        elif self.sub == "lower":
            if self.move_to(np.array([gx, gy, self.z_grasp + RELEASE_ABOVE_GRASP, self.grasp_yaw]), -1.0) and self.sub_t > 3:
                self.sub, self.sub_t = "release", 0
        elif self.sub == "release":
            self.move_to(np.array([gx, gy, self.z_grasp + RELEASE_ABOVE_GRASP, self.grasp_yaw]), 1.0)
            if self.sub_t >= OPEN_STEPS:
                self.sub, self.sub_t = "retreat", 0
        elif self.sub == "retreat":
            if self.move_to(np.array([gx, gy, Z_RETREAT, self.grasp_yaw]), 1.0):
                self.pi += 1
                self.retries = 0
                self.start_pick(frame)
        elif self.sub == "hold":
            self.move_to(np.array([gx, gy, Z_HOVER, self.grasp_yaw]), -1.0)
        return self.out()

    def debug_state(self) -> dict:
        d = dict(self.dbg)
        d.update({"phase": self.phase, "sub": self.sub, "k": self.k, "pi": getattr(self, "pi", None),
                  "still": int(self.mem.still)})
        return d
