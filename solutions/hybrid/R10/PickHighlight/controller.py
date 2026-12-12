"""PickHighlight controller: remember highlighted cubes, track them through shuffles, press button, pick each, press button.
See NOTES.md for the evidence behind each part."""
import numpy as np

from percep import Perceiver, wrist_cubes

PI = np.pi
HOVER_Z = 0.15        # demo hover height over cubes / button (0.149-0.154)
GRASP_Z = 0.019       # demo grasp command z (0.018-0.022)
PLACE_Z = 0.016       # demo release command z (0.011-0.019)
VMAX = 0.015          # m per step (demo peak ~0.017)
WMAX = 0.06           # rad per step for yaw


def wrap(a):
    return (a + PI) % (2 * PI) - PI


class Controller:
    def __init__(self, task_goal: str):
        self.task_goal = task_goal

    # ------------------------------------------------------------------ setup
    def start(self, video: dict) -> None:
        n = len(video["eef_state"])
        def fr(i):
            f = {k: video[k][i] for k in ("front_rgb", "wrist_rgb", "front_depth_mm", "wrist_depth_mm",
                                          "front_extrinsic", "wrist_extrinsic", "joint_state", "gripper_state", "eef_state")}
            f["front_intrinsic"] = video["front_intrinsic"]; f["wrist_intrinsic"] = video["wrist_intrinsic"]
            return f
        self.P = Perceiver(fr(0))
        for i in range(1, n):
            self.P.update(fr(i), eef=np.asarray(video["eef_state"][i]))
        e = np.asarray(video["eef_state"][-1], float)
        self.home = e.copy()
        self.cmd = np.r_[e[:3], PI, 0.0, 0.0]
        self.grip = 1.0
        self.frame = fr(n - 1)
        self.step = 0
        self.held = None
        self.done = set()
        self.phase = "init"
        self.info = {}
        self.button_xy = None if self.P.button is None else self.P.button[:2].copy()
        self.button_top = 0.033 if self.P.button is None else float(self.P.button[2])
        self.static_count = 0
        self.gen = self._script()

    # ------------------------------------------------------------------ step
    def act(self, frame: dict):
        self.frame = frame
        self.step = int(frame.get("control_step", self.step + 1))
        eef = np.asarray(frame["eef_state"], float)
        self.eef = eef
        try:
            self.P.update(frame, eef=eef, frozen=() if self.held is None else (self.held,))
            if self.P.last_motion > 0.002:
                self.static_count = 0
            else:
                self.static_count += 1
        except Exception as ex:  # perception failure: keep acting
            self.info["perr"] = repr(ex)[:80]
        try:
            a = next(self.gen)
        except StopIteration:
            a = None
        if a is None:
            a = np.r_[self.cmd, self.grip]
        return [float(x) for x in a]

    def debug_state(self) -> dict:
        d = {"phase": self.phase, "held": self.held, "done": sorted(int(i) for i in self.done)}
        try:
            d["hl"] = [int(i) for i in np.where(self.P.highlighted())[0]]
            d["hlscore"] = [round(float(x), 3) for x in self.P.hl]
            d["miss"] = [int(x) for x in self.P.trk.miss]
        except Exception:
            pass
        d.update(self.info)
        return d

    # ------------------------------------------------------------------ motion primitives
    def _out(self):
        return np.r_[self.cmd, self.grip]

    def move(self, target, yaw=None, tol=0.006, max_steps=200, vmax=VMAX, settle=25):
        """Move the commanded pose toward target xyz (and yaw) in bounded steps; return when the measured TCP
        is within tol of the target, or `settle` steps after the command has arrived."""
        target = np.asarray(target, float)
        yaw = self.cmd[5] if yaw is None else yaw
        arrived = 0
        for k in range(max_steps):
            d = target - self.cmd[:3]; dist = np.linalg.norm(d)
            if dist > vmax:
                d = d / dist * vmax
            self.cmd[:3] = self.cmd[:3] + d
            dy = wrap(yaw - self.cmd[5]); self.cmd[5] = wrap(self.cmd[5] + np.clip(dy, -WMAX, WMAX))
            yield self._out()
            if np.linalg.norm(self.cmd[:3] - target) < 1e-6 and abs(wrap(yaw - self.cmd[5])) < 1e-6:
                arrived += 1
                if np.linalg.norm(self.eef[:3] - target) < tol or arrived >= settle:
                    return

    def hold(self, n):
        for _ in range(n):
            yield self._out()

    def set_grip(self, g, n=8):
        self.grip = g
        prev = None
        for k in range(30):
            yield self._out()
            w = float(np.sum(self.frame["gripper_state"]))
            if k >= n - 1 and prev is not None and abs(w - prev) < 2e-4:
                return
            prev = w

    # ------------------------------------------------------------------ behaviours
    def press_button(self):
        self.phase = "button"
        if self.button_xy is None:
            return
        bx = self.button_xy
        yield from self.move([bx[0], bx[1], HOVER_Z], yaw=0.0)
        # refine with the wrist camera (button cap is lower than cube tops)
        for _ in range(3):
            try:
                c = wrist_cubes(self.frame, self.P.cube_top, zlo=self.button_top - 0.006,
                                zhi=min(self.button_top + 0.004, self.P.cube_top - 0.003), minpx=30)
                c = [x for x in c if np.linalg.norm(x[0] - bx) < 0.04]
                if not c:
                    break
                nb = min(c, key=lambda x: np.linalg.norm(x[0] - bx))[0]
                corr = np.linalg.norm(nb - bx); bx = nb; self.button_xy = nb.copy()
                self.info["btn_corr"] = round(float(corr), 4)
                yield from self.move([bx[0], bx[1], HOVER_Z], yaw=0.0, max_steps=40)
                if corr < 0.003:
                    break
            except Exception:
                break
        yield from self.set_grip(-1.0)
        # descend until contact stops the TCP (demo: command to ~0.004, TCP stops ~0.025)
        zc = self.button_top - 0.03
        last = []
        for k in range(80):
            self.cmd[2] = max(zc, self.cmd[2] - 0.01)
            yield self._out()
            last.append(self.eef[2])
            if self.cmd[2] <= zc + 1e-6 and len(last) > 5 and abs(last[-1] - last[-5]) < 0.001:
                break
        yield from self.hold(4)
        yield from self.move([bx[0], bx[1], HOVER_Z], max_steps=60)

    def settle(self, need=25, max_wait=120):
        """Wait (out of the way) until cubes have been still for `need` steps."""
        self.phase = "settle"
        for _ in range(max_wait):
            if self.static_count >= need:
                return
            yield self._out()

    def targets(self):
        hl = np.where(self.P.highlighted())[0]
        return [int(i) for i in hl if int(i) not in self.done]

    def pick(self, i):
        P = self.P
        self.phase = f"pick{i}"
        xy = P.trk.p[i].copy(); yaw = float(P.yaw[i])
        # grasp / release heights scale with the measured cube height (demo: top 0.0405 -> grasp 0.019, release 0.020)
        grasp_z = float(np.clip(P.cube_top / 2 - 0.001, 0.008, 0.05))
        place_z = float(np.clip(P.cube_top / 2, 0.008, 0.05))
        yield from self.move([xy[0], xy[1], HOVER_Z], yaw=self.cmd[5])
        # refine with the wrist camera; the track also keeps updating from the front camera.
        # Do not descend while cubes are being shuffled: wait at hover until the scene is still again.
        for it in range(6):
            for _ in range(60):
                if self.static_count >= 3:
                    break
                yield self._out()
            xy = P.trk.p[i].copy()
            try:
                c = wrist_cubes(self.frame, P.cube_top)
                c = [x for x in c if np.linalg.norm(x[0] - xy) < 0.035]
            except Exception:
                c = []
            if c:
                best = min(c, key=lambda x: np.linalg.norm(x[0] - xy))
                xy = best[0]; yaw = best[1]
                P.trk.p[i] = xy; P.trk.miss[i] = 0
            else:
                yaw = float(P.yaw[i])
            yaw_cmd = yaw  # cube yaw mod pi/2 in [-pi/4, pi/4); demo grasp yaw equals it
            self.info["tgt"] = [round(float(xy[0]), 3), round(float(xy[1]), 3), round(yaw_cmd, 3), len(c)]
            corr = np.linalg.norm(self.cmd[:2] - xy)
            yield from self.move([xy[0], xy[1], HOVER_Z], yaw=yaw_cmd, max_steps=40)
            if corr < 0.003 and abs(wrap(self.cmd[5] - yaw_cmd)) < 0.02:
                break
        if self.grip < 0:
            yield from self.set_grip(1.0)
        # descend
        self.phase = f"descend{i}"
        yield from self.move([xy[0], xy[1], grasp_z], yaw=yaw_cmd, max_steps=80, vmax=0.012)
        yield from self.set_grip(-1.0)
        w = float(np.mean(self.frame["gripper_state"]))
        self.info["grip_w"] = round(w, 4)
        ok = w > 0.004
        if ok:
            self.held = i
        self.phase = f"lift{i}"
        yield from self.move([xy[0], xy[1], HOVER_Z], max_steps=60)
        yield from self.hold(3)
        w2 = float(np.mean(self.frame["gripper_state"]))
        ok = ok and w2 > 0.004
        self.phase = f"place{i}"
        yield from self.move([xy[0], xy[1], place_z], max_steps=60, vmax=0.012)
        yield from self.set_grip(1.0)
        if self.held is not None:
            P.trk.p[i] = self.eef[:2].copy(); P.trk.miss[i] = 0; P.trk.v[i] = 0
        self.held = None
        yield from self.move([xy[0], xy[1], HOVER_Z], max_steps=60)
        return ok

    def _script(self):
        self.phase = "observe"
        # 1) stay at home (no occlusion) while the highlight is shown and the first shuffle runs
        for _ in range(250):
            if self.P.highlighted().any() and not self.P.static and self.static_count >= 15:
                break
            if not self.P.highlighted().any() and self.step > 120:
                break
            yield self._out()
        # 2) press the button
        yield from self.press_button()
        # 2b) no highlight seen before the press: go back out of view and watch again after the press
        if not self.P.highlighted().any():
            self.phase = "rewatch"
            yield from self.move(self.home[:3], yaw=0.0, max_steps=80)
            self.P.reset_reference(self.frame)
            for _ in range(300):
                if self.P.highlighted().any() and (not self.P.static) and self.static_count >= 15:
                    break
                if self.P.highlighted().any() and self.P.static and self.static_count >= 120:
                    break
                yield self._out()
        # 3) pick every highlighted cube once
        fails = {}
        for _ in range(30):
            tg = self.targets()
            if not tg:
                break
            cur = self.eef[:2]
            # prefer targets currently seen (fresh position) over ones hidden behind the arm
            fresh = [j for j in tg if self.P.trk.miss[j] <= 2]
            i = min(fresh or tg, key=lambda j: np.linalg.norm(self.P.trk.p[j] - cur))
            ok = yield from self.pick(i)
            if ok:
                self.done.add(i)
            else:
                fails[i] = fails.get(i, 0) + 1
                if fails[i] >= 3:
                    self.done.add(i)
        # 4) press the button to stop
        yield from self.press_button()
        self.phase = "finished"
        while True:
            yield self._out()
