"""s14 (2026-12-12): host side of the controller sandbox (copy of memlayer_client.py adapted to act()).
Spawns runtime_s14/runner_ctrl.py under bwrap with only: observations (stdin), the frozen code dir (read-only,
including assets/), the runtime, a Python env, the vision socket. No network, repo, simulator or other files."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ML = Path("<ROOT>/memlayer")
RT = ML / "runtime_s14"
sys.path.insert(0, str(RT))
from protocol import read_msg, write_msg  # noqa: E402

PYROOT = Path.home() / ".local/share/uv/python"
EPISODE_BUDGET_S = float(os.environ.get("S14_CTRL_BUDGET_S", "900"))  # controller compute per episode
FRAME_KEYS = ("front_rgb", "wrist_rgb", "front_depth_mm", "wrist_depth_mm", "front_extrinsic", "wrist_extrinsic",
              "joint_state", "gripper_state", "eef_state")
SAFE = None  # set per episode: hold-still action when the controller fails


def bwrap_cmd(code_dir, vision_sock, cores=None):
    c = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
         "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
         "--setenv", "OMP_NUM_THREADS", "4", "--setenv", "OPENBLAS_NUM_THREADS", "4", "--setenv", "VISION_SOCK", "/sock/vision.sock",
         "--setenv", "VISION_TIMEOUT", os.environ.get("MEMLAYER_VISION_TIMEOUT", "0"),
         "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
         "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
         "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
         "--ro-bind", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
         "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/work",
         "--ro-bind", str(PYROOT), str(PYROOT), "--ro-bind", str(ML / "ml_env"), str(ML / "ml_env"),
         "--ro-bind", str(RT), "/rt", "--ro-bind", str(Path(code_dir).resolve()), "/code", "--chdir", "/work"]
    if vision_sock:
        c += ["--dir", "/sock", "--bind", str(Path(vision_sock).resolve()), "/sock/vision.sock"]
    py = [str(ML / "ml_env/bin/python"), "-I", "/rt/runner_ctrl.py", "/code"]
    return (["taskset", "-c", cores] if cores else []) + ["nice", "-n", "19"] + c + py


def frame_arrays(frames):
    """benchmark_io public frames (list) -> stacked arrays in the controller's format (depth in mm, world->camera 3x4)."""
    out = {k: [] for k in FRAME_KEYS}
    for f in frames:
        for cam in ("front", "wrist"):
            c = f["cameras"][cam]
            out[f"{cam}_rgb"].append(np.asarray(c["rgb"], np.uint8))
            out[f"{cam}_depth_mm"].append(np.round(np.asarray(c["depth_m"], np.float64) * 1000).astype(np.int16))
            out[f"{cam}_extrinsic"].append(np.linalg.inv(np.asarray(c["camera_to_world"], np.float64))[:3].astype(np.float32))
        for k in ("joint_state", "gripper_state", "eef_state"):
            out[k].append(np.asarray(f[k], np.float32).reshape(-1))
    A = {k: np.stack(v) for k, v in out.items()}
    A["front_intrinsic"] = np.asarray(frames[-1]["cameras"]["front"]["intrinsics"], np.float32).reshape(3, 3)
    A["wrist_intrinsic"] = np.asarray(frames[-1]["cameras"]["wrist"]["intrinsics"], np.float32).reshape(3, 3)
    return A


class CtrlClient:
    def __init__(self, code_dir, vision_sock, log_dir=None, cores=None):
        self.code_dir, self.vision_sock, self.cores = code_dir, vision_sock, cores
        self.log_dir = Path(log_dir) if log_dir else None
        self.p = None; self.stderr = None

    def _rpc(self, header, arrays=None):
        if self.aborted:
            return {"ok": False, "error": "aborted (controller compute budget)"}
        t = time.time()
        write_msg(self.p.stdin, header, arrays)
        r, _ = read_msg(self.p.stdout, allow_arrays=False)
        self.compute += time.time() - t
        if r.get("vstats"):
            self.vstats = r["vstats"]
        if not r.get("ok"):
            self.errors.append({"op": header["op"], "t": self.count, "error": r.get("error"), "tb": r.get("tb")})
        if self.compute > EPISODE_BUDGET_S:
            self.aborted = True
        return r

    def start(self, goal, video_frames, ep=0):
        self.close(); self.ep = ep
        self.compute = 0.0; self.errors = []; self.aborted = False; self.count = 0; self.vstats = None; self.n_fallback = 0
        self.stderr = open(self.log_dir / "controller_stderr.log", "w") if self.log_dir else subprocess.DEVNULL
        self.p = subprocess.Popen(bwrap_cmd(self.code_dir, self.vision_sock, self.cores), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.stderr)
        A = frame_arrays(video_frames)
        self.hold = np.concatenate([A["eef_state"][-1][:6], [1.0]]).astype(float)  # fallback: hold current pose, gripper as last command
        r = self._rpc({"op": "start", "task_goal": goal}, A)
        return r

    def act(self, frame, control_step):
        self.count += 1
        A = frame_arrays([frame]); A = {k: (v[0] if k not in ("front_intrinsic", "wrist_intrinsic") else v) for k, v in A.items()}
        A.pop("front_intrinsic"); A.pop("wrist_intrinsic")
        r = self._rpc({"op": "act", "control_step": int(control_step)}, A)
        a = r.get("action") if r.get("ok") else None
        if a is None or len(a) != 7 or not np.all(np.isfinite(a)):
            self.n_fallback += 1
            a = list(self.hold)
        a = np.asarray(a, float); a[6] = float(np.clip(a[6], -1, 1))
        self.hold = a.copy()
        return a

    def trace(self):
        c0 = self.compute; r = self._rpc({"op": "trace"}); self.compute = c0  # dev only, not charged
        return r.get("debug_state") if r.get("ok") else {"trace_error": r.get("error")}

    def end(self):
        out = {"compute_s": round(self.compute, 2), "n_errors": len(self.errors), "errors": self.errors[:5],
               "aborted_budget": self.aborted, "n_fallback_actions": self.n_fallback, "vision_stats": self.vstats}
        self.close()
        return out

    def close(self):
        if self.p is not None:
            try:
                write_msg(self.p.stdin, {"op": "exit"}); self.p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.p.kill()
            self.p = None
        if self.stderr not in (None, subprocess.DEVNULL):
            self.stderr.close(); self.stderr = None
