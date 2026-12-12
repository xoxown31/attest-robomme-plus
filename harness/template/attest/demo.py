"""Helpers for this task's released demonstrations (demos/demo<k>.npz, k = 0..N-1; each is one successful episode).

Keys of a demo npz (T = number of recorded steps; the conditioning-video phase comes first):
  goal, difficulty                      the episode's task sentence and level (easy / medium / hard / method name)
  is_video        (T,) bool             True = conditioning-video phase (what start() receives), False = execution
  front_rgb, wrist_rgb (T,256,256,3) uint8;  front_depth_mm, wrist_depth_mm (T,256,256) int16 (0 = invalid)
  front_extrinsic, wrist_extrinsic (T,3,4) world->camera [R|t] (OpenCV);  front_intrinsic, wrist_intrinsic (3,3)
  joint_state (T,7) rad;  gripper_state (T,2) finger widths m;  eef_state (T,6) measured TCP [x,y,z,roll,pitch,yaw]
  eef_action (T,7)  the commanded ee_pose target [x,y,z,roll,pitch,yaw,gripper] at step t (gripper -1 closed, +1 open);
                    observation t+1 follows action t. This is exactly the action format your act() returns.
  joint_action (T,8) the same command as a joint target (for reference only)
The robot's return to its home pose between the video and the execution is not recorded.

python tools/demo.py info                 -> per demo: goal, level, lengths, gripper events
python tools/demo.py montage <k> [n]      -> notes/demo<k>_montage.png (n frames from video and execution)
"""
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent.parent
DEMOS = WS / "demos"


def n_demos():
    return len(sorted(DEMOS.glob("demo*.npz")))


def load(k):
    d = np.load(DEMOS / f"demo{k}.npz", allow_pickle=False)
    return {key: d[key] for key in d.files}


def frame(d, t):
    """One step of a demo in the exact dict format act() receives (same keys as at deployment)."""
    f = {k: d[k][t] for k in ("front_rgb", "wrist_rgb", "front_depth_mm", "wrist_depth_mm", "front_extrinsic", "wrist_extrinsic",
                              "joint_state", "gripper_state", "eef_state")}
    f["front_intrinsic"], f["wrist_intrinsic"] = d["front_intrinsic"], d["wrist_intrinsic"]
    return f


def video(d):
    """The dict start() receives: the conditioning-video frames stacked, plus the first execution frame as the last entry."""
    iv = np.where(d["is_video"])[0]; first_exec = int(np.where(~d["is_video"])[0][0])
    idx = np.concatenate([iv, [first_exec]])
    v = {k: d[k][idx] for k in ("front_rgb", "wrist_rgb", "front_depth_mm", "wrist_depth_mm", "front_extrinsic", "wrist_extrinsic",
                                "joint_state", "gripper_state", "eef_state")}
    v["front_intrinsic"], v["wrist_intrinsic"] = d["front_intrinsic"], d["wrist_intrinsic"]
    return v


def gripper_events(d, part=None):
    """Steps where the commanded gripper changes sign (close = -1, open = +1)."""
    g = np.sign(d["eef_action"][:, 6]); idx = np.arange(len(g))
    if part is not None:
        sel = d["is_video"] if part == "video" else ~d["is_video"]; g, idx = g[sel], idx[sel]
    ch = np.where(np.diff(g) != 0)[0] + 1
    return [(int(idx[i]), "close" if g[i] < 0 else "open") for i in ch]


def project(points_w, K, E):
    """World points (N,3) -> pixel (u, v) (N,2) and depth (N,) for camera K (3x3), E world->camera (3x4)."""
    P = np.asarray(points_w, float) @ np.asarray(E, float)[:3, :3].T + np.asarray(E, float)[:3, 3]
    uv = P[:, :2] / P[:, 2:3] * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
    return uv, P[:, 2]


def backproject(u, v, depth_mm, K, E):
    """Pixel (u, v) + depth image (mm) -> world point (3,), or None if depth is invalid."""
    z = float(depth_mm[int(v), int(u)]) / 1000.0
    if z <= 0:
        return None
    pc = np.array([(u + 0.5 - K[0][2]) / K[0][0] * z, (v + 0.5 - K[1][2]) / K[1][1] * z, z])
    R, t = np.asarray(E, float)[:3, :3], np.asarray(E, float)[:3, 3]
    return (pc - t) @ R


def montage(k, n=8, out=None):
    from PIL import Image, ImageDraw
    d = load(k); rows = []
    for part in ("video", "exec"):
        idx = np.where(d["is_video"] if part == "video" else ~d["is_video"])[0]
        if len(idx) == 0:
            continue
        pick = idx[np.linspace(0, len(idx) - 1, n).astype(int)]
        row = Image.new("RGB", (n * 256, 276), "white")
        for i, t in enumerate(pick):
            row.paste(Image.fromarray(d["front_rgb"][t]), (i * 256, 20)); ImageDraw.Draw(row).text((i * 256 + 4, 4), f"{part} t={t}", fill="black")
        rows.append(row)
    W = Image.new("RGB", (n * 256, 276 * len(rows)), "white")
    for i, r in enumerate(rows):
        W.paste(r, (0, i * 276))
    out = out or WS / "notes" / f"demo{k}_montage.png"; Path(out).parent.mkdir(exist_ok=True); W.save(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "montage":
        print(montage(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8))
    else:
        for k in range(n_demos()):
            d = load(k)
            print(f"demo{k}: level={d['difficulty']} steps={len(d['is_video'])} video={int(d['is_video'].sum())} goal={d['goal']}")
            print("   gripper events (step, cmd):", gripper_events(d)[:40])
