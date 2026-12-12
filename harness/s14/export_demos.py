"""s14 (2026-12-12): export released RoboMME-Plus demonstrations (H5) for the Hybrid setting, task by task.
Kept (what a real robot demo log contains): RGB-D of both cameras, camera calibration, joint / gripper / measured TCP state,
the commanded ee_pose and joint actions, the video-phase flag, the task sentence and the difficulty level.
Dropped: info/* subgoals and grounding (simulator-derived labels), completion / boundary flags, waypoint_action
(planner keyframes), native actions, choice actions, seed, variant / method name, episode metadata.
python export_demos.py [Task ...]   (waits for each H5 file to finish downloading)"""
import sys, time, json
from pathlib import Path
import numpy as np, h5py
H5 = Path("<ROOT>/plus_data_h5/h5"); OUT = Path("<ROOT>/memlayer/s14/demos")
TASKS = ["BinFill", "PickXtimes", "SwingXtimes", "StopCube", "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmask", "ButtonUnmaskSwap",
         "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube", "InsertPeg", "PatternLock", "RouteStick"]
OBS = {"front_rgb": "obs/front_rgb", "wrist_rgb": "obs/wrist_rgb", "front_depth_mm": "obs/front_depth", "wrist_depth_mm": "obs/wrist_depth",
       "front_extrinsic": "obs/front_camera_extrinsic", "wrist_extrinsic": "obs/wrist_camera_extrinsic", "joint_state": "obs/joint_state",
       "gripper_state": "obs/gripper_state", "eef_state": "obs/eef_state", "eef_action": "action/eef_action", "joint_action": "action/joint_action",
       "is_video": "info/is_video_demo"}
DT = {"front_depth_mm": np.int16, "wrist_depth_mm": np.int16, "front_extrinsic": np.float32, "wrist_extrinsic": np.float32,
      "joint_state": np.float32, "gripper_state": np.float32, "eef_state": np.float32, "eef_action": np.float32, "joint_action": np.float32}


def export(task):
    f = H5 / f"record_dataset_{task}.h5"
    while not f.exists():
        time.sleep(20)
    (OUT / task).mkdir(parents=True, exist_ok=True)
    with h5py.File(f, "r") as h:
        for ek in sorted(h.keys(), key=lambda s: int(s.split("_")[1])):
            e = h[ek]; k = int(ek.split("_")[1]); dst = OUT / task / f"demo{k}.npz"
            if dst.exists():
                continue
            ts = sorted((x for x in e.keys() if x.startswith("timestep_")), key=lambda s: int(s.split("_")[1]))
            arr = {n: [] for n in OBS}
            for t in ts:
                g = e[t]
                for n, p in OBS.items():
                    v = g[p][()]
                    arr[n].append(v[..., 0] if n.endswith("depth_mm") else v)
            out = {n: np.asarray(v, DT.get(n, None)) if n in DT else np.asarray(v) for n, v in arr.items()}
            out["is_video"] = out["is_video"].astype(bool)
            s = e["setup"]
            goal = s["task_goal"][()]; goal = goal[0] if np.ndim(goal) else goal
            out["goal"] = np.array(goal.decode() if isinstance(goal, bytes) else str(goal))
            dif = s["difficulty"][()]; out["difficulty"] = np.array(dif.decode() if isinstance(dif, bytes) else str(dif))
            out["front_intrinsic"] = np.asarray(s["front_camera_intrinsic"][()], np.float32)
            out["wrist_intrinsic"] = np.asarray(s["wrist_camera_intrinsic"][()], np.float32)
            np.savez_compressed(dst, **out)
            print(task, k, len(ts), int(out["is_video"].sum()), str(out["difficulty"]), flush=True)


if __name__ == "__main__":
    for t in (sys.argv[1:] or TASKS):
        export(t)
    print("done", flush=True)
