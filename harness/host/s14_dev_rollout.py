"""s14 (2026-12-12): one RoboMME-Plus development start for an agent-written controller (host side, outside the sandbox).
python s14_dev_rollout.py --study S --task T --episode K --revision R --code SNAP --vision-sock V --host-out H --agent-out A
Every start goes through benchmark_io TrainingSession (action_space ee_pose; the study ledger counts it before the
simulator is built). Only public frames reach the controller (RGB-D, calibration, robot state, goal) and the agent
(plus success / failure feedback). The controller runs in the bwrap sandbox (ctrl_client.py)."""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
UP = Path("<ROOT>/upstream_1126/robomme_benchmark")
sys.path[:0] = [str(UP / "scripts/plus_eval"), str(UP / "src"), str(HERE)]
from benchmark_io.training import TrainingSession  # noqa: E402
from ctrl_client import CtrlClient, frame_arrays  # noqa: E402

FRAME_EVERY = 2; TRACE_EVERY = 4


def main():
    ap = argparse.ArgumentParser()
    for k in ("study", "task", "revision", "code", "vision-sock", "host-out", "agent-out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--episode", type=int, required=True)
    a = ap.parse_args()
    H = Path(a.host_out); A = Path(a.agent_out); H.mkdir(parents=True, exist_ok=True); A.mkdir(parents=True, exist_ok=True)
    ctl = CtrlClient(a.code, a.vision_sock, log_dir=H)
    t0 = time.time(); res = {}
    ex = {"t": [], "front_rgb": [], "wrist_rgb": [], "front_depth_mm": []}
    st = {"t": [], "joint_state": [], "gripper_state": [], "eef_state": [], "action": []}
    import imageio
    from PIL import Image, ImageDraw
    with TrainingSession(a.study, a.task, action_space="ee_pose", output_root=H / "session") as sim:
        o = sim.reset(policy_revision=a.revision, episode=a.episode)  # counted start
        frames = o["frames"]; goal = o["goal"]
        V = frame_arrays(frames)
        np.savez_compressed(A / "video_phase.npz", **{k: V[k] for k in ("front_rgb", "wrist_rgb", "front_depth_mm", "joint_state", "gripper_state",
                                                                          "eef_state", "front_extrinsic", "wrist_extrinsic", "front_intrinsic", "wrist_intrinsic")})
        r = ctl.start(goal, frames, ep=a.episode)
        if not r.get("ok"):
            res["controller_start_error"] = r.get("error")
        traces = open(A / "trace.jsonl", "w"); traces.write(json.dumps({"t": 0, "debug_state": ctl.trace()}, default=float) + "\n")
        vw = imageio.get_writer(str(A / "video.mp4"), fps=20, macro_block_size=1)
        cur = frames[-1]; step = 0; act = None
        try:
            while not (o["terminated"] or o["truncated"]):
                act = ctl.act(cur, step)
                o = sim.step(act); step = o["control_step"]; cur = o["frames"][-1]
                F = frame_arrays([cur])
                st["t"].append(step); st["action"].append(act)
                for k in ("joint_state", "gripper_state", "eef_state"):
                    st[k].append(F[k][0])
                if step % FRAME_EVERY == 0:
                    ex["t"].append(step)
                    for k in ("front_rgb", "wrist_rgb", "front_depth_mm"):
                        ex[k].append(F[k][0])
                if step % TRACE_EVERY == 0:
                    traces.write(json.dumps({"t": step, "debug_state": ctl.trace()}, default=float) + "\n")
                im = Image.fromarray(np.concatenate([F["front_rgb"][0], F["wrist_rgb"][0]], 1))
                ImageDraw.Draw(im).text((4, 4), f"t={step} grip={act[6]:+.0f}", fill=(255, 255, 0)); vw.append_data(np.asarray(im))
        except Exception as e:  # noqa: BLE001
            res["harness_error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            vw.close(); traces.close()
        sm = ctl.end()
        res.update({"task_goal": goal, "success": bool(o.get("success")), "failure_reason": o.get("failure_reason") or None,
                    "terminated": bool(o.get("terminated")), "truncated": bool(o.get("truncated")),
                    "exec_steps": o.get("control_step"), "max_steps": o.get("max_control_steps"), "video_frames": len(frames) - 1,
                    "controller": sm, "wall_s": round(time.time() - t0, 1)})
    np.savez_compressed(A / "execution_frames.npz", **{k: np.asarray(v) for k, v in ex.items()})
    np.savez_compressed(A / "robot_state.npz", **{k: np.asarray(v, np.float32) for k, v in st.items()})
    err = H / "controller_stderr.log"
    (A / "controller_stderr.log").write_text(err.read_text(errors="replace")[-50000:] if err.exists() else "")
    for D in (A, H):
        (D / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
