"""Start one real training episode of this task with your current controller (counts against the budget of {BUDGET}).

python tools/rollout.py <episode 0..{EPMAX}> [--note "what you are testing"]   -> blocks until done (2-15 min)
python tools/rollout.py status                                              -> budget used / history
Run it with a long Bash timeout (e.g. 1800000 ms) or in the background. Rollouts run one at a time.
Your workspace's .py files and assets/ are snapshotted when the request starts; that snapshot runs in the evaluation sandbox.
Output in rollouts/rNN/ (read-only for you):
  result.json            success (bool), failure_reason (text or null), terminated/truncated, exec_steps, max_steps,
                         controller stats (compute_s, errors, n_fallback_actions = steps where your act() failed and the
                         harness held the last pose), wall time
  video.mp4              front | wrist camera, 20 fps, overlay t=<step> grip=<gripper command>
  video_phase.npz        the conditioning-video frames your start() received (front/wrist rgb, front depth mm, robot state,
                         calibration); the last frame is the first execution frame
  execution_frames.npz   t, front_rgb, wrist_rgb, front_depth_mm (every 2nd execution step)
  robot_state.npz        t, joint_state, gripper_state, eef_state (after each step), action (what your act() returned)
  trace.jsonl            your debug_state() every 4 steps
  controller_stderr.log  your prints / tracebacks
Every request costs one start, even if your code crashes.
"""
import json
import socket
import sys
from pathlib import Path

SOCK = str(Path(__file__).resolve().parent.parent / "rollout.sock")


def call(req, timeout=1800):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(timeout); s.connect(SOCK)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        d = s.recv(65536)
        if not d:
            break
        buf += d
    s.close()
    return json.loads(buf)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "status":
        print(json.dumps(call({"op": "status"}), indent=1))
    else:
        note = sys.argv[sys.argv.index("--note") + 1] if "--note" in sys.argv else ""
        print(json.dumps(call({"op": "rollout", "pool": int(sys.argv[1]), "note": note}), indent=1))
