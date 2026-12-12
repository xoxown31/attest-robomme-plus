"""s14 (2026-12-12): runs the agent's controller inside the sandbox. python runner_ctrl.py <code_dir>
stdin/stdout: protocol.py messages. Host -> runner carries arrays; runner -> host is JSON only.
Controller API (controller.py): Controller(goal); start(video: dict of stacked arrays); act(frame: dict) -> 7 floats
[x, y, z, roll, pitch, yaw, gripper] (ee_pose target, gripper -1 closed / +1 open); optional debug_state() -> dict."""
import json
import os
import sys
import time
import traceback

RT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RT)
from protocol import read_msg, write_msg  # noqa: E402

CAL = ("front_intrinsic", "wrist_intrinsic")


def jsonable(x):
    try:
        s = json.dumps(x, default=str)
        return json.loads(s) if len(s) < 4000 else s[:4000]
    except Exception:  # noqa: BLE001
        return str(x)[:4000]


def main():
    code = sys.argv[1]
    sys.path.insert(0, code)
    os.chdir(code)  # relative asset paths (assets/...) resolve inside the frozen code dir
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # agent prints go to the log, never to the protocol channel
    import controller  # noqa: E402  (agent code)
    ctl = None; K = {}
    while True:
        try:
            h, A = read_msg(inp)
        except EOFError:
            return
        t = time.time(); op = h.get("op")
        try:
            r = {}
            if op == "start":
                K = {k: A.pop(k) for k in CAL}
                ctl = controller.Controller(str(h["task_goal"]))
                ctl.start({**A, **K})
            elif op == "act":
                a = ctl.act({**A, **K, "control_step": int(h.get("control_step", 0))})
                r["action"] = [float(x) for x in list(a)[:7]]
            elif op == "trace":
                st = getattr(ctl, "debug_state", None)
                r["debug_state"] = jsonable(st() if callable(st) else st) if st is not None else None
            elif op == "exit":
                write_msg(out, {"ok": True}); return
            else:
                raise ValueError(f"unknown op {op!r}")
            v = sys.modules.get("vision")
            if v is not None and isinstance(getattr(v, "STATS", None), dict):
                r["vstats"] = dict(v.STATS)
            write_msg(out, {"ok": True, "dt": time.time() - t, **r})
        except Exception as e:  # noqa: BLE001
            write_msg(out, {"ok": False, "dt": time.time() - t, "error": f"{type(e).__name__}: {e}"[:500],
                            "tb": traceback.format_exc()[-2000:]})


if __name__ == "__main__":
    main()
