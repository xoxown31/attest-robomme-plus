"""Offline check of your controller on a demonstration (no simulator start, nothing counted).

python tools/replay.py <demo k> [--every N] [--max-steps M]
Runs YOUR controller.py in this process: Controller(goal); start(video of demo k); then act() on the demo's own execution
frames (every N-th step, default 1). Because the frames are the demo's, this is open-loop: it checks what your controller
WOULD command in the demo's states (which object, where, when to close/open the gripper), not whether it would succeed.
Prints and saves notes/replay_demo<k>.json: per-step commanded vs demo position (m) and gripper sign, first divergence.
Use it to test perception and decisions on all demos before spending a start. Your act() may be slow (vision calls); use
--every to subsample.
"""
import importlib, json, sys, time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(WS / "tools"), str(WS)]
import demo as D  # noqa: E402


def main():
    k = int(sys.argv[1]); every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    mx = int(sys.argv[sys.argv.index("--max-steps") + 1]) if "--max-steps" in sys.argv else 10 ** 9
    d = D.load(k); ctl_mod = importlib.import_module("controller")
    c = ctl_mod.Controller(str(d["goal"])); t0 = time.time(); c.start(D.video(d)); t_start = time.time() - t0
    ex = np.where(~d["is_video"])[0][:mx]; rows = []
    for j, t in enumerate(ex):
        if j % every:
            continue
        f = D.frame(d, t); f["control_step"] = j
        a = np.asarray(c.act(f), float)
        ref = d["eef_action"][t]
        rows.append({"step": int(j), "pos_err_m": float(np.linalg.norm(a[:3] - ref[:3])), "grip_cmd": float(np.sign(a[6])),
                     "grip_demo": float(np.sign(ref[6]))})
    pe = np.array([r["pos_err_m"] for r in rows]); ga = np.array([r["grip_cmd"] == r["grip_demo"] for r in rows])
    div = next((r["step"] for r in rows if r["pos_err_m"] > 0.05 or r["grip_cmd"] != r["grip_demo"]), None)
    out = {"demo": k, "goal": str(d["goal"]), "start_s": round(t_start, 2), "steps_checked": len(rows),
           "pos_err_median_m": float(np.median(pe)) if len(pe) else None, "pos_err_p90_m": float(np.percentile(pe, 90)) if len(pe) else None,
           "gripper_agreement": float(ga.mean()) if len(ga) else None, "first_divergence_step(>5cm or gripper)": div,
           "rows": rows}
    (WS / "notes").mkdir(exist_ok=True); (WS / "notes" / f"replay_demo{k}.json").write_text(json.dumps(out))
    print(json.dumps({k2: v for k2, v in out.items() if k2 != "rows"}, indent=1))


if __name__ == "__main__":
    main()
