"""s14 (2026-12-12): frozen evaluation of agent-written controllers on the RoboMME-Plus test split.
Same benchmark_io Episode class as development (action_space ee_pose), but on an operator-only EvaluationStudy
(frozen policy files + harness hashes; each test episode can be reserved once). The agent never sees any of this.
  python s14_eval.py freeze --root R --study S --policies P [--tasks T ...]   (P/<task>/ = final controller dir)
  python s14_eval.py episode --root R --task T --episode K --vision-sock V      (one test episode -> R/episodes/T/K/result.json)"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
UP = Path("<ROOT>/upstream_1126/robomme_benchmark")
sys.path[:0] = [str(UP / "scripts/plus_eval"), str(UP / "src"), str(HERE)]


def freeze(a):
    from benchmark_io.evaluation import EvaluationStudy
    for task in a.tasks:
        fr = Path(a.root) / "evaluation" / task
        if fr.exists():
            print("exists", fr); continue
        EvaluationStudy.freeze(fr, development_study=a.study, policy_directory=Path(a.policies) / task,
                               episodes={task: list(range(50))}, benchmark_root=UP / "src/robomme_plus", artifact_profile="logs")
        print("frozen", task, flush=True)


def episode(a):
    from benchmark_io.evaluation import EvaluationStudy
    from benchmark_io.episode import Episode
    from ctrl_client import CtrlClient
    fr = Path(a.root) / "evaluation" / a.task; out = Path(a.root) / "episodes" / a.task / f"{a.episode:03d}"
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    study = EvaluationStudy(fr); t0 = time.time(); res = {"task": a.task, "episode": a.episode}
    ctl = CtrlClient(str(fr / "policy"), a.vision_sock, log_dir=out)
    ep = None
    try:
        ep = Episode(a.task, a.episode, study=study, output=out / "session", action_space="ee_pose", purpose="evaluation")
        frames = ep.frames; goal = ep.instruction
        r = ctl.start(goal, frames, ep=a.episode)
        if not r.get("ok"):
            res["controller_start_error"] = r.get("error")
        cur = ep.current; step = 0
        while not (ep.terminated or ep.truncated):
            act = ctl.act(cur, step)
            ep.step(act); cur = ep.current; step = ep.steps
        res.update(success=bool(ep.success), failure_reason=getattr(ep, "failure_reason", None), terminated=ep.terminated,
                   truncated=ep.truncated, steps=ep.steps, limit=ep.limit, goal=goal)
    except Exception as e:  # noqa: BLE001
        res.update(success=False, error=f"{type(e).__name__}: {e}"[:400], failure_kind="infrastructure")
    finally:
        res["controller"] = ctl.end()
        if ep is not None:
            ep.close(error=res.get("error"))
        res["wall_s"] = round(time.time() - t0, 1)
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res.get(k) for k in ("task", "episode", "success", "steps", "wall_s", "error")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["freeze", "episode"]); ap.add_argument("--root", required=True)
    ap.add_argument("--study"); ap.add_argument("--policies"); ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--task"); ap.add_argument("--episode", type=int); ap.add_argument("--vision-sock")
    a = ap.parse_args()
    freeze(a) if a.cmd == "freeze" else episode(a)
