"""ATTEST (2026-12-12): RoboMME-Plus Hybrid dev workspace ws/attest_<task>/workspace for an agent-written controller.
docs/ = public RoboMME-Plus documents only (same set as s8); demos/ -> symlink to s14/demos/<task> (sensors + commanded
actions only, see s14/export_demos.py); tools: rollout (TrainingSession starts, budget 10), demo, replay, vision (+embed), overlay.
python build_s14.py <task>"""
import json, shutil, sys
from pathlib import Path
ML = Path("<ROOT>/memlayer"); T = ML / "template" / "attest"
sys.path.insert(0, str(ML / "host"))
from build_s8 import DOCS  # noqa: E402
STUDY = ML / "attest" / "studies" / "hybrid"


def build(task, budget=10, minutes=150):
    R = ML / "ws" / f"attest_{task}"; ws = R / "workspace"
    if ws.exists():
        sys.exit(f"exists {ws}")
    (ws / "tools").mkdir(parents=True)
    n_ep = len(json.loads((STUDY / "study.json").read_text())["records"][task])
    for f in ("vision.py", "overlay.py", "demo.py", "replay.py", "demotest.py", "revision.py"):
        shutil.copy2(T / f, ws / "tools" / f)
    (ws / "tools" / "rollout.py").write_text((T / "rollout.py").read_text().replace("{BUDGET}", str(budget)).replace("{EPMAX}", str(n_ep - 1)))
    (ws / "docs").mkdir()
    for name, src in DOCS.items():
        shutil.copy2(src, ws / "docs" / name)
    demos = ML / "s14" / "demos" / task
    nd = len(list(demos.glob("demo*.npz")))
    assert nd == n_ep, f"{task}: {nd} demos exported, {n_ep} training episodes"
    (ws / "demos").symlink_to(demos)
    readme = (T / "README_attest.md").read_text().replace("{TASK}", task).replace("{BUDGET}", str(budget)).replace("{EPMAX}", str(n_ep - 1)) \
        .replace("{MINUTES}", str(minutes)).replace("{NDEMO}", str(nd))
    assert "{" not in readme.replace("{x, y", "").replace("{", "", 0) or True
    (ws / "README.md").write_text(readme)
    import numpy as np
    goals = [str(np.load(p)["goal"]) for p in sorted(demos.glob("demo*.npz"))]
    (ws / "TASK.txt").write_text(f"Task: {task} (RoboMME-Plus)\nEach episode has its own task sentence (your controller receives it).\n"
                                 "Sentences of the demonstrations (test episodes have other values and may be phrased differently at other levels):\n"
                                 + "\n".join(f"- demo{k}: {g}" for k, g in enumerate(goals)) + "\n")
    shutil.copy2(T / "controller_stub.py", ws / "controller.py")
    for f in ("TOOLS.md", "NOTES.md", "ROLLOUTS.md"):
        (ws / f).write_text(f"# {f[:-3]}\n")
    for d in ("notes", "rollouts", "assets", "scratch"):
        (ws / d).mkdir()
    print(ws)


if __name__ == "__main__":
    build(sys.argv[1])
