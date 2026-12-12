"""s8 (2026-11-28): RoboMME-Plus Interaction-only dev workspace ws/s8<A|B>_<task>/workspace.
Same tools / rules / primitive API / constant check as the v2 round (build_s4v2.py), plus docs/ = the public RoboMME-Plus
documents only; rollouts = RoboMME-Plus training episodes through the operator's TrainingSession (budget 10).
A: empty stub. B: memlayer.py + FALLBACKS.md from the v2 final layer (original RoboMME), v2 notes in reference/.
Nothing from Plus test / ood / strong / any evaluation, no Plus task or simulator source.   python build_s8.py <A|B> <task>"""
import json, re, shutil, sys
from pathlib import Path
ML = Path("<ROOT>/memlayer"); T = ML / "template"
UP = Path("<ROOT>/upstream_1126/robomme_benchmark")
DOCS = {"BENCHMARK.md": UP / "scripts/plus_eval/benchmark_io/prompts/current/BENCHMARK.md",
        "PUBLIC_RULES.md": UP / "scripts/plus_eval/benchmark_io/prompts/current/PUBLIC_RULES.md",
        "RUNTIME.md": UP / "scripts/plus_eval/benchmark_io/prompts/current/RUNTIME.md",
        "PROTOCOL_README.md": UP / "scripts/plus_eval/benchmark_io/prompts/current/README.md",
        "agentic_development.md": UP / "doc/robomme_plus/agentic_development.md",
        "plus_training_data_format.md": UP / "doc/robomme_plus/plus_training_data_format.md"}
sys.path.insert(0, str(ML / "host")); import build_ws as B  # noqa: E402
START = {
 "A": "memlayer.py is an empty stub; there are no demonstrations and no description of the task beyond the task sentence\n"
      "and the public documents in docs/. Everything you learn about the task comes from your own rollouts.",
 "B": "memlayer.py is a layer for this task family that was developed earlier on the original RoboMME benchmark (different\n"
      "scenes, seeds and possibly different task details; it follows the structure and constant rules below). Its notes are\n"
      "in reference/ (read-only; rollout ids there refer to that earlier development, not to your rollouts/). Start from it\n"
      "and adapt it to RoboMME-Plus using your rollouts. FALLBACKS.md starts as its fallback list; keep it up to date."}


def build(arm, task, budget=10, minutes=150):
    ws = ML / "ws" / f"s8{arm}_{task}" / "workspace"
    if ws.exists():
        sys.exit(f"exists {ws}")
    (ws / "tools").mkdir(parents=True)
    shutil.copy2(T / "tools" / "vision.py", ws / "tools" / "vision.py")
    shutil.copy2(T / "tools_stage3" / "overlay.py", ws / "tools" / "overlay.py")
    shutil.copy2(T / "v2" / "const_check.py", ws / "tools" / "const_check.py")
    study = json.loads((ML / "s8" / "studies" / arm / "study.json").read_text())
    n = len(study["records"][task])
    (ws / "tools" / "rollout.py").write_text((T / "s8" / "rollout.py").read_text().replace("<episode 0..N-1>", f"<episode 0..{n - 1}>"))
    sf = (T / "tools" / "subgoal_format.py").read_text()
    sys.path.insert(0, str(T / "tools")); import subgoal_format as SF  # noqa: E402
    one = "TEMPLATES = {\n    " + json.dumps(task) + ": [\n" + "".join(f"        {json.dumps(t)},\n" for t in SF.TEMPLATES[task]) + "    ],\n}\n"
    sf = re.sub(r"TEMPLATES = \{.*?\n\}\n", lambda m: one, sf, count=1, flags=re.S)
    (ws / "tools" / "subgoal_format.py").write_text(sf)
    pr = (T / "v2" / "primitives.py").read_text().replace('"__TASK__"', json.dumps(task)).replace("__TEMPLATES__", json.dumps(SF.TEMPLATES[task], indent=4))
    (ws / "primitives.py").write_text(pr)
    (ws / "docs").mkdir()
    for name, src in DOCS.items():
        shutil.copy2(src, ws / "docs" / name)
    readme = (T / "README_s8.md").read_text().replace("{START}", START[arm]).replace("{BUDGET}", str(budget)) \
        .replace("{POOL_MAX}", str(n - 1)).replace("{MINUTES}", str(minutes))
    assert "{" not in re.sub(r"`[^`]*`", "", readme).replace("{color}", ""), "unfilled placeholder"
    (ws / "README.md").write_text(readme)
    goals = list(json.loads((ML / "subgoal_vocab" / f"{task}.json").read_text())["task_goals"])
    (ws / "TASK.txt").write_text(f"Task family: {task}\nEach episode has its own task sentence (your layer receives it). Examples of the\n"
                                 "sentences of this task family on the original RoboMME benchmark (RoboMME-Plus sentences may differ):\n"
                                 + "\n".join(f"- {g}" for g in goals[:8]) + "\nEach rollout's result.json gives that episode's sentence.\n")
    for f in ("SUCCESS_NOTES.md", "NOTES.md", "PERCEPTION_LOG.md", "ROLLOUTS.md", "FALLBACKS.md"):
        (ws / f).write_text(f"# {f[:-3]}\n")
    if arm == "A":
        (ws / "memlayer.py").write_text('"""Memory layer. See README.md."""\n\n\nclass MemoryLayer:\n'
                                        '    def __init__(self, task_goal: str):\n        self.task_goal = task_goal\n\n'
                                        '    def start(self, video: dict) -> None:\n        pass\n\n'
                                        '    def observe(self, frame: dict) -> None:\n        pass\n\n'
                                        '    def subgoal(self) -> str:\n        raise NotImplementedError\n')
    else:
        v2 = ML / "ws" / f"s4v2_{task}"
        for p in (v2 / "final").glob("*.py"):
            if p.name != "primitives.py":
                shutil.copy2(p, ws / p.name)
        (ws / "reference").mkdir()
        for f in ("NOTES.md", "SUCCESS_NOTES.md", "FALLBACKS.md", "PERCEPTION_LOG.md"):
            src = v2 / "workspace" / f
            if src.exists():
                shutil.copy2(src, ws / "reference" / f"v2_{f}")
        shutil.copy2(v2 / "workspace" / "FALLBACKS.md", ws / "FALLBACKS.md")
    (ws / "notes").mkdir(); (ws / "rollouts").mkdir()
    print(ws)


if __name__ == "__main__":
    assert sys.argv[1] in ("A", "B") and sys.argv[2] in B.TASKS16
    build(sys.argv[1], sys.argv[2])
