"""Demonstration test suite. Required before every simulator start (tools/rollout.py refuses a start whose code revision
has no report). Nothing is counted; no simulator is used.

python tools/demotest.py [--demos 0,1,2] [--no-aug] [--max-steps M]

1. Test cases are built automatically from each demonstration's own robot data (execution phase only):
   keyframes = gripper command changes ("close" / "open") and "stop"s (>= 5 consecutive steps with TCP speed < 0.5 mm/step),
   each with the expert's step index and TCP position.
2. Your controller runs open-loop on the demonstration's frames (as in tools/replay.py): Controller(goal), start(video),
   then act() on every execution frame. The same kinds of keyframes are extracted from YOUR commanded actions
   (gripper sign changes; stops = >= 5 consecutive commands moving < 0.5 mm).
3. The expert's keyframe sequence is aligned to yours in order (dynamic programming over same-kind pairs, cost = position
   distance, skipping a keyframe costs 0.05 m). Per expert keyframe: position error (m) of its matched keyframe and the
   time offset (steps, information only: open-loop timing can differ). A case "passes" if it is matched within 0.03 m
   (a generic default, not a task rule).
4. Appearance variants (default on): the same demonstration with all RGB frames darkened (x0.6), brightened (x1.4) and
   colour-shifted, to check that perception survives appearance changes (the test set has perceptual variations).
Open-loop caveat: the frames follow the expert's actions, not yours; a controller that waits for its own motion may lag.
Read the per-case table, not only the pass rate. Report: notes/demotest_<revision>.json (+ a one-line summary printed).
"""
import importlib, json, sys, time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(WS / "tools"), str(WS)]
import demo as D  # noqa: E402
from revision import revision  # noqa: E402

V = 0.0005; MIN_STOP = 5; DP_OK = 0.03


def keyframes(pos, grip):
    """pos (T,3) positions, grip (T,) commands -> [(t, kind, xyz)]."""
    ks = []; g = np.sign(grip)
    for t in np.where(np.diff(g) != 0)[0] + 1:
        ks.append((int(t), "close" if g[t] < 0 else "open", pos[t]))
    sp = np.r_[np.linalg.norm(np.diff(pos, axis=0), axis=1), 1.0]
    slow = np.r_[0, (sp < V).astype(int), 0]; d = np.diff(slow); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    for a, b in zip(st, en):
        if b - a >= MIN_STOP:
            ks.append((int(a), "stop", pos[a]))
    return sorted(ks, key=lambda k: k[0])


def align(exp, mine, skip=0.05):
    """Order-preserving alignment of expert to controller keyframes (same kind only). Returns {expert index: mine index}."""
    n, m = len(exp), len(mine); C = np.full((n + 1, m + 1), np.inf); C[0, :] = np.arange(m + 1) * skip; C[:, 0] = np.arange(n + 1) * skip
    B = np.zeros((n + 1, m + 1), int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = [C[i - 1, j] + skip, C[i, j - 1] + skip]
            same = exp[i - 1][1] == mine[j - 1][1]
            opts.append(C[i - 1, j - 1] + (float(np.linalg.norm(np.asarray(exp[i - 1][2]) - np.asarray(mine[j - 1][2]))) if same else np.inf))
            B[i, j] = int(np.argmin(opts)); C[i, j] = min(opts)
    i, j, out = n, m, {}
    while i > 0 and j > 0:
        if B[i, j] == 2:
            out[i - 1] = j - 1; i, j = i - 1, j - 1
        elif B[i, j] == 0:
            i -= 1
        else:
            j -= 1
    return out


def augment(img, kind):
    x = img.astype(np.float32)
    if kind == "dark":
        x *= 0.6
    elif kind == "bright":
        x *= 1.4
    elif kind == "colour":
        x *= np.array([1.12, 0.95, 0.85], np.float32)
    return np.clip(x, 0, 255).astype(np.uint8)


def run(k, variant, max_steps):
    d = D.load(k)
    if variant != "plain":
        for key in ("front_rgb", "wrist_rgb"):
            d[key] = np.stack([augment(f, variant) for f in d[key]])
    mod = importlib.import_module("controller"); importlib.reload(mod)
    c = mod.Controller(str(d["goal"])); t0 = time.time(); c.start(D.video(d))
    ex = np.where(~d["is_video"])[0][:max_steps]; acts = []; err = None
    for j, t in enumerate(ex):
        f = D.frame(d, t); f["control_step"] = j
        try:
            acts.append(np.asarray(c.act(f), float)[:7])
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]; break
    A = np.asarray(acts) if acts else np.zeros((0, 7))
    exp = keyframes(d["eef_action"][ex][:, :3], d["eef_action"][ex][:, 6])
    mine = keyframes(A[:, :3], A[:, 6]) if len(A) > MIN_STOP else []
    match = align(exp, mine)
    cases = []
    for i, (t, kind, p) in enumerate(exp):
        j = match.get(i)
        if j is None:
            cases.append({"t": t, "kind": kind, "dt": None, "dp_m": None, "pass": False})
        else:
            t2, _, p2 = mine[j]; dp = float(np.linalg.norm(np.asarray(p2) - np.asarray(p)))
            cases.append({"t": t, "kind": kind, "dt": int(t2 - t), "dp_m": round(dp, 4), "pass": dp <= DP_OK})
    return {"demo": k, "variant": variant, "steps_run": len(acts), "steps_total": int(len(ex)), "error": err,
            "seconds": round(time.time() - t0, 1), "expert_keyframes": len(exp), "your_keyframes": len(mine),
            "passed": int(sum(c_["pass"] for c_ in cases)), "cases": cases}


def main():
    demos = [int(x) for x in sys.argv[sys.argv.index("--demos") + 1].split(",")] if "--demos" in sys.argv else list(range(D.n_demos()))
    mx = int(sys.argv[sys.argv.index("--max-steps") + 1]) if "--max-steps" in sys.argv else 10 ** 9
    variants = ["plain"] if "--no-aug" in sys.argv else ["plain", "dark", "bright", "colour"]
    rev = revision(WS); res = []
    for k in demos:
        for v in variants:
            r = run(k, v, mx); res.append(r)
            print(f"demo{k} {v:6s}: {r['passed']}/{r['expert_keyframes']} cases pass, {r['your_keyframes']} of your keyframes, "
                  f"{r['steps_run']}/{r['steps_total']} steps, {r['seconds']} s" + (f", ERROR {r['error']}" if r["error"] else ""), flush=True)
    tot = sum(r["expert_keyframes"] for r in res); ok = sum(r["passed"] for r in res)
    out = {"revision": rev, "time": time.strftime("%F %T"), "demos": demos, "variants": variants, "max_steps": mx,
           "passed": ok, "cases": tot, "results": res}
    (WS / "notes").mkdir(exist_ok=True); (WS / "notes" / f"demotest_{rev}.json").write_text(json.dumps(out, default=float))
    print(f"revision {rev}: {ok}/{tot} cases pass -> notes/demotest_{rev}.json")


if __name__ == "__main__":
    main()
