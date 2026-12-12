"""RoboMME-Plus development rollout service for one agent workspace (host side). ATTEST, 2026-12-12 (copy of s14_rollout_service.py + demotest gate: a start is refused, uncharged, unless
notes/demotest_<revision>.json exists for the current code revision; revision = template/attest/revision.py).
Differences: the pool is the task's released training episodes (0..2, MoveCube 0..4); every start goes through
benchmark_io TrainingSession on --study (operator ledger, refuses past the budget); revision = sha256 of the snapshot.

python rollout_service.py --run-dir ws/<c>_<task> --study <root> --task T --port P --gpu G --cores C [--budget 10]
Listens on <workspace>/rollout.sock. Request (JSON line): {"op": "rollout", "pool": k, "note": "..."} or {"op": "status"}.
Each rollout: snapshot the workspace's .py files (host side, outside the workspace), run host/dev_rollout.py
(original env, val split pool entry k, GroundSG pi0.5 on port P), write agent outputs to <workspace>/rollouts/rNN/.
Budget is counted here (<run-dir>/rollout_budget.json), never in the workspace. One rollout at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

ML = Path("<ROOT>/memlayer")
CLIENT_PY = "<ROOT>/client_env/bin/python"
import sys
sys.path.insert(0, str(ML / "template" / "attest"))
from revision import revision as ws_revision, code_files  # noqa: E402
SKIP = {"tools", "rollouts", "notes", "scratch", "demos", "docs", "code_history", "__pycache__"}


def snapshot(ws: Path, dst: Path):
    dst.mkdir(parents=True)
    for rel in code_files(ws):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ws / rel, dst / rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--cores", default="16-31"); ap.add_argument("--budget", type=int, default=10); ap.add_argument("--study", required=True)
    a = ap.parse_args()
    R = Path(a.run_dir).resolve(); ws = R / "workspace"
    study = json.loads((Path(a.study) / "study.json").read_text())
    pool = [{"episode": i, "seed": r["seed"]} for i, r in enumerate(study["records"][a.task])]
    bfile = R / "rollout_budget.json"
    B = json.loads(bfile.read_text()) if bfile.exists() else {"budget": a.budget, "used": 0, "history": []}
    (ws / "rollouts").mkdir(exist_ok=True)
    sock_path = ws / "rollout.sock"
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(str(sock_path)); srv.listen(4)
    vsock = str(ws / "vision.sock")
    print(f"[rollout] listening {sock_path} pool={len(pool)} budget={B['budget']} used={B['used']}", flush=True)
    while True:
        conn, _ = srv.accept()
        try:
            f = conn.makefile("rwb")
            req = json.loads(f.readline() or b"{}")
            op = req.get("op")
            if op == "status":
                out = {"ok": True, "budget": B["budget"], "used": B["used"], "pool_size": len(pool),
                       "history": [{k: h[k] for k in ("id", "pool", "success", "exec_steps", "note") if k in h} for h in B["history"]]}
            elif op == "rollout":
                k = int(req.get("pool", -1))
                if B["used"] >= B["budget"]:
                    out = {"ok": False, "error": f"budget exhausted ({B['used']}/{B['budget']})"}
                elif not 0 <= k < len(pool):
                    out = {"ok": False, "error": f"pool index must be 0..{len(pool) - 1}"}
                elif not (ws / "notes" / f"demotest_{ws_revision(ws)}.json").exists():
                    out = {"ok": False, "error": f"refused (not charged): no demotest report for the current code revision {ws_revision(ws)}; "
                                                 "run python tools/demotest.py first"}
                    print(f"[rollout] refused: no demotest for {ws_revision(ws)}", flush=True)
                else:
                    B["used"] += 1; rid = f"r{B['used']:02d}"
                    bfile.write_text(json.dumps(B, indent=1))  # count before running (crash-safe)
                    snap = R / "rollout_snapshots" / rid; snapshot(ws, snap)
                    rev = ws_revision(snap); (snap / "REVISION").write_text(rev + "\n")
                    hout = R / "rollout_host" / rid; aout = ws / "rollouts" / rid
                    cmd = ["nice", "-n", "19", "taskset", "-c", a.cores, CLIENT_PY, str(ML / "host/s14_dev_rollout.py"),
                           "--study", a.study, "--task", a.task, "--episode", str(k), "--revision", rev,
                           "--code", str(snap), "--vision-sock", vsock, "--host-out", str(hout), "--agent-out", str(aout)]
                    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": a.gpu, "PYTHONUNBUFFERED": "1"}
                    t0 = time.time()
                    hout.mkdir(parents=True, exist_ok=True)
                    with open(hout / "harness.log", "w") as lg:
                        rc = subprocess.run(cmd, env=env, stdout=lg, stderr=subprocess.STDOUT, timeout=1800).returncode
                    res = json.loads((aout / "result.json").read_text()) if (aout / "result.json").exists() else {"harness_error": f"rc={rc}"}
                    h = {"id": rid, "pool": k, "success": res.get("success"), "exec_steps": res.get("exec_steps"),
                         "note": str(req.get("note", ""))[:200], "wall_s": round(time.time() - t0, 1), "rc": rc,
                         "episode": k, "revision": rev, "failure_reason": res.get("failure_reason"), "time": time.strftime("%F %T")}
                    B["history"].append(h); bfile.write_text(json.dumps(B, indent=1))
                    print(f"[rollout] {json.dumps(h)}", flush=True)
                    out = {"ok": True, "id": rid, "dir": f"rollouts/{rid}", "budget_left": B["budget"] - B["used"], **res}
            else:
                out = {"ok": False, "error": "op must be rollout or status"}
            f.write((json.dumps(out, default=float) + "\n").encode()); f.flush()
        except Exception as e:  # noqa: BLE001
            try:
                conn.sendall((json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}) + "\n").encode())
            except Exception:  # noqa: BLE001
                pass
            print(f"[rollout] request error {e}", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
