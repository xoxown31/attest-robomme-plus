"""ATTEST: session state of a task run -> "sid used_min left_min left_usd starts_left interrupted" (one line).
interrupted = 1 if the chronologically last result entry ended on a usage limit / rate-limit error."""
import json, os, sys
R = sys.argv[1]; res = []
for f in ("stream.jsonl", "stream_resume.jsonl"):
    p = f"{R}/{f}"
    if os.path.exists(p):
        for l in open(p, errors="replace"):
            try:
                d = json.loads(l)
            except Exception:
                continue
            if d.get("type") == "result":
                res.append(d)
if not res:
    print("none 0 150 10 10 0"); sys.exit()
sids = [d["session_id"] for d in res if (d.get("num_turns") or 0) > 1] or [res[-1]["session_id"]]
used = sum(d.get("duration_ms", 0) or 0 for d in res) / 60000
cost = max((d.get("total_cost_usd") or 0) for d in res)
b = json.load(open(f"{R}/rollout_budget.json")) if os.path.exists(f"{R}/rollout_budget.json") else {"used": 0}
last = res[-1]; txt = str(last.get("result", ""))
intr = int(last.get("api_error_status") == 429 or ("limit" in txt.lower() and ("hit your" in txt.lower() or last.get("is_error"))))
print(sids[-1], int(used), int(150 - used), round(10 - cost, 2), 10 - b["used"], intr)
