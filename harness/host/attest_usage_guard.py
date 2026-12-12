"""ATTEST (2026-12-12): prints how many seconds to wait before starting a new agent session (0 = go), from the latest
rate_limit_event in the agent streams. Wait while five_hour >= 0.85 or seven_day >= 0.92, until that window resets."""
import glob, json, os, sys, time
ML = "<ROOT>/memlayer"
best = None
for f in glob.glob(f"{ML}/ws/attest_*/stream*.jsonl") + glob.glob(f"{ML}/ws/s14_*/stream*.jsonl"):
    mt = os.path.getmtime(f); last = None
    for l in open(f, errors="replace"):
        if '"rate_limit_event"' in l:
            last = l
    if last and (best is None or mt > best[0]):
        best = (mt, last)
if best is None:
    print(0); sys.exit()
u = json.loads(best[1])["rate_limit_info"].get("unifiedWindows", {}); now = time.time(); wait = 0
for name, lim in (("five_hour", 0.85), ("seven_day", 0.92)):
    w = u.get(name) or {}
    if (w.get("utilization") or 0) >= lim and (w.get("resetsAt") or 0) > now:
        wait = max(wait, int(w["resetsAt"] - now) + 120)
print(wait)
