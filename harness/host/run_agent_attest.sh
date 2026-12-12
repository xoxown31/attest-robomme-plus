#!/usr/bin/env bash
# run_agent_attest.sh <task>   (2026-12-12 ATTEST: RoboMME-Plus Hybrid controller dev; copy of run_agent_s14.sh)
# One headless Claude dev session in ws/s14_<task>/workspace (Claude sandbox: reads only the workspace, its demos, the
# Python env; writes only the workspace except tools/docs/README/TASK). 150 min / $10. Needs vision.sock + rollout.sock.
set -u
TASK=$1
ML=<ROOT>/memlayer
R=$ML/ws/attest_${TASK}; WS=$R/workspace; DEMO=$ML/s14/demos/$TASK
MODEL=${AGENT_MODEL:-claude-opus-5-5}; MIN=${AGENT_MIN:-150}; USD=${AGENT_USD:-10}
UVPY=$HOME/.local/share/uv/python
DW='"'$WS/tools'", "'$WS/README.md'", "'$WS/TASK.txt'", "'$WS/.claude_settings.json'", "'$WS/vision.sock'", "'$WS/rollouts'", "'$WS/rollout.sock'", "'$WS/docs'", "'$WS/demos'"'
cat > $WS/.claude_settings.json <<JSON
{
  "permissions": {
    "defaultMode": "dontAsk",
    "allow": ["Bash", "Glob", "Grep", "TodoWrite", "Read($WS/**)", "Edit($WS/**)", "Write($WS/**)", "Read($DEMO/**)",
              "Read($ML/ml_env/**)", "Read($UVPY/**)"],
    "deny": ["WebFetch", "WebSearch", "Agent", "Task", "Skill",
             "Edit($WS/tools/**)", "Write($WS/tools/**)", "Edit($WS/README.md)", "Write($WS/README.md)", "Edit($WS/TASK.txt)", "Write($WS/TASK.txt)",
             "Edit($WS/docs/**)", "Write($WS/docs/**)", "Edit($WS/rollouts/**)", "Write($WS/rollouts/**)", "Edit($DEMO/**)", "Write($DEMO/**)",
             "Read($HOME/.claude/**)", "Read($HOME/projects/**)", "Read(/tmp/**)"],
    "disableBypassPermissionsMode": "disable"
  },
  "enabledPlugins": {"agents-md@builtin": false, "cc-plugin-agents-md@builtin": false},
  "includeCoAuthoredBy": false,
  "sandbox": {
    "enabled": true, "failIfUnavailable": true, "autoAllowBashIfSandboxed": true, "allowUnsandboxedCommands": false,
    "filesystem": {
      "denyRead": ["/tmp", "/var/tmp", "/data", "/hdd", "/mnt", "/media", "/srv", "/root", "/home"],
      "allowRead": ["$WS", "$DEMO", "$ML/ml_env", "$UVPY", "$HOME/.claude/shell-snapshots"],
      "allowWrite": ["$WS"],
      "denyWrite": [$DW]
    },
    "network": {"allowedDomains": [], "allowAllUnixSockets": true}
  }
}
JSON
[ "${2:-}" = settings ] && exit 0
[ -S $WS/vision.sock ] || { echo "no vision socket at $WS/vision.sock"; exit 1; }
[ -S $WS/rollout.sock ] || { echo "no rollout socket at $WS/rollout.sock"; exit 1; }
PROMPT="You are developing a controller (a policy) for the RoboMME-Plus task $TASK in the Hybrid setting: released demonstrations plus at most 10 simulator starts.
README.md and TASK.txt in the current directory and the documents in docs/ are your only source of task information; read README.md and TASK.txt first, then the parts of docs/ about this task.
Every start of tools/rollout.py counts, including failed runs and tests of your own code. Your code is snapshotted and its revision recorded at each start.
Do not look for the simulator's or the task's source code, test episodes or other methods' solutions; they are unavailable by design.
Use only numbers you measured from the demonstrations, observations or your own rollouts; do not guess hidden task parameters.
When finished, leave the final controller in controller.py (with helper .py files and assets/) and the deliverables listed in README.md.
Budget: you will be stopped after $MIN minutes of wall-clock time or $USD USD, whichever comes first."
echo "$PROMPT" > $R/prompt.txt
cd $WS
AT=/tmp/attest_agent_${TASK}; rm -rf $AT; mkdir -m 700 -p $AT; export TMPDIR=$AT CLAUDE_CODE_TMPDIR=$AT
export PATH=$ML/ml_env/bin:$HOME/.local/bin:$HOME/opt/socat/root/usr/bin:/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 VISION_SOCK=$WS/vision.sock OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "[attest $TASK] start $(date +%F_%T)" | tee -a $R/launch.log
taskset -c ${AGENT_CORES:-8-31} nice -n 19 timeout -k 30 ${MIN}m claude -p "$PROMPT" --model $MODEL --effort high --output-format stream-json --verbose \
  --permission-mode dontAsk --setting-sources project --settings $WS/.claude_settings.json --strict-mcp-config \
  --max-budget-usd $USD --max-turns 500 < /dev/null > $R/stream.jsonl 2> $R/stderr.log
RC=$?
echo "[attest $TASK] exit $RC end $(date +%F_%T)" | tee -a $R/launch.log
