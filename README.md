# ATTEST: Agents Turn Trajectories into Executable Self-Tests

**Coding agents that verify robot programs against demonstrations, with almost no simulator access.**

ATTEST is an agentic method for RoboMME-Plus (memory-dependent manipulation). For each task, a coding agent (Claude Opus 5.5)
writes a Python controller that reads the cameras and the robot's own state and drives the arm through end-effector pose
targets. The benchmark allows only **10 simulator starts per task**, so checking code in simulation is expensive. ATTEST
lets the agent check its code against the released demonstrations instead.

## Idea

A coding agent improving a robot program needs to know whether its changes are right. Simulator rollouts answer that, but
in RoboMME-Plus they are scarce. The demonstrations already show what a correct execution looks like: where the expert
closed and opened the gripper, where it stopped, how long it waited. ATTEST turns them into test cases.

1. **Demonstration test suite.** A fixed tool extracts keyframes from each demonstration's robot data (gripper command
   changes and stops, with the expert's positions). It runs the agent's controller open-loop on the demonstration frames,
   extracts the same keyframes from the controller's commands, aligns the two sequences, and reports position errors.
   It repeats the test on darkened, brightened and colour-shifted frames, because the test set contains appearance changes.
2. **A start costs a test report.** The simulator refuses a start unless the current code revision has a test report.
   Passing is not required; running the test is.
3. **Starts for what demonstrations cannot show.** The agent uses its 10 starts for closed-loop behaviour, failure modes
   and success rules the instruction does not state.
4. **Measured, not guessed.** Constants such as command lag, tool offsets, dwell times and press timing are measured from
   the demonstrations' robot states and checked on held-out demonstrations.

At test time the controller is a plain Python program: no learned weights, no LLM or VLM calls. Some controllers call
frozen perception models (SAM3, Grounding DINO, CoTracker3, DINOv2) through a local service.

## Results (RoboMME-Plus, Hybrid setting, 10 starts per task, 800 test episodes)

| Suite | Task | ATTEST |
| --- | --- | ---: |
| Counting | BinFill | 33/50 |
| Counting | PickXtimes | 19/50 |
| Counting | SwingXtimes | 50/50 |
| Counting | StopCube | 43/50 |
| Permanence | VideoUnmask | 35/50 |
| Permanence | ButtonUnmask | 41/50 |
| Permanence | VideoUnmaskSwap | 33/50 |
| Permanence | ButtonUnmaskSwap | 23/50 |
| Reference | PickHighlight | 27/50 |
| Reference | VideoRepick | 37/50 |
| Reference | VideoPlaceButton | 24/50 |
| Reference | VideoPlaceOrder | 38/50 |
| Imitation | MoveCube | 2/50 |
| Imitation | InsertPeg | 19/50 |
| Imitation | PatternLock | 35/50 |
| Imitation | RouteStick | 29/50 |
| **All** | | **488/800 (61.00%)** |

One evaluation run by the authors; the leaderboard uses the RoboMME team's re-run.

## What the agent received

- The task's released demonstrations (3 per task; 5 for MoveCube), exported from the released H5 files with front/wrist
  RGB-D, camera calibration, joint / gripper / measured end-effector state and the commanded `ee_pose` and joint actions.
  Not given: subgoal labels or groundings, completion flags, waypoint actions, method names, seeds, episode metadata.
- The public RoboMME-Plus documents allowed by the protocol.
- Tools: demonstration loader, offline replay, the demonstration test suite, perception tools, and a rollout tool that
  starts training episodes through `benchmark_io`'s `TrainingSession` (every start counted in its ledger).
- A sandbox: the agent can read only its workspace, its task's demonstrations and a Python environment. No network, no
  simulator or task code, no other workspaces or methods' solutions. An isolation probe before development confirmed this.

Budget per task: 150 minutes of wall-clock time and $10, including at most one fixed continuation prompt if the agent
stopped early with time and starts left.

## Repository layout

- `solutions/hybrid/R10/<Task>/`: final controllers and `manifest.json` with SHA-256 hashes.
- `harness/host/`: development lifecycle (`attest_dev.sh`), rollout service with the test gate (`attest_rollout_service.py`),
  development rollout (`s14_dev_rollout.py`), frozen evaluation (`s14_eval.py`, `attest_eval_all.sh`), controller sandbox
  client (`ctrl_client.py`), perception service (`vision_server_s14.py`), demonstration export (`export_demos.py`).
- `harness/template/attest/`: the agent's README and tools (`demotest.py`, `replay.py`, `demo.py`, `revision.py`, `vision.py`).
- `harness/runtime_s14/`: the in-sandbox controller runner and its message protocol.
- Development record and evaluation record: [archive](https://github.com/xoxown31/attest-robomme-plus/releases/download/v1.1/attest-records-v1.1.tar.gz).

## Reproduce the evaluation

Requirements:
- Linux with `bwrap` (bubblewrap). Controllers run in a bwrap sandbox.
- The RoboMME-Plus repository with its simulator environment (Python 3.11).
- A Python environment for the controller sandbox: numpy, scipy, opencv-python, scikit-image, scikit-learn, pillow.
- A Python environment for the perception service: torch, transformers, sam3, cotracker. Checkpoints: `facebook/sam3`,
  `IDEA-Research/grounding-dino-base`, CoTracker3 `scaled_offline.pth`, `facebook/dinov2-base`.

Local paths in the scripts and logs were redacted with RoboMME's `scripts/plus_eval/privacy.py` (`[LOCAL_PATH]`, `[USER]`);
set the working directory, checkpoint directory and environment paths for your machine.

1. Start the perception service on a GPU:
   `python harness/host/vision_server_s14.py <ROOT>/vision.sock`
2. Prepare a study ledger with `python -m benchmark_io.prepare --root <STUDY> --method ATTEST --setting hybrid --budget 10`.
   Freeze each task's final controller: `python harness/host/s14_eval.py freeze --root <EVAL> --study <STUDY> --policies solutions/hybrid/R10 --tasks <TASK ...>`.
3. Run each test episode:
   `python harness/host/s14_eval.py episode --root <EVAL> --task <TASK> --episode <0..49> --vision-sock <ROOT>/vision.sock`
   It writes `<EVAL>/episodes/<TASK>/<k>/result.json`. `harness/host/attest_eval_all.sh` runs all 800 with 4 workers per GPU.

## Reproduce development

`harness/host/attest_dev.sh <Task> <gpu> <cores> <vision_sock>` builds the workspace, starts the rollout service and runs
the agent session (Claude Code, `claude-opus-5-5`, high effort), then freezes `final/`. Demonstrations are exported with
`harness/host/export_demos.py` from the released H5 files.

## Citation

Paper in preparation.
