# Develop a controller for the RoboMME-Plus task {TASK} (Hybrid setting: demonstrations + at most {BUDGET} starts)

## Setting
A Franka Panda arm with a parallel gripper works on a table (simulated). Your controller (`controller.py`) sees the two
cameras and the robot's own sensors and returns one end-effector pose target per control step (20 Hz); the benchmark's
IK and joint controller execute it. Each episode may begin with a conditioning-video phase (what happens there can be
something the robot must remember or imitate), then the robot acts.
Your final controller is evaluated once on 50 held-out test episodes of this task (10 easy, 15 medium, 25 hard; MoveCube:
10 per method), whose layouts, objects and conditions you have not seen. The test set includes perceptual and mechanism
variations that are mostly unseen in training. Only the simulator's success counts. `docs/` holds the public RoboMME-Plus
documents (task changes, rules); read the parts about this task.

## What you have
1. **Demonstrations**: `demos/demo<k>.npz`, {NDEMO} successful recorded episodes of this task (both cameras RGB-D, calibration,
   robot state, and the commanded actions in exactly the format your controller returns). See `tools/demo.py`
   (`python tools/demo.py info`, `python tools/demo.py montage <k>`).
2. **Starts**: at most {BUDGET} starts of this task's training episodes with the simulator: `python tools/rollout.py <episode 0..{EPMAX}>`.
   The training episodes are the scenes the demonstrations were recorded in (scene k = demo k). Every start counts.
3. **Perception tools** (`tools/vision.py`; the same module is importable as `import vision` by your controller at run time):
   `segment` (SAM3), `detect` (Grounding DINO), `track` (CoTracker3), `embed` (frozen DINOv2-base features, 1536-d per image),
   `depth_to_points`. Typical latency 0.05-0.5 s per call.
4. **Offline replay**: `python tools/replay.py <k>` runs your controller on demo k's own frames (open loop, nothing counted).
5. **Demonstration test suite**: `python tools/demotest.py` turns every demonstration into test cases automatically
   (the expert's gripper changes and stops, with positions) and checks your controller against them, also on darkened,
   brightened and colour-shifted copies of the frames. **A start is refused unless the current code revision has a
   demotest report** (`notes/demotest_<revision>.json`; `python tools/revision.py` prints the current revision).
   Passing is not required, but read the report: it is the cheapest check you have.
6. Python packages: numpy, scipy, opencv (cv2), scikit-image, scikit-learn, PIL. No torch.

## How this study wants you to work
Demonstrations are data, not only something to look at. Before spending starts, build the auxiliary tools your controller
needs **from the demonstrations**, and check each one offline on demonstrations it was not built from (leave one out):
- **Fitted models** that run inside the controller, e.g. a motion model of a moving object fitted at run time from the
  frames the controller has seen in this episode, or a simple physics model (rolling, sliding, collision) whose parameters
  the controller fits per episode from what the conditioning video shows, then uses to choose its actions in the new layout.
- **Learned detectors / estimators**, e.g. an event detector (released, pressed, inserted, placed on target) or a progress
  estimator, trained as a small scikit-learn model on frozen features (`vision.embed`, robot state) with labels you derive
  from the demonstrations' own timing and gripper / end-effector events. Save them under `assets/`.
- **Measured quantities**, e.g. tool offsets, heights, dwell times, speeds, read off the demonstrations' robot states,
  with how much they vary across demonstrations.
Record each tool, how it was built and its held-out accuracy in `TOOLS.md`. Use a tool in the controller only if its held-out
check is good; a wrong detector is worse than none.
Before every start: run `tools/demotest.py` on the code you are about to test (required) and any task-specific checks you
wrote. Use starts for what the demonstrations cannot tell you: how YOUR controller behaves closed-loop, its failure modes,
and success rules the sentence does not state. Your code is snapshotted automatically every 30 s while you work.

## Controller API (`controller.py`)
```python
class Controller:
    def __init__(self, task_goal: str): ...
    def start(self, video: dict) -> None: ...   # conditioning-video frames stacked on axis 0; last entry = first execution frame
    def act(self, frame: dict) -> list: ...      # every control step: [x, y, z, roll, pitch, yaw, gripper]
    def debug_state(self) -> dict: ...           # optional, small, read-only; logged every 4 steps in rollouts
```
`act()` returns an absolute end-effector pose target in the world frame (metres; roll/pitch/yaw extrinsic xyz radians, the same
convention as `eef_state`) and a gripper command (-1 closed, +1 open). Move in small steps per call (the demonstrations show
typical step sizes); large jumps may fail in IK. Frame / video dict keys (video: same keys with a leading time axis):
`front_rgb`, `wrist_rgb` (256,256,3) uint8; `front_depth_mm`, `wrist_depth_mm` (256,256) int16 (0 = invalid);
`front_extrinsic`, `wrist_extrinsic` (3,4) world->camera; `front_intrinsic`, `wrist_intrinsic` (3,3);
`joint_state` (7,); `gripper_state` (2,) finger widths m; `eef_state` (6,) measured TCP; and in `act()` also `control_step`.
If `act()` raises or returns something invalid, the harness holds the last pose for that step (counted in the result).

## Rules
- Only public observations reach your controller. No simulator state, task or simulator source, test episodes or other
  methods' solutions (they are not available). Use only numbers you measured from demonstrations, observations or your rollouts.
- Test layouts differ from the training scenes: never hard-code positions from a demo or rollout; locate things at run time.
- At run time: no LLM / VLM calls, no network, no files outside your code (`controller.py`, other `.py` files and `assets/`
  in this directory are snapshotted and are all your controller can read). At most 900 s of controller compute per episode:
  `act()` runs every step, so run heavy perception every few steps and cache.
- Keep `controller.py` working at all times; you will be stopped at the time limit ({MINUTES} min).

## Deliverables
`controller.py` (+ helper `.py` files, `assets/`), `TOOLS.md` (auxiliary tools + held-out checks), `NOTES.md` (what the controller
does and the evidence for each part), `ROLLOUTS.md` (one line per start: episode, what you tested, outcome, what you changed).
