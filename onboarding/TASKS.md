# TASKS: what to do

Read `START_HERE.md` first. Then pick **one** task below that sounds like you, put your name on it, and do only its **first step**. Show what you got, even if rough; the next step is decided together.

How to read a task:
- **What:** the thing, in plain words.
- **First step:** small on purpose, usually a day or less.
- **Look at:** where to start reading. Paths are inside the `microduck_rl` repository unless it says "ask the owner" (the material exists but is not in the shared repository yet).
- **Needs:** `robot` = book time on the real duck and have an experienced person beside you. `laptop` = no robot needed. `GPU` = a cloud notebook with an NVIDIA card.

The house rules in `START_HERE.md` section 6 apply to every task. The two that matter most: only one program drives the motors at a time, and every motion is smooth.

| Owner | # | Task | Needs |
|---|---|---|---|
| | 1 | How does the duck sit on the ground? | robot |
| | 2 | Step-size ladder | robot |
| | 3 | A neck that moves like it is alive | robot |
| | 4 | Stand on one foot | robot |
| | 5 | What do the soft shoes do? | robot |
| | 6 | The wobble after a turn | robot |
| | 7 | Make the simulated foot behave like the real one | laptop |
| | 8 | Stay inside the square | laptop, GPU later |
| | 9 | One brain: stand, stomp, walk | laptop, GPU |
| | 10 | Survive a shove, survive a stop | laptop |
| | 11 | Poses the body likes | laptop |
| | 12 | A second opinion from another physics engine | strong PC |
| | 13 | Phone remote, as plain as the 90s | laptop, robot to test |
| | 14 | A kit so developers can play with the duck | laptop first |
| | 15 | See the duck live in 3D | laptop, robot to test |
| | 16 | Keep the duck's computer cool | robot |
| | 17 | The duck knows our company | laptop |
| | 18 | Walk gallery | laptop |
| | 19 | Kick a ball | laptop first, then robot |
| | 20 | Happy hop and bum bounce | laptop first, then robot |
| | 21 | Look at people, remember people | laptop first |
| | 22 | Get up from any fall | laptop, GPU later |
| | 23 | A stomp with a big beautiful curve | laptop first |
| | 24 | A shape that says "stable" | laptop |
| | 25 | Scale the original's walk by physics | laptop |
| | 26 | Open up the original brain | laptop |
| | 27 | Why do body waves happen? | laptop |

---

## A. On the robot: hands-on physics

For people who like to watch a real thing move and work out why.

### 1. How does the duck sit on the ground?
- **What:** the duck measures itself. With both feet down it leans a little left, right, front and back, and reads its tilt sensor and motor effort. From that we learn where its weight sits. This is the number the simulator is missing most.
- **First step:** run the self-check three times, compare the three results, report how much they agree.
- **Look at:** `deploy/duck.sh walks`, key `e`; the code behind it in `deploy/play.py` and `deploy/session.py`; the run's `_full.csv` log.
- **Needs:** robot.

### 2. Step-size ladder
- **What:** our walk takes 15 mm steps. Another walk on the same robot takes 8 mm steps and its legs move slower. Find the largest step that still looks smooth.
- **First step:** run the same walk at 0, 5, 10 and 15 mm. For each: tape distance, how far it turned, a phone video, your eye's verdict.
- **Look at:** `deploy/duck.sh walks`, keys `j` (0 mm), `k` (5), `l` (10), `3` (15); knob meanings in `START_HERE.md` section 3; gait maths in `deploy/stomp.py`.
- **Needs:** robot.

### 3. A neck that moves like it is alive
- **What:** when the head turns slowly its small motor sticks and jumps; faster, it glides. We want head moves that go to a point and settle in an S shape, with no stutter.
- **First step:** move the head the same distance at five speeds, video each, find the slowest speed that still looks smooth.
- **Look at:** head routines in `deploy/play.py`; servo model in `src/mjlab_microduck/motors/`; older neck logs: ask the owner. Changing a servo's gain needs the owner's yes.
- **Needs:** robot.

### 4. Stand on one foot
- **What:** the foot cannot tilt sideways, so the weight does not reach over one foot; the model says it misses by about 5 mm. A wider sole, or a smart lean of body, head and free leg, could close that.
- **First step:** read the one-foot numbers, then sketch the smallest shoe change that would put the foot under the weight.
- **Look at:** `START_HERE.md` section 5 (open items); `deploy/duck.sh walks`, keys `u` and `h`; robot geometry in `src/mjlab_microduck/robot/microduck/*_nobatt.xml`.
- **Needs:** robot (sketching needs none).

### 5. What do the soft shoes do?
- **What:** the feet wear mouse-pad pieces: soft, grippy, not identical. Nobody has measured their grip or squash. The simulator assumes hard, equal feet, and that is where it goes wrong.
- **First step:** design two tiny tests the duck can do by itself (for example a slow lean until a foot slips), and write what each would tell us.
- **Look at:** `deploy/STOMP_RUN.md` (known simulator gaps); contact settings in the `_nobatt.xml` models.
- **Needs:** robot.

### 6. The wobble after a turn
- **What:** after a turn the duck shivers front to back, about three times a second, for a second or so. Bending the knees and straightening quickly seems to stop it. Why?
- **First step:** plot that wobble from old turn logs and propose one gentle move that should calm it.
- **Look at:** turn logs in `robot_logs/` (columns `g_body_*`, `gyr_*`); turns are keys `4` to `8` in the main menu of `deploy/duck.sh`.
- **Needs:** robot for the test; the plot needs only a laptop.

## B. Simulator and training

For people who like code, numbers and plots.

### 7. Make the simulated foot behave like the real one
- **What:** we replay the robot's recorded moves in the simulator and compare. Rocking and turning match. Walking does not: the real stance foot holds the body level for a moment, the simulated one lets it drop. This gap blocks training.
- **First step:** run the replay on one walk, read the comparison table, explain one failing row in your own words.
- **Look at:** `deploy/play_sim.py` (scripted walk in the simulator); the replay harness and gate table on branch `sim-match-train`; `scripts/servo_walk_check.py`.
- **Needs:** laptop.

### 8. Stay inside the square
- **What:** the duck lives on a table of about 83 x 71 cm. Draw that boundary in the simulator, pretend a camera reports where the duck is (with a real camera's errors), and train the duck to stay inside.
- **First step:** draw the square in the simulator and plot the duck's position against it during one walk.
- **Look at:** `src/mjlab_microduck/sim/camera.py`; observations in `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py`; an earlier toy study: ask the owner.
- **Needs:** laptop; GPU for training later.

### 9. One brain: stand, stomp, walk
- **What:** the original design has one brain with one speed knob: zero means stand, a tiny speed means stomping on the spot, more means walking, all in one rhythm. We want the same. Hand-made stomps go in only as starting positions.
- **First step:** read the walk task's settings and write, in ten lines, how reward, speed command and stepping fit together.
- **Look at:** `AGENTS.md`; task `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt` in `src/mjlab_microduck/tasks/`; reward functions in `tasks/mdp.py`.
- **Needs:** laptop; GPU to train.

### 10. Survive a shove, survive a stop
- **What:** a brain that only walked on a quiet floor falls at the first nudge. Two known weak spots: a light push from the side, and a sudden command to stop. Build the tests every trained brain must pass.
- **First step:** write a test that pushes the simulated duck lightly at random moments and counts falls.
- **Look at:** task `Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt`; `scripts/infer_policy.py` (CPU viewer); `scripts/walk_kill_criteria.py`; `tests/`.
- **Needs:** laptop.

### 11. Poses the body likes
- **What:** some poses hold themselves up with almost no motor effort, like a person locking their knees. Find them from standing, from sitting, and from lying after a fall. Good walks probably pass through them.
- **First step:** in the simulator, try twenty poses and rank them by how hard the motors work to hold each.
- **Look at:** standing pose in `src/mjlab_microduck/robot/microduck_constants.py`; `scripts/crouch_pose_editor.py`; `deploy/pose_G.json`.
- **Needs:** laptop.

### 12. A second opinion from another physics engine
- **What:** two physics engines can disagree about what happens under a foot. If a second engine gets our walk right where ours gets it wrong, the problem is the engine and not our model.
- **First step:** find who near us already runs another engine and what it takes to load our duck there for one walk. No installs or paid machines without the owner's yes.
- **Look at:** the `_nobatt.xml` model files; one logged walk from `robot_logs/`.
- **Needs:** a strong PC with an NVIDIA card.

## C. Apps and tools

For people who like building things others use.

### 13. Phone remote, as plain as the 90s
- **What:** a bare web page on the office wifi with big buttons: stand, sit, turn, walk, stop. Opens on any phone.
- **First step:** list what the existing dashboard can do and mock the button page on paper.
- **Look at:** `deploy/dashboard.py`.
- **Needs:** laptop; robot to test.

### 14. A kit so developers can play with the duck
- **What:** today three different programs can move the duck and avoid each other only by habit. The kit is one doorway: one lock, a short list of named actions (stand, turn 90, walk 4 steps), and a clear answer about what happened.
- **First step:** write the list of actions, with what goes in and what comes back.
- **Look at:** `deploy/harness.py` (modes) and `deploy/session.py` (menu actions); the design notes: ask the owner. The other groups' programs on the robot are theirs; do not edit them.
- **Needs:** laptop first.

### 15. See the duck live in 3D
- **What:** a web view shows the real robot's pose as a 3D model. It cannot run while someone drives the duck, because both want the motor line. Make it a pure listener so it can always be on.
- **First step:** run the viewer with the robot idle and find where it takes the motor line.
- **Look at:** the viewer's folder: ask the owner (not in the repository).
- **Needs:** laptop; robot to test.

### 16. Keep the duck's computer cool
- **What:** the computer inside runs at 75-85 °C and slows down; once that made the duck fall. No fan or heatsink fits. We measured which programs cost most and listed software fixes.
- **First step:** take the first fix on the list, log temperature for ten minutes before and after, show the difference.
- **Look at:** the fix list: ask the owner; `deploy/imu_fast.py` is one of the costly programs. Most of the others belong to another group: propose changes to them, do not edit.
- **Needs:** robot.

### 17. The duck knows our company
- **What:** a small knowledge service the duck can ask: what we do, who to talk to. It reads our public website for now. It must copy to any machine and just run, with no installs.
- **First step:** collect the website's pages as plain text and answer five test questions from it.
- **Look at:** nothing in the repository; this is a new standalone piece (plain Python standard library).
- **Needs:** laptop.

### 18. Walk gallery
- **What:** we tried many walks and forget which was which. One page: each walk with a short video, its settings, its numbers and a human verdict.
- **First step:** build the page for the last five walks from their logs.
- **Look at:** `robot_logs/index.tsv` and the `_tries.jsonl` files (settings and notes per run); an earlier walk page: ask the owner.
- **Needs:** laptop.

## D. Show and play

For people who want the duck to charm a room.

### 19. Kick a ball
- **What:** in a small space one clean kick is worth a show. Rock onto one foot and swing the light foot forward once, at the moment it carries no weight.
- **First step:** in one walk's log, find the moment a foot is lightest and how long that lasts. That is the kick window.
- **Look at:** the original's ball task `Mjlab-BallKick-Flat-MicroDuck` in `src/mjlab_microduck/tasks/` (battery model, not tuned for ours); `deploy/stomp.py`.
- **Needs:** laptop first, then robot.

### 20. Happy hop and bum bounce
- **What:** a tiny hop without leaving the ground: rise smoothly from a low squat so the body goes light for an instant, then settle. It reads as joy.
- **First step:** from squat depth and timing, work out how light the body gets; then try three gentle versions in the simulator.
- **Look at:** `deploy/stomp.py` and `deploy/play_sim.py`; vertical acceleration in logs (`acc_*`).
- **Needs:** laptop first, then robot.

### 21. Look at people, remember people
- **What:** the head followed a face in an early trial. Next: a small map of who is where around the table, turn to the speaker, greet someone seen before.
- **First step:** run a face tracker on a laptop camera and note where it loses the face.
- **Look at:** the camera and voice programs on the robot belong to another group: talk to them first; the early trial: ask the owner.
- **Needs:** laptop first.

### 22. Get up from any fall
- **What:** the duck gets up from its front. On its back or side it is stuck. Design the roll that brings it to its front, slowly and smoothly.
- **First step:** lay the simulated duck on its back and find by hand a slow sequence that rolls it over.
- **Look at:** `docs/getup.md`; tasks `Mjlab-GetUp-Flat-MicroDuck-NoBatt`; the get-up used on the robot today is another group's program.
- **Needs:** laptop; GPU if trained.

### 23. A stomp with a big beautiful curve
- **What:** the lifted foot goes up, forward, down: a square path. If it follows the body's own swing, turning a little at the hip, the paw draws one large smooth curve and the motors fight less. The first try slid in the simulator.
- **First step:** plot the foot's path for today's walk in 3D, then draw the curve you would want.
- **Look at:** `deploy/stomp.py`; hip-yaw variant on key `y` of `deploy/duck.sh walks` (simulator only so far); `deploy/play_sim.py`.
- **Needs:** laptop first.

## E. Deep ideas

For people who like an open question more than a to-do. These may not work.

### 24. A shape that says "stable"
- **What:** take the tilt sensor's three readings at each instant, put them on three axes, join them into a triangle. The hunch: when motion is stable, the triangle's area stays steady. If true, it is a very cheap "about to fall" signal.
- **First step:** compute that area over time for one good walk log and one fall log, and plot both.
- **Look at:** log columns `g_body_*`, `gyr_*`, `acc_*` in `robot_logs/*_full.csv`.
- **Needs:** laptop.

### 25. Scale the original's walk by physics
- **What:** our duck differs in size and weight from the original design. A pendulum twice as long swings slower by a known rule. Can such rules predict our duck's rhythm and step from the original's within about 20 %? Copy mechanisms, never the original's numbers.
- **First step:** list lengths and masses of both ducks (battery and no-battery models) and predict rhythm, step and sway by scaling.
- **Look at:** both model families in `src/mjlab_microduck/robot/microduck/` (with and without `_nobatt`); `robot/servo_specs.py`.
- **Needs:** laptop.

### 26. Open up the original brain
- **What:** the original design's trained brain walks well on its own body. Which parts of it mean "walking" and which mean "this particular body"? If we can tell, we might move the walk to our duck without retraining from zero.
- **First step:** load a trained policy, feed it a recorded walk, plot which inner units pulse with the step rhythm.
- **Look at:** `scripts/infer_policy.py`, `scripts/export.py`; the policy files: ask the owner (they are not in the repository and are not to be published).
- **Needs:** laptop.

### 27. Why do body waves happen?
- **What:** when the duck rocks, a wave runs through it: hips, trunk, head, each a little late. We do not want to fake that wave; we want to know why it appears, so a graceful walk can be derived from it.
- **First step:** from one rocking log, measure how late each part moves after the hips and draw it as a timeline.
- **Look at:** rocking runs in `robot_logs/` (compare `cmd_` and `q_` of hip roll and neck with `g_body_*`).
- **Needs:** laptop.
