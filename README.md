# Robot Eval Bench

A test bench for a robot arm in MuJoCo. It asks one question of every controller: how often does it work, and what breaks when it doesn't?

![Reach success rates for each controller, with 95% confidence intervals](results/results.png)

I simulate a Franka Panda arm on two tasks, reaching a point and picking up a cube, and run every controller through the same seeded trials under imperfect conditions. Along the way I record a dataset, check its quality, train policies and a world model on it, add a camera, compare open-loop with closed-loop control, and repeat the test on a second arm. Each section reports where that part stops working.

![The arm reaching four targets in a row](demo_reach.gif)

## What I found: reaching

**1. Gravity was the main cause of misses.** With plain position control the arm sags a few millimetres under its own weight, because the motors only push when there is an error. Feeding the motors the gravity force directly (gravity compensation) took success from 75.0% to 98.0% in ideal conditions and from 53.5% to 87.0% in realistic ones.

**2. A learned controller matched the classical one, but only where it trained.** A small neural network trained on 2,636 recorded reaches scored 86.5% against 87.0% for inverse kinematics on targets inside its training area: a tie. On targets outside that area it fell to 22.5%, while the classical controller still reached 88% of the targets the arm could physically get to.

![Classical and learned controllers reaching for the same target outside the training area: the classical one arrives, the learned one misses](demo_outside.gif)

**3. Testing only on familiar targets would have hidden this.** Inside the training area the two controllers are indistinguishable. The difference only appears when the test set goes beyond the training data.

| Conditions | Controller | Policy | Targets | Success | 95% CI |
|---|---|---|---|---|---|
| Ideal | Position only | Classical | Inside | 150/200 (75.0%) | 68.6% to 80.5% |
| Realistic | Position only | Classical | Inside | 107/200 (53.5%) | 46.6% to 60.3% |
| Ideal | Gravity compensation | Classical | Inside | 196/200 (98.0%) | 95.0% to 99.2% |
| Realistic | Gravity compensation | Classical | Inside | 174/200 (87.0%) | 81.6% to 91.0% |
| Realistic | Gravity compensation | Learned | Inside | 173/200 (86.5%) | 81.1% to 90.6% |
| Realistic | Gravity compensation | Classical | Outside | 136/200 (68.0%) | 61.2% to 74.1% |
| Realistic | Gravity compensation | Learned | Outside | 45/200 (22.5%) | 17.3% to 28.8% |

46 of the 200 outside targets are beyond the arm's reach, which is why the classical controller scores 68% there. The full table, with error sizes, is in [results/RESULTS.md](results/RESULTS.md).

The animations show single reaches with a perfect camera and motors, so the classical controller lands exactly; the numbers in the table come from the noisy trials.

## What I found: pick and place

The arm grasps a 4 cm cube at a random position and angle, carries it, and sets it down in a marked zone. Each trial varies the cube's mass and friction, the motors, and what the robot believes about the cube's position.

![The arm picking up a cube and placing it in the green zone](pick_place.gif)

**4. Gripping a rotated cube by its corners drops it.** Coming straight down without turning the wrist, the arm dropped or failed to grip about one cube in five, mostly cubes rotated more than about 30 degrees. Turning the gripper to match the cube's faces fixed it.

| Conditions | Gripper not aligned | Gripper aligned |
|---|---|---|
| Ideal | 158/200 (79.0%) | 200/200 (100%) |
| Realistic | 170/200 (85.0%) | 198/200 (99.0%) |

**5. The gripper has a payload limit near 125 g.** Sweeping the cube's mass, with 40 trials per mass:

| Cube mass | 100 g | 125 g | 150 g | 175 g | 200 g | 250 g |
|---|---|---|---|---|---|---|
| Success | 100% | 82% | 48% | 20% | 5% | 0% |

This simulated gripper squeezes with about 1 N per finger, so friction cannot hold a heavier cube.

## What I found: vision

An overhead camera replaces the assumed position noise. The robot finds the cube's position and angle from the image using colour thresholding and the pinhole camera model.

![The overhead camera's view, with the detected cube marked](camera_view.png)

**6. A misplaced camera gives a steady error, and calibration removes it.** In realistic mode the camera is mounted 15 mm and 10 mm away from where the robot believes it is. Every estimate is then off by the same 18 mm in the same direction. Fitting a correction from 60 cubes at known positions brings the error to 0.1 mm.

| | Before calibration | After calibration |
|---|---|---|
| Position error (median) | 18.0 mm | 0.1 mm |
| Pick-and-place success | 158/200 (79.0%) | 195/200 (97.5%) |

Building the detector surfaced three bugs: the cube overexposed to yellow under bright light and vanished from the colour rule; the cube's visible side faces pulled the estimate about 3 mm sideways; and a half-pixel indexing error left a steady 0.7 mm offset.

## What I found: world model

A network trained on the recorded reaches predicts the arm's next state from its current state and motor command. Chaining its predictions imagines a whole reach without the simulator.

![World model hand-position error over a three-second imagined reach](world_model.png)

**7. It imagines a full reach to within about 2 mm, and is least accurate while the arm moves fastest.** On 450 episodes it never saw, the median error peaks at 9.2 mm about 0.18 s in, then settles to 2.1 mm by the end of the reach. A predictor that assumes the arm stays still is off by 400 mm.

**8. Its verdict on success is close but not reliable.** Judged from imagination alone, the success rate comes out at 83.8% against a real 91.3%; its verdicts agree with the simulator on 89.3% of episodes and it catches 32 of 39 real failures. Success depends on a margin of a few millimetres and on motor strength the model cannot observe, so a world model has to be checked against the real thing before its verdicts are trusted.

## What I found: closed-loop control

The controllers above choose their joint angles once. A closed-loop controller checks where the hand is 50 times a second and keeps steering it towards the target. I built a classical one, then trained a network to copy it from 1,000 demonstrations.

![Open-loop and closed-loop controllers when the target jumps mid-reach: the open-loop arm goes to the old position, the closed-loop arm follows](demo_moving_target.gif)

**9. On a still target feedback changes nothing; on a moving one it is the difference between 0% and 86%.** Success over reachable targets, 200 seeded trials per cell:

| Situation | Open-loop | Closed-loop (classical) | Closed-loop (learned) |
|---|---|---|---|
| Still target | 85.8% | 85.3% | 85.8% |
| Target jumps mid-reach | 0.0% | 85.9% | 87.5% |
| No gravity compensation | 54.3% | 85.3% | 85.3% |
| Targets outside training area | 86.9% | 87.6% | 78.4% |

Feedback also removes the gravity sag without any model of gravity, because the controller keeps pushing until the hand arrives.

**10. A learned policy generalises far better when it is built around feedback.** The one-shot network scored 22.5% outside its training area. The closed-loop network scores 78.4% there. The first memorised which joint angles go with which target; the second learned which way to move given the gap between hand and target, a rule that holds anywhere.

All three controllers level off near 86% for the same reason: the camera misjudges the target by a few millimetres, and no controller can correct a target it was told wrongly.

## What I found: a second arm

The same test, with no robot-specific code, runs on a UR5e: six joints where the Panda has seven, a different shape and softer motors.

![A UR5e arm reaching three targets with closed-loop control](demo_ur5e.gif)

**11. Every finding repeats on a different robot.** Success over 200 seeded trials, median error in brackets:

| Test | Franka Panda | UR5e |
|---|---|---|
| Open-loop, position only | 66.5% (8.0 mm) | 53.0% (9.7 mm) |
| Open-loop, gravity compensation | 92.0% (6.4 mm) | 86.0% (6.3 mm) |
| Closed-loop, position only | 92.0% (6.4 mm) | 87.0% (6.4 mm) |
| Open-loop, moving target | 0.0% | 0.0% |
| Closed-loop, moving target | 92.0% | 85.0% |

The UR5e sags more under position control because its motors are less stiff and it carries more moving mass. Targets here are drawn from random poses near each arm's home position, so the Panda's numbers differ from the tables above.

Before testing, the script compares the two robots' conventions. Units, gravity and time step match, so errors are comparable. Two things do not: the joint counts, so a policy trained on one arm's joint angles cannot run on the other, and the direction each arm faces (+x for the Panda, +y for the UR5e), so a target area defined for one would be misplaced for the other.

## How a reach trial works

1. A seed picks a random target and that trial's imperfections.
2. A simulated camera reports the target, about 4 mm off.
3. The controller chooses seven joint angles: by inverse kinematics, or by the neural network.
4. The motors, each up to 15% stronger or weaker than nominal, drive there while MuJoCo runs the physics for 3 seconds.
5. The hand's final position is compared with the true target. Within 10 mm is a success.

Every trial comes from its seed, so any result can be reproduced exactly. With gravity compensation on, the robot's estimate of its own weight is also up to 10% wrong.

## The pipeline

| Step | Script | What it does |
|---|---|---|
| Reach once | `reach.py` | Inverse kinematics (damped least squares on the Jacobian), one reach, saves a replay |
| Test bench | `run_trials.py` | Seeded batch trials, outcome labels, success rate with Wilson 95% interval |
| Record data | `record_episodes.py` | 3,000 episodes at 50 Hz: joint angles, speeds, hand position, target, commands |
| Check data | `check_dataset.py` | Eight quality checks that must pass before training |
| Train | `train_policy.py` | Behaviour cloning on successful episodes only; 15% held out |
| Report | `make_report.py` | Reruns all seven experiments and builds the chart and table |
| Demo | `make_demo.py` | Renders the two animations on this page |
| Pick and place | `pick_place.py` | Grasp, carry and place a cube; gripper alignment; payload sweep; optional camera |
| Vision | `vision.py` | Overhead camera, cube detector, perception error test, calibration |
| World model | `world_model.py` | Trains a next-state predictor on the dataset and tests imagined reaches |
| Closed loop | `closed_loop.py` | Classical and learned feedback controllers; moving targets; comparison with open-loop |
| Second arm | `second_arm.py` | Robot-agnostic bench on the Panda and a UR5e, with a conventions check |
| More demos | `make_demo2.py` | Renders the moving-target and UR5e animations |

### The data checks

No missing values; every episode the same length; timestamps evenly spaced at 50 Hz; joint angles within the robot's limits (radians); commands within motor range; positions plausible in metres; success labels consistent with the recorded outcome; targets spread across the workspace.

These checks caught a real bug. An episode where the hand finished 6.6 mm from its target was labelled "out of reach", because the code judged the plan before the outcome. It would have been dropped from the training data as a failure.

## Run it yourself

```bash
git clone https://github.com/KritikaSingh04/robot-eval-bench.git
cd robot-eval-bench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# the arm model (Franka Panda from MuJoCo Menagerie, about 36 MB)
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set franka_emika_panda && cd ..

python reach.py                              # one reach
python run_trials.py --gravcomp              # 200 trials
python record_episodes.py --episodes 3000    # build the dataset
python check_dataset.py                      # 8 checks
python train_policy.py                       # train the network
python make_report.py                        # all results and the chart
python make_demo.py                          # the two animations

python pick_place.py --align --trials 200    # pick and place
python pick_place.py --align --sweep         # payload limit
python vision.py --calibrate --scenes 60     # calibrate the camera
python pick_place.py --align --vision --trials 200
python world_model.py                        # train and test the world model

python closed_loop.py --record               # demonstrations from the feedback controller
python closed_loop.py --train
python closed_loop.py                        # open-loop vs closed-loop vs learned

cd mujoco_menagerie && git sparse-checkout add universal_robots_ur5e && cd ..
python second_arm.py                         # the same bench on a UR5e
```

The classical results reproduce exactly (vision results can shift by a trial, since rendering differs between graphics hardware). The learned results can differ by a few trials between machines, because training rounds slightly differently on different processors; the gap is largest outside the training area, where the network is guessing.

## Limits

- Pick and place uses one cube on an empty table. The vision is classical colour detection with a single known object; there is no clutter and no learned perception.
- The learned policies are small networks trained by copying a classical controller, and they cover reaching only. They exercise the evaluation pipeline; they are not vision-language-action models.
- The world model predicts joint states for the reach task. It does not model contact or the cube.
- Everything is simulation. Nothing here has been tested on a physical arm.

## Tools

MuJoCo, Python, NumPy, pandas, PyTorch, Matplotlib. Arm model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Kritika Singh · [Portfolio](https://kritikasingh04.github.io/) · MIT License
