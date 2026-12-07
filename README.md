# Robot Eval Bench

A test bench for a robot arm in MuJoCo. It asks one question of every controller: how often does it work, and what breaks when it doesn't?

![Reach success rates for each controller, with 95% confidence intervals](results/results.png)

I simulate a Franka Panda arm reaching for targets, run each controller through the same 200 seeded trials under imperfect conditions, record a dataset, check its quality, train a small neural network on it, and then test where that network stops working.

![The arm reaching four targets in a row](demo_reach.gif)

## What I found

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

## How a trial works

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
```

The classical results reproduce exactly. The learned results can differ by a few trials between machines, because training rounds slightly differently on different processors; the gap is largest outside the training area, where the network is guessing.

## Limits

- The task is reaching a point, not grasping. The target position is given as coordinates, with noise standing in for a camera; there is no vision.
- The learned controller is a small network that maps a target to joint angles in one shot. It is a way to exercise the evaluation pipeline, not a vision-language-action model.
- Everything is simulation. Nothing here has been tested on a physical arm.

## Tools

MuJoCo, Python, NumPy, pandas, PyTorch, Matplotlib. Arm model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Kritika Singh · [Portfolio](https://kritikasingh04.github.io/) · MIT License
