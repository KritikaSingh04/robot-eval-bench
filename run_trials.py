"""Step 4: the test bench.

Runs the reach task many times. Every trial gets its own random target and
its own imperfect conditions, all drawn from one seed so any trial can be
replayed exactly. Results go to trials.csv, one row per trial.

Usage:
    python run_trials.py                 # 200 realistic trials, seed 42
    python run_trials.py --ideal         # perfect camera and motors
    python run_trials.py --gravcomp      # add gravity compensation
    python run_trials.py --gravcomp --policy learned   # use the neural network
    python run_trials.py --gravcomp --targets outside  # targets beyond the training area
    python run_trials.py --trials 500 --seed 7
"""
import argparse
import csv
import time

import mujoco
import numpy as np

from reach import MODEL, TOLERANCE, solve_ik

# Where targets may appear (metres). Some corners are out of reach on purpose.
WORKSPACE_LOW = np.array([0.25, -0.45, 0.10])
WORKSPACE_HIGH = np.array([0.75, 0.45, 0.70])

# A wider box, used to test targets the learned controller never trained on.
WIDE_LOW = np.array([0.05, -0.65, 0.10])
WIDE_HIGH = np.array([0.80, 0.65, 0.90])

CAMERA_NOISE = 0.004      # the camera misjudges the target by about 4 mm
MOTOR_VARIATION = 0.15    # each motor is up to 15% weaker or stronger
WEIGHT_MODEL_ERROR = 0.10 # the robot's idea of its own weight is up to 10% off
RUN_SECONDS = 3.0


def wilson_interval(passed, total, z=1.96):
    """95% confidence interval for a success rate."""
    if total == 0:
        return 0.0, 0.0
    p = passed / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def pick_target(rng, outside):
    """A random target. With outside=True it lies in the wide box but NOT in the training box."""
    if not outside:
        return rng.uniform(WORKSPACE_LOW, WORKSPACE_HIGH)
    while True:
        target = rng.uniform(WIDE_LOW, WIDE_HIGH)
        inside = np.all((target >= WORKSPACE_LOW) & (target <= WORKSPACE_HIGH))
        if not inside:
            return target


def run_trial(model, base_gain, base_bias, seed, realistic, gravcomp=False, recorder=None, policy=None,
              outside=False):
    """One reach attempt. Returns a dictionary describing what happened."""
    rng = np.random.default_rng(seed)
    target = pick_target(rng, outside)

    # Imperfections for this trial
    camera_error = rng.normal(0, CAMERA_NOISE, 3) if realistic else np.zeros(3)
    motor_scale = rng.uniform(1 - MOTOR_VARIATION, 1 + MOTOR_VARIATION, 7) if realistic else np.ones(7)
    weight_belief = rng.uniform(1 - WEIGHT_MODEL_ERROR, 1 + WEIGHT_MODEL_ERROR) if realistic else 1.0
    model.actuator_gainprm[:7, 0] = base_gain[:7] * motor_scale
    model.actuator_biasprm[:7, 1] = base_bias[:7] * motor_scale

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    # The robot only knows where the camera says the target is.
    seen_target = target + camera_error
    joint_goal, ik_error = solve_ik(model, data, seen_target, return_error=True)
    if policy is not None:
        # The neural network chooses the joint angles instead of the maths.
        # (The maths result is kept only to label targets that are out of reach.)
        joint_goal = policy.joint_goal(seen_target)
    low, high = model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1]
    data.ctrl[:7] = np.clip(joint_goal, low, high)

    step = 0
    while data.time < RUN_SECONDS:
        if recorder is not None and step % 10 == 0:   # 50 samples per second
            recorder(data, seen_target)
        step += 1
        mujoco.mj_step1(model, data)              # work out the forces of gravity and motion
        if gravcomp:
            # Feed the motors the force needed to hold the arm's weight,
            # using the robot's (slightly wrong) idea of how heavy it is.
            data.qfrc_applied[:7] = weight_belief * data.qfrc_bias[:7]
        mujoco.mj_step2(model, data)              # apply everything and move time forward

    hand = data.body("hand").xpos.copy()
    error = np.linalg.norm(target - hand)      # measured against the TRUE target
    speed = np.linalg.norm(data.qvel[:7])

    # Judge by what actually happened first: if the hand got there, it got there.
    if error <= TOLERANCE:
        outcome = "reached"
    elif ik_error > 0.005:
        outcome = "out of reach"
    elif speed > 0.05:
        outcome = "still moving"
    else:
        outcome = "missed"

    return {
        "seed": seed,
        "target_x": target[0], "target_y": target[1], "target_z": target[2],
        "hand_x": hand[0], "hand_y": hand[1], "hand_z": hand[2],
        "error_mm": error * 1000,
        "camera_error_mm": np.linalg.norm(camera_error) * 1000,
        "weakest_motor": motor_scale.min(),
        "weight_belief": weight_belief,
        "controller": "gravity compensation" if gravcomp else "position only",
        "policy": "learned" if policy is not None else "classical",
        "targets": "outside training area" if outside else "training area",
        "distance_from_base_m": np.linalg.norm(target[:2]),
        "success": outcome == "reached",
        "outcome": outcome,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ideal", action="store_true", help="perfect camera and motors")
    parser.add_argument("--gravcomp", action="store_true", help="add gravity compensation")
    parser.add_argument("--policy", choices=["classical", "learned"], default="classical",
                        help="classical = inverse kinematics, learned = neural network")
    parser.add_argument("--targets", choices=["inside", "outside"], default="inside",
                        help="inside = the usual area, outside = beyond where the network trained")
    parser.add_argument("--out", default=None, help="file to save to (chosen automatically if not given)")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL)
    base_gain = model.actuator_gainprm[:, 0].copy()
    base_bias = model.actuator_biasprm[:, 1].copy()

    mode = "ideal" if args.ideal else "realistic"
    controller = "gravcomp" if args.gravcomp else "position"
    policy = None
    if args.policy == "learned":
        from policy import LearnedPolicy
        policy = LearnedPolicy()
    if args.out is None:
        suffix = "_learned" if policy is not None else ""
        suffix += "_outside" if args.targets == "outside" else ""
        args.out = f"trials_{mode}_{controller}{suffix}.csv"
    print(f"Running {args.trials} {mode} trials, controller: {controller}, policy: {args.policy}, "
          f"targets: {args.targets} (seed {args.seed}) ...")
    start = time.time()
    rows = []
    for i in range(args.trials):
        rows.append(run_trial(model, base_gain, base_bias, args.seed * 100000 + i, not args.ideal, args.gravcomp, policy=policy,
                              outside=args.targets == "outside"))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} done")
    elapsed = time.time() - start

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})

    passed = sum(r["success"] for r in rows)
    low, high = wilson_interval(passed, len(rows))
    print()
    print(f"Success rate: {passed}/{len(rows)} = {passed / len(rows):.1%}   (95% CI {low:.1%} to {high:.1%})")
    print("Outcomes:")
    for name in ["reached", "missed", "out of reach", "still moving"]:
        count = sum(r["outcome"] == name for r in rows)
        if count:
            print(f"  {name:<13} {count}")
    reachable = [r["error_mm"] for r in rows if r["outcome"] in ("reached", "missed")]
    if reachable:
        print(f"Error on reachable targets: median {np.median(reachable):.1f} mm, 95th percentile {np.percentile(reachable, 95):.1f} mm")
    print(f"Took {elapsed:.1f} s. Saved every trial to {args.out}")


if __name__ == "__main__":
    main()
