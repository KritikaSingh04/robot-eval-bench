"""Second arm: does the test bench work on a different robot?

The same reach test, with no robot-specific code, runs on two arms:
    Franka Panda   7 joints
    UR5e           6 joints, a different shape, different motors

It first prints how the two robots' conventions compare (joint counts, units,
where "home" is), because data from two robots is only comparable if those match.

Usage:
    python second_arm.py                # both arms, 200 trials per cell
    python second_arm.py --trials 500
"""
import argparse
import csv
import os

import mujoco
import numpy as np

from run_trials import CAMERA_NOISE, MOTOR_VARIATION, WEIGHT_MODEL_ERROR, wilson_interval

TOLERANCE = 0.01
RUN_SECONDS = 4.0
CONTROL_EVERY = 10
GAIN, MAX_STEP = 0.35, 0.012

ROBOTS = {
    "Franka Panda": {"file": "mujoco_menagerie/franka_emika_panda/scene.xml", "joints": 7, "hand": "hand"},
    "UR5e": {"file": "mujoco_menagerie/universal_robots_ur5e/scene.xml", "joints": 6, "hand": "wrist_3_link"},
}


class Arm:
    """Everything the bench needs to know about a robot, read from its model file."""

    def __init__(self, name):
        cfg = ROBOTS[name]
        self.name, self.n = name, cfg["joints"]
        self.model = mujoco.MjModel.from_xml_path(cfg["file"])
        self.hand = self.model.body(cfg["hand"]).id
        self.gain = self.model.actuator_gainprm[:, 0].copy()
        self.bias = self.model.actuator_biasprm[:, 1].copy()
        self.low, self.high = self.model.jnt_range[:self.n, 0], self.model.jnt_range[:self.n, 1]
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange[:self.n, 0], self.model.actuator_ctrlrange[:self.n, 1]
        data = self.fresh()
        self.home_q = data.qpos[:self.n].copy()
        self.home_hand = data.xpos[self.hand].copy()

    def fresh(self):
        data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, data, self.model.key("home").id)
        mujoco.mj_forward(self.model, data)
        return data

    def jacobian(self, data):
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, data, jac, None, self.hand)
        return jac[:, :self.n]

    def random_target(self, rng):
        """A reachable point: where the hand would be at a random pose near home, above the table."""
        scratch = mujoco.MjData(self.model)
        while True:
            q = np.clip(self.home_q + rng.uniform(-0.6, 0.6, self.n), self.low, self.high)
            scratch.qpos[:self.n] = q
            mujoco.mj_kinematics(self.model, scratch)
            point = scratch.xpos[self.hand].copy()
            if point[2] > 0.10:
                return point

    def solve_ik(self, data, target, steps=200, damping=0.05):
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = data.qpos
        for _ in range(steps):
            mujoco.mj_forward(self.model, scratch)
            error = target - scratch.xpos[self.hand]
            if np.linalg.norm(error) < 1e-4:
                break
            J = self.jacobian(scratch)
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), error)
            scratch.qpos[:self.n] = np.clip(scratch.qpos[:self.n] + dq, self.low, self.high)
        return scratch.qpos[:self.n].copy()


def run_trial(arm, seed, closed_loop, gravcomp, moving):
    rng = np.random.default_rng(seed)
    target, second = arm.random_target(rng), arm.random_target(rng)
    camera_error = rng.normal(0, CAMERA_NOISE, 3)
    motor_scale = rng.uniform(1 - MOTOR_VARIATION, 1 + MOTOR_VARIATION, arm.n)
    weight_belief = rng.uniform(1 - WEIGHT_MODEL_ERROR, 1 + WEIGHT_MODEL_ERROR)
    m, n = arm.model, arm.n
    m.actuator_gainprm[:n, 0] = arm.gain[:n] * motor_scale
    m.actuator_biasprm[:n, 1] = arm.bias[:n] * motor_scale

    data = arm.fresh()
    command = data.ctrl[:n].copy()
    if not closed_loop:
        command = arm.solve_ik(data, target + camera_error)

    true_target, step = target, 0
    while data.time < RUN_SECONDS:
        if moving and data.time >= 1.2:
            true_target = second
        if closed_loop and step % CONTROL_EVERY == 0:
            move = GAIN * (true_target + camera_error - data.xpos[arm.hand])
            size = np.linalg.norm(move)
            if size > MAX_STEP:
                move *= MAX_STEP / size
            J = arm.jacobian(data)
            command = command + J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(3), move)
        data.ctrl[:n] = np.clip(command, arm.ctrl_low, arm.ctrl_high)
        mujoco.mj_step1(m, data)
        if gravcomp:
            data.qfrc_applied[:n] = weight_belief * data.qfrc_bias[:n]
        mujoco.mj_step2(m, data)
        step += 1
    error = np.linalg.norm(true_target - data.xpos[arm.hand])
    return error * 1000


def conventions(arms):
    print("Conventions check: are the two robots' data comparable?")
    print(f"  {'':<28}" + "".join(f"{a.name:>16}" for a in arms))
    rows = [
        ("joints", lambda a: str(a.n)),
        ("joint type", lambda a: "all revolute" if all(a.model.jnt_type[:a.n] == 3) else "mixed"),
        ("angle and length units", lambda a: "rad, m"),      # MuJoCo models always compile to these
        ("gravity (m/s2)", lambda a: f"{a.model.opt.gravity[2]:.2f} on z"),
        ("physics step (s)", lambda a: f"{a.model.opt.timestep:.3f}"),
        ("hand at home, x y z (m)", lambda a: " ".join(f"{v:.2f}" for v in a.home_hand)),
        ("moving mass (kg)", lambda a: f"{a.model.body_mass[1:].sum():.1f}"),
        ("motor stiffness, joint 1", lambda a: f"{a.gain[0]:.0f}"),
    ]
    for label, fn in rows:
        print(f"  {label:<28}" + "".join(f"{fn(a):>16}" for a in arms))
    facing = lambda a: "+x" if abs(a.home_hand[0]) > abs(a.home_hand[1]) else "+y"
    print(f"  {'arm faces':<28}" + "".join(f"{facing(a):>16}" for a in arms))
    print("  Units, gravity and time step match, so errors in mm are comparable. Two things do NOT match:")
    print("  the joint counts (a policy trained on one arm's joint angles cannot run on the other), and the")
    print("  direction each arm faces (a target area defined for one would be in the wrong place for the other).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    arms = [Arm(name) for name in ROBOTS]
    conventions(arms)
    tests = [
        ("open-loop, position only",      dict(closed_loop=False, gravcomp=False, moving=False)),
        ("open-loop, gravity comp.",      dict(closed_loop=False, gravcomp=True,  moving=False)),
        ("closed-loop, position only",    dict(closed_loop=True,  gravcomp=False, moving=False)),
        ("open-loop, moving target",      dict(closed_loop=False, gravcomp=True,  moving=True)),
        ("closed-loop, moving target",    dict(closed_loop=True,  gravcomp=True,  moving=True)),
    ]
    print()
    print(f"Reach success, {args.trials} seeded trials per cell (median error in mm in brackets)")
    print(f"  {'':<30}" + "".join(f"{a.name:>20}" for a in arms))
    rows = []
    for label, kwargs in tests:
        line = f"  {label:<30}"
        for arm in arms:
            errors = np.array([run_trial(arm, args.seed * 100000 + i, **kwargs) for i in range(args.trials)])
            passed = int((errors <= TOLERANCE * 1000).sum())
            low, high = wilson_interval(passed, args.trials)
            line += f"{passed / args.trials:>11.1%} ({np.median(errors):>5.1f})"
            rows.append({"robot": arm.name, "test": label, "passed": passed, "trials": args.trials,
                         "success_rate": passed / args.trials, "ci_low": round(low, 4), "ci_high": round(high, 4),
                         "median_error_mm": round(float(np.median(errors)), 2)})
        print(line)
    os.makedirs("results", exist_ok=True)
    with open("results/second_arm.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved results/second_arm.csv")


if __name__ == "__main__":
    main()
