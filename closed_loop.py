"""Closed-loop control: a controller that keeps watching and correcting.

The earlier controllers chose their joint angles once and then stopped paying
attention. A closed-loop controller looks at where the hand is 50 times a
second and nudges the command towards the target every time.

Three controllers are compared on the same seeded trials:
    open-loop     inverse kinematics once, at the start
    closed-loop   classical feedback: steer the hand towards the target each step
    learned       a neural network trained to copy the closed-loop controller

and three situations:
    still target, moving target (it jumps mid-reach), no gravity compensation

Usage:
    python closed_loop.py --record     # record demonstrations from the classical controller
    python closed_loop.py --train      # train the learned closed-loop policy
    python closed_loop.py              # run the comparison
"""
import argparse
import os

import mujoco
import numpy as np

from reach import MODEL, TOLERANCE, solve_ik
from run_trials import (CAMERA_NOISE, MOTOR_VARIATION, WEIGHT_MODEL_ERROR, pick_target, wilson_interval)

CONTROL_EVERY = 10          # physics runs at 500 Hz; the controller acts at 50 Hz
RUN_SECONDS = 4.0
JUMP_TIME = 1.2             # when a moving target jumps
MAX_STEP = 0.012            # the furthest the hand is asked to move per control step (m)
GAIN = 0.35                 # fraction of the remaining distance to cover per step
POLICY_FILE = "closed_loop_policy.pt"
DEMO_FILE = "data/closed_loop_demos.npz"


def hand_jacobian(model, data):
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jac, None, model.body("hand").id)
    return jac[:, :7]


def feedback_step(model, data, target, damping=0.05):
    """Classical closed-loop control: the joint change that moves the hand towards the target."""
    error = target - data.body("hand").xpos
    step = GAIN * error
    size = np.linalg.norm(step)
    if size > MAX_STEP:
        step *= MAX_STEP / size
    J = hand_jacobian(model, data)
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), step)


def observe(data, target):
    """What the learned policy sees: the joint angles and the gap from hand to target."""
    return np.concatenate([data.qpos[:7], target - data.body("hand").xpos]).astype(np.float32)


class LearnedClosedLoop:
    def __init__(self):
        import torch
        from torch import nn
        self.torch = torch
        saved = torch.load(POLICY_FILE)
        self.net = nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7))
        self.net.load_state_dict(saved["weights"])
        self.net.eval()
        self.s = saved

    def step(self, obs):
        t = self.torch
        with t.no_grad():
            x = (t.tensor(obs) - self.s["in_mean"]) / self.s["in_std"]
            return (self.net(x) * self.s["out_std"] + self.s["out_mean"]).numpy().astype(np.float64)


def run_trial(model, defaults, seed, controller, moving=False, gravcomp=True, outside=False,
              policy=None, recorder=None):
    """One reach. Returns a dictionary describing what happened."""
    rng = np.random.default_rng(seed)
    target = pick_target(rng, outside)
    second_target = pick_target(rng, outside)
    # keep the jump modest: 8 to 20 cm from the first target
    direction = second_target - target
    direction *= rng.uniform(0.08, 0.20) / max(np.linalg.norm(direction), 1e-9)
    second_target = target + direction

    camera_error = rng.normal(0, CAMERA_NOISE, 3)
    motor_scale = rng.uniform(1 - MOTOR_VARIATION, 1 + MOTOR_VARIATION, 7)
    weight_belief = rng.uniform(1 - WEIGHT_MODEL_ERROR, 1 + WEIGHT_MODEL_ERROR)
    model.actuator_gainprm[:7, 0] = defaults["gain"][:7] * motor_scale
    model.actuator_biasprm[:7, 1] = defaults["bias"][:7] * motor_scale

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    low, high = model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1]

    true_target = target
    command = data.ctrl[:7].copy()
    if controller == "open-loop":
        command = solve_ik(model, data, target + camera_error)     # decided once, never revisited

    step = 0
    while data.time < RUN_SECONDS:
        if moving and data.time >= JUMP_TIME:
            true_target = second_target
        if step % CONTROL_EVERY == 0 and controller != "open-loop":
            seen = true_target + camera_error
            if controller == "closed-loop":
                change = feedback_step(model, data, seen)
            else:
                change = policy.step(observe(data, seen))
            if recorder is not None:
                recorder(observe(data, seen), feedback_step(model, data, seen))
            command = np.clip(command + change, low, high)
        data.ctrl[:7] = np.clip(command, low, high)
        mujoco.mj_step1(model, data)
        if gravcomp:
            data.qfrc_applied[:7] = weight_belief * data.qfrc_bias[:7]
        mujoco.mj_step2(model, data)
        step += 1

    error = np.linalg.norm(true_target - data.body("hand").xpos)
    reachable = solve_ik(model, data, true_target, return_error=True)[1] < 0.005
    return {"seed": seed, "error_mm": error * 1000, "success": error <= TOLERANCE, "reachable": reachable}


def get_defaults(model):
    return {"gain": model.actuator_gainprm[:, 0].copy(), "bias": model.actuator_biasprm[:, 1].copy()}


def record(model, defaults, episodes):
    """Demonstrations from the classical closed-loop controller, half with a moving target."""
    obs, act = [], []
    print(f"Recording {episodes} demonstrations ...")
    for i in range(episodes):
        run_trial(model, defaults, 7 * 100000 + i, "closed-loop", moving=i % 2 == 0,
                  recorder=lambda o, a: (obs.append(o), act.append(a)))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} done")
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(DEMO_FILE, obs=np.array(obs, np.float32), act=np.array(act, np.float32))
    print(f"Saved {len(obs):,} (observation, action) pairs to {DEMO_FILE}")


def train():
    import torch
    from torch import nn
    torch.manual_seed(0)
    demos = np.load(DEMO_FILE)
    x, y = torch.tensor(demos["obs"]), torch.tensor(demos["act"])
    n_val = len(x) // 10
    order = torch.randperm(len(x))
    val, tr = order[:n_val], order[n_val:]
    in_mean, in_std = x[tr].mean(0), x[tr].std(0).clamp(min=1e-6)
    out_mean, out_std = y[tr].mean(0), y[tr].std(0).clamp(min=1e-6)
    xs, ys = (x - in_mean) / in_std, (y - out_mean) / out_std
    net = nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7))
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    print(f"Training on {len(tr):,} examples ...")
    for epoch in range(1, epochs + 1):
        net.train()
        shuffled = tr[torch.randperm(len(tr))]
        for i in range(0, len(shuffled), 512):
            batch = shuffled[i:i + 512]
            optimiser.zero_grad()
            nn.functional.mse_loss(net(xs[batch]), ys[batch]).backward()
            optimiser.step()
        scheduler.step()
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(net(xs[val]), ys[val]).item()
            print(f"  epoch {epoch}   held-out loss {v:.4f}")
    torch.save({"weights": net.state_dict(), "in_mean": in_mean, "in_std": in_std,
                "out_mean": out_mean, "out_std": out_std}, POLICY_FILE)
    print(f"Saved {POLICY_FILE}")


def compare(model, defaults, trials, seed):
    import csv
    policy = LearnedClosedLoop() if os.path.exists(POLICY_FILE) else None
    controllers = ["open-loop", "closed-loop"] + (["learned"] if policy else [])
    situations = [
        ("still target",            dict(moving=False, gravcomp=True,  outside=False)),
        ("moving target",           dict(moving=True,  gravcomp=True,  outside=False)),
        ("no gravity compensation", dict(moving=False, gravcomp=False, outside=False)),
        ("outside training area",   dict(moving=False, gravcomp=True,  outside=True)),
    ]
    print(f"{trials} seeded trials per cell. Success rate, counted over targets the arm can reach.")
    print(f"  {'situation':<26}" + "".join(f"{c:>16}" for c in controllers))
    rows = []
    for name, kwargs in situations:
        line = f"  {name:<26}"
        for c in controllers:
            results = [run_trial(model, defaults, seed * 100000 + i, c, policy=policy, **kwargs) for i in range(trials)]
            ok = [r for r in results if r["reachable"]]
            passed = sum(r["success"] for r in ok)
            low, high = wilson_interval(passed, len(ok))
            median = np.median([r["error_mm"] for r in ok])
            line += f"{passed / len(ok):>15.1%} "
            rows.append({"situation": name, "controller": c, "passed": passed, "reachable": len(ok),
                         "success_rate": round(passed / len(ok), 4), "ci_low": round(low, 4),
                         "ci_high": round(high, 4), "median_error_mm": round(float(median), 2)})
        print(line)
    os.makedirs("results", exist_ok=True)
    with open("results/closed_loop.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved results/closed_loop.csv (with confidence intervals and median errors)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(MODEL)
    defaults = get_defaults(model)
    if args.record:
        record(model, defaults, args.episodes)
    elif args.train:
        train()
    else:
        compare(model, defaults, args.trials, args.seed)


if __name__ == "__main__":
    main()
