"""Step 6a: record a dataset of robot episodes.

Runs the reach task with the gravity-compensated controller and records
what the robot sensed and did, 50 times a second. This is the raw material
a learned controller trains on.

Output:
    data/steps.parquet     one row per moment in time (the trajectories)
    data/episodes.csv      one row per episode (target, outcome, conditions)

Usage:
    python record_episodes.py                # 500 episodes
    python record_episodes.py --episodes 1000
"""
import argparse
import os

import mujoco
import numpy as np
import pandas as pd

from reach import MODEL
from run_trials import run_trial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(MODEL)
    base_gain = model.actuator_gainprm[:, 0].copy()
    base_bias = model.actuator_biasprm[:, 1].copy()
    hand = model.body("hand").id

    steps, episodes = [], []
    print(f"Recording {args.episodes} episodes ...")
    for episode in range(args.episodes):
        rows = []

        def recorder(data, seen_target):
            row = {"episode": episode, "t": round(data.time, 4)}
            for j in range(7):
                row[f"q{j + 1}"] = data.qpos[j]          # joint angle (rad)
            for j in range(7):
                row[f"dq{j + 1}"] = data.qvel[j]         # joint speed (rad/s)
            for k, axis in enumerate("xyz"):
                row[f"hand_{axis}"] = data.xpos[hand][k]  # hand position (m)
            for k, axis in enumerate("xyz"):
                row[f"target_{axis}"] = seen_target[k]    # where the camera saw the target (m)
            for j in range(7):
                row[f"action{j + 1}"] = data.ctrl[j]      # commanded joint angle (rad)
            rows.append(row)

        result = run_trial(model, base_gain, base_bias, args.seed * 100000 + episode,
                           realistic=True, gravcomp=True, recorder=recorder)
        result["episode"] = episode
        result["n_steps"] = len(rows)
        steps.extend(rows)
        episodes.append(result)
        if (episode + 1) % 100 == 0:
            print(f"  {episode + 1} done")

    os.makedirs("data", exist_ok=True)
    steps_df = pd.DataFrame(steps)
    episodes_df = pd.DataFrame(episodes)
    steps_df.to_parquet("data/steps.parquet", index=False)
    episodes_df.to_csv("data/episodes.csv", index=False)

    print()
    print(f"Saved {len(steps_df):,} time steps from {len(episodes_df)} episodes.")
    print(f"Successful episodes: {int(episodes_df.success.sum())} ({episodes_df.success.mean():.1%})")
    print("Files: data/steps.parquet, data/episodes.csv")


if __name__ == "__main__":
    main()
