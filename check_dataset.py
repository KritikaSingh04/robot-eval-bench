"""Step 6b: data-quality checks for the recorded dataset.

A learned controller is only as good as its data, so nothing gets trained
until these pass. Same idea as the quality checks in a data warehouse.

Usage:
    python check_dataset.py
"""
import sys

import mujoco
import numpy as np
import pandas as pd

from reach import MODEL, TOLERANCE

steps = pd.read_parquet("data/steps.parquet")
episodes = pd.read_csv("data/episodes.csv")
model = mujoco.MjModel.from_xml_path(MODEL)

results = []


def check(name, passed, detail):
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")


# 1. Nothing missing or infinite
numeric = steps.select_dtypes("number")
bad = int((~np.isfinite(numeric)).sum().sum())
check("No missing or infinite values", bad == 0, f"{bad} bad values in {numeric.size:,}")

# 2. Every episode is complete and the same length
lengths = steps.groupby("episode").size()
check("Every episode has the same number of steps",
      lengths.nunique() == 1 and len(lengths) == len(episodes),
      f"{len(lengths)} episodes, {lengths.min()} to {lengths.max()} steps each")

# 3. Time moves forward in even steps (50 Hz)
dt = steps.groupby("episode").t.diff().dropna()
check("Timestamps are evenly spaced at 50 Hz", bool(np.allclose(dt, 0.02, atol=1e-6)),
      f"gap between samples {dt.min():.4f} to {dt.max():.4f} s")

# 4. Joint angles stay inside the robot's physical limits
q = steps[[f"q{j}" for j in range(1, 8)]].to_numpy()
low, high = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
outside = int(((q < low - 1e-3) | (q > high + 1e-3)).sum())
check("Joint angles within limits (radians)", outside == 0, f"{outside} readings outside limits")

# 5. Commands stay inside what the motors accept
a = steps[[f"action{j}" for j in range(1, 8)]].to_numpy()
c_low, c_high = model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1]
outside = int(((a < c_low - 1e-6) | (a > c_high + 1e-6)).sum())
check("Commands within motor range", outside == 0, f"{outside} commands out of range")

# 6. Units look like metres: this arm cannot reach further than about 1.2 m from its base
reach = np.linalg.norm(steps[["hand_x", "hand_y", "hand_z"]].to_numpy(), axis=1).max()
check("Hand positions are in metres and plausible", bool(0.2 < reach < 1.25), f"furthest hand position {reach:.2f} m from base")

# 7. Labels agree with the data: 'success' matches the final distance to the true target
final = steps.groupby("episode").tail(1).set_index("episode")
last = final[["hand_x", "hand_y", "hand_z"]].rename(columns=lambda c: "last_" + c)
merged = episodes.set_index("episode").join(last)
dist = np.linalg.norm(merged[["target_x", "target_y", "target_z"]].to_numpy()
                      - merged[["last_hand_x", "last_hand_y", "last_hand_z"]].to_numpy(), axis=1)
agree = int(((dist <= TOLERANCE) == merged.success.to_numpy()).sum())
check("Success labels match the recorded outcome", agree == len(merged), f"{agree} of {len(merged)} labels consistent")

# 8. Coverage: targets are spread over the workspace, not bunched in one corner
spread = episodes[["target_x", "target_y", "target_z"]].std().min()
check("Targets cover the workspace", bool(spread > 0.1), f"smallest spread across an axis {spread:.2f} m")

print()
print(f"{sum(results)} of {len(results)} checks passed.")
sys.exit(0 if all(results) else 1)
