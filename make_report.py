"""Step 9: run every experiment and build the results chart and table.

Runs all seven configurations on the same 200 seeded trials, then writes:
    results/results.png    the chart
    results/RESULTS.md     the table
    results/*.csv          every trial of every run

Usage:
    python make_report.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd

from policy import LearnedPolicy
from reach import MODEL
from run_trials import run_trial, wilson_interval

TRIALS, SEED = 200, 42
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#14181d", "#5f6771", "#e6e8e2"

model = mujoco.MjModel.from_xml_path(MODEL)
base_gain = model.actuator_gainprm[:, 0].copy()
base_bias = model.actuator_biasprm[:, 1].copy()
learned = LearnedPolicy()

# name, realistic?, gravity compensation?, policy, outside targets?
RUNS = [
    ("ideal_position",              False, False, None,    False),
    ("realistic_position",          True,  False, None,    False),
    ("ideal_gravcomp",              False, True,  None,    False),
    ("realistic_gravcomp",          True,  True,  None,    False),
    ("realistic_gravcomp_learned",  True,  True,  learned, False),
    ("outside_classical",           True,  True,  None,    True),
    ("outside_learned",             True,  True,  learned, True),
]

os.makedirs("results", exist_ok=True)
summary = {}
for name, realistic, gravcomp, policy, outside in RUNS:
    rows = [run_trial(model, base_gain, base_bias, SEED * 100000 + i, realistic, gravcomp,
                      policy=policy, outside=outside) for i in range(TRIALS)]
    df = pd.DataFrame(rows)
    df.to_csv(f"results/{name}.csv", index=False)
    passed = int(df.success.sum())
    low, high = wilson_interval(passed, TRIALS)
    reachable = df[df.outcome != "out of reach"]
    summary[name] = dict(passed=passed, rate=passed / TRIALS, low=low, high=high,
                         median=reachable.error_mm.median(),
                         unreachable=int((df.outcome == "out of reach").sum()),
                         reachable_rate=reachable.success.mean())
    print(f"{name:<28} {passed}/{TRIALS} = {passed / TRIALS:.1%}")


def bars(ax, groups, series, title):
    """Grouped bars with 95% confidence intervals and a value label on each bar."""
    width = 0.34
    for s, (label, colour, names) in enumerate(series):
        for g, name in enumerate(names):
            r = summary[name]
            x = g + (s - 0.5) * (width + 0.04)
            ax.bar(x, r["rate"] * 100, width, color=colour, label=label if g == 0 else None, zorder=3)
            ax.errorbar(x, r["rate"] * 100, yerr=[[(r["rate"] - r["low"]) * 100], [(r["high"] - r["rate"]) * 100]],
                        color=INK, capsize=3, lw=1.2, zorder=4)
            ax.text(x, r["high"] * 100 + 2.5, f"{r['rate']:.0%}", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(range(len(groups)), groups, fontsize=11, color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=10, color=MUTED)
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12, fontweight="bold")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.tick_params(length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)


fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=160)
bars(left, ["Ideal conditions", "Realistic conditions"],
     [("Position control only", ORANGE, ["ideal_position", "realistic_position"]),
      ("With gravity compensation", BLUE, ["ideal_gravcomp", "realistic_gravcomp"])],
     "Gravity compensation fixes most misses")
bars(right, ["Targets inside training area", "Targets outside it"],
     [("Classical (inverse kinematics)", BLUE, ["realistic_gravcomp", "outside_classical"]),
      ("Learned (neural network)", ORANGE, ["realistic_gravcomp_learned", "outside_learned"])],
     "The learned controller only works where it trained")
fig.suptitle(f"Reach success rate, Franka Panda in MuJoCo  ·  {TRIALS} seeded trials per bar, bars show 95% confidence intervals",
             x=0.012, ha="left", fontsize=10.5, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("results/results.png", facecolor="white")

LABELS = {
    "ideal_position": ("Ideal", "Position only", "Classical", "Inside"),
    "realistic_position": ("Realistic", "Position only", "Classical", "Inside"),
    "ideal_gravcomp": ("Ideal", "Gravity compensation", "Classical", "Inside"),
    "realistic_gravcomp": ("Realistic", "Gravity compensation", "Classical", "Inside"),
    "realistic_gravcomp_learned": ("Realistic", "Gravity compensation", "Learned", "Inside"),
    "outside_classical": ("Realistic", "Gravity compensation", "Classical", "Outside"),
    "outside_learned": ("Realistic", "Gravity compensation", "Learned", "Outside"),
}
lines = ["| Conditions | Controller | Policy | Targets | Success | 95% CI | Median error | Out of reach | Success on reachable |",
         "|---|---|---|---|---|---|---|---|---|"]
for name, r in summary.items():
    c = LABELS[name]
    lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {r['passed']}/{TRIALS} ({r['rate']:.1%}) | "
                 f"{r['low']:.1%} to {r['high']:.1%} | {r['median']:.1f} mm | {r['unreachable']} | {r['reachable_rate']:.1%} |")
with open("results/RESULTS.md", "w") as f:
    f.write(f"# Results\n\n{TRIALS} trials per row, seed {SEED}. Generated by `make_report.py`.\n\n" + "\n".join(lines) + "\n")

print()
print("Saved results/results.png and results/RESULTS.md")
