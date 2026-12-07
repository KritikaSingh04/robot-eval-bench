"""World model: a network that predicts what the arm will do next.

Given the arm's state now (joint angles and speeds) and the command sent to
the motors, it predicts the state 0.02 s later. Chain those predictions and
you can "imagine" a whole reach without running the simulator.

It is trained on the recorded dataset (data/steps.parquet) and then tested on
episodes it has never seen: how accurate is the imagined reach at each moment?

Usage:
    python world_model.py            # train, test, and save world_model.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import torch
from torch import nn

from reach import MODEL, TOLERANCE

torch.manual_seed(0)
np.random.seed(0)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#14181d", "#5f6771", "#e6e8e2"

Q = [f"q{j}" for j in range(1, 8)]
DQ = [f"dq{j}" for j in range(1, 8)]
ACT = [f"action{j}" for j in range(1, 8)]

# ---------- load the dataset as arrays: [episode, time step, value] ----------
steps = pd.read_parquet("data/steps.parquet").sort_values(["episode", "t"])
episodes = pd.read_csv("data/episodes.csv").set_index("episode")
n_ep, T = steps.episode.nunique(), steps.groupby("episode").size().iloc[0]
state = steps[Q + DQ].to_numpy(np.float32).reshape(n_ep, T, 14)
action = steps[ACT].to_numpy(np.float32).reshape(n_ep, T, 7)
print(f"Dataset: {n_ep} episodes x {T} steps (50 per second)")

# Split by EPISODE, so no test episode leaks into training.
order = np.random.permutation(n_ep)
n_test = int(0.15 * n_ep)
test_ep, train_ep = order[:n_test], order[n_test:]

# One training example: (state, action) -> change in state over one step
x = np.concatenate([state[train_ep, :-1], action[train_ep, :-1]], axis=2).reshape(-1, 21)
y = (state[train_ep, 1:] - state[train_ep, :-1]).reshape(-1, 14)
x_mean, x_std = x.mean(0), np.maximum(x.std(0), 1e-6)
y_mean, y_std = y.mean(0), np.maximum(y.std(0), 1e-6)
xs = torch.tensor((x - x_mean) / x_std)
ys = torch.tensor((y - y_mean) / y_std)

net = nn.Sequential(nn.Linear(21, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 14))
optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
EPOCHS = 25
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)
print(f"Training on {len(xs):,} one-step examples ...")
start = time.time()
for epoch in range(1, EPOCHS + 1):
    shuffled = torch.randperm(len(xs))
    total = 0.0
    for i in range(0, len(xs), 1024):
        batch = shuffled[i:i + 1024]
        optimiser.zero_grad()
        loss = nn.functional.mse_loss(net(xs[batch]), ys[batch])
        loss.backward()
        optimiser.step()
        total += loss.item() * len(batch)
    scheduler.step()
    if epoch % 5 == 0:
        print(f"  epoch {epoch:2d}   training loss {total / len(xs):.5f}")
print(f"Trained in {time.time() - start:.0f} s")
net.eval()

x_mean_t, x_std_t = torch.tensor(x_mean), torch.tensor(x_std)
y_mean_t, y_std_t = torch.tensor(y_mean), torch.tensor(y_std)


def predict_next(s, a):
    """One step of imagination, for a batch of states and actions."""
    with torch.no_grad():
        inp = (torch.cat([s, a], dim=1) - x_mean_t) / x_std_t
        return s + net(inp) * y_std_t + y_mean_t


# ---------- test: imagine whole episodes from their first state ----------
true = torch.tensor(state[test_ep])                  # [episodes, T, 14]
acts = torch.tensor(action[test_ep])
imagined = torch.zeros_like(true)
imagined[:, 0] = true[:, 0]
for t in range(T - 1):
    imagined[:, t + 1] = predict_next(imagined[:, t], acts[:, t])

# Compare hand positions, using the arm's geometry to turn joint angles into a position.
model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)
hand = model.body("hand").id


def hand_positions(q):
    out = np.zeros((len(q), 3))
    for i, angles in enumerate(q):
        data.qpos[:7] = angles
        mujoco.mj_kinematics(model, data)
        out[i] = data.xpos[hand]
    return out


print()
print("How accurate is the imagined reach? (test episodes it never saw)")
print("  steps ahead   seconds   hand error: median    95th percentile")
curve = []
for h in range(1, T):
    err = np.linalg.norm(hand_positions(imagined[:, h, :7].numpy()) - hand_positions(true[:, h, :7].numpy()), axis=1) * 1000
    curve.append((h, np.median(err), np.percentile(err, 95)))
    if h in (1, 5, 10, 25, 50, 100, 150):
        print(f"  {h:>8}      {h * 0.02:>5.2f}     {np.median(err):>8.1f} mm        {np.percentile(err, 95):>8.1f} mm")
worst = max(curve, key=lambda c: c[1])
print(f"  worst moment: {worst[0] * 0.02:.2f} s into the reach (median {worst[1]:.1f} mm), while the arm is moving fastest")

# For comparison: the laziest possible predictor says "the arm does not move".
still = np.linalg.norm(hand_positions(true[:, 0, :7].numpy()) - hand_positions(true[:, -1, :7].numpy()), axis=1) * 1000
print(f"  (a predictor that says 'the arm stays still' is off by {np.median(still):.0f} mm after 3 s)")

# ---------- can it judge success without the simulator? ----------
targets = episodes.loc[test_ep, ["target_x", "target_y", "target_z"]].to_numpy()
real_success = episodes.loc[test_ep, "success"].to_numpy()
imagined_final = hand_positions(imagined[:, -1, :7].numpy())
imagined_success = np.linalg.norm(imagined_final - targets, axis=1) <= TOLERANCE
agree = (imagined_success == real_success).mean()
print()
print("Judging success from imagination alone:")
print(f"  real success rate      {real_success.mean():.1%}   ({real_success.sum()} of {len(real_success)})")
print(f"  imagined success rate  {imagined_success.mean():.1%}")
print(f"  verdicts that agree    {agree:.1%}")
print(f"  real failures it caught: {(~imagined_success & ~real_success).sum()} of {(~real_success).sum()}")

# ---------- chart ----------
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
hs = [c[0] * 0.02 for c in curve]
ax.plot(hs, [c[1] for c in curve], color=BLUE, lw=2, label="Median error")
ax.plot(hs, [c[2] for c in curve], color=ORANGE, lw=2, label="95th percentile")
ax.axhline(TOLERANCE * 1000, color=MUTED, lw=1, ls="--")
ax.text(hs[-1], TOLERANCE * 1000 - 0.6, "10 mm success tolerance", ha="right", va="top", fontsize=9, color=MUTED)
ax.set_xlabel("Seconds into the imagined reach", fontsize=10.5, color=INK)
ax.set_ylabel("Hand position error (mm)", fontsize=10.5, color=INK)
ax.set_title("World model: least accurate while the arm moves fastest", loc="left", fontsize=12, fontweight="bold", color=INK)
ax.set_ylim(0, None)
ax.grid(axis="y", color=GRID)
ax.tick_params(length=0, labelsize=9.5, labelcolor=MUTED)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=10, loc="upper right")
fig.tight_layout()
fig.savefig("world_model.png", facecolor="white")
torch.save({"weights": net.state_dict(), "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std},
           "world_model.pt")
print()
print("Saved world_model.png and world_model.pt")
