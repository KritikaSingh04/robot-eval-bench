"""Step 7a: train the learned controller from the recorded dataset.

Only successful episodes are used: we want the network to copy reaches
that worked, not ones that missed.

Usage:
    python train_policy.py
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from policy import POLICY_FILE, make_network

torch.manual_seed(0)
np.random.seed(0)

steps = pd.read_parquet("data/steps.parquet")
episodes = pd.read_csv("data/episodes.csv")

# One training example per successful episode: target seen -> joint angles commanded.
good = episodes[episodes.success].episode
first = steps[steps.episode.isin(good)].groupby("episode").head(1)
inputs = first[["target_x", "target_y", "target_z"]].to_numpy(np.float32)
outputs = first[[f"action{j}" for j in range(1, 8)]].to_numpy(np.float32)
print(f"Episodes recorded: {len(episodes)}   successful and used for training: {len(inputs)}")

# Hold back 15% of episodes the network never trains on, to test it honestly.
order = np.random.permutation(len(inputs))
n_val = int(0.15 * len(inputs))
val, train = order[:n_val], order[n_val:]

x, y = torch.tensor(inputs), torch.tensor(outputs)
in_mean, in_std = x[train].mean(0), x[train].std(0)
# A joint that never moves has zero spread; the floor stops a divide-by-zero.
out_mean, out_std = y[train].mean(0), y[train].std(0).clamp(min=1e-6)
xs, ys = (x - in_mean) / in_std, (y - out_mean) / out_std

net = make_network()
optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=1500)
loss_fn = nn.MSELoss()

print("Training ...")
for epoch in range(1, 1501):
    net.train()
    shuffled = train[np.random.permutation(len(train))]
    for start in range(0, len(shuffled), 64):
        batch = shuffled[start:start + 64]
        optimiser.zero_grad()
        loss = loss_fn(net(xs[batch]), ys[batch])
        loss.backward()
        optimiser.step()
    scheduler.step()
    if epoch % 300 == 0:
        net.eval()
        with torch.no_grad():
            train_err = torch.rad2deg(((net(xs[train]) - ys[train]) * out_std).abs().mean()).item()
            val_err = torch.rad2deg(((net(xs[val]) - ys[val]) * out_std).abs().mean()).item()
        print(f"  epoch {epoch:4d}   joint error: training {train_err:.2f} deg, held-out {val_err:.2f} deg")

torch.save({"weights": net.state_dict(), "in_mean": in_mean, "in_std": in_std,
            "out_mean": out_mean, "out_std": out_std}, POLICY_FILE)
print(f"Saved the trained network to {POLICY_FILE}")
