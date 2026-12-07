"""The learned controller: a small neural network.

Input:  where the camera saw the target (x, y, z in metres)
Output: the seven joint angles to command (radians)

It is trained to copy what the classical controller did in the recorded
episodes. This is called behaviour cloning.
"""
import numpy as np
import torch
from torch import nn

POLICY_FILE = "policy.pt"


def make_network():
    return nn.Sequential(
        nn.Linear(3, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 7),
    )


class LearnedPolicy:
    """Loads a trained network and turns a target into joint angles."""

    def __init__(self, path=POLICY_FILE):
        saved = torch.load(path)
        self.net = make_network()
        self.net.load_state_dict(saved["weights"])
        self.net.eval()
        # The network works on scaled numbers; these put them back into real units.
        self.in_mean, self.in_std = saved["in_mean"], saved["in_std"]
        self.out_mean, self.out_std = saved["out_mean"], saved["out_std"]

    def joint_goal(self, target):
        x = (torch.tensor(target, dtype=torch.float32) - self.in_mean) / self.in_std
        with torch.no_grad():
            y = self.net(x) * self.out_std + self.out_mean
        return y.numpy().astype(np.float64)
