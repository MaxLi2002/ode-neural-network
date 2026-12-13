"""Fully connected MLP with two hidden layers (PyTorch).

Thesis architecture: input dim = nodes_num, hidden layers [35, 35],
linear output layer of dim = nodes_num, Xavier/Glorot initialisation.
"""
from __future__ import annotations

import torch
from torch import nn


class ODEMLP(nn.Module):
    def __init__(
        self,
        nodes_num: int = 30,
        hidden: tuple[int, int] = (35, 35),
        activation: str = "tanh",
    ):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}[activation.lower()]
        self.net = nn.Sequential(
            nn.Linear(nodes_num, hidden[0]),
            act(),
            nn.Linear(hidden[0], hidden[1]),
            act(),
            nn.Linear(hidden[1], nodes_num),
        )
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier/Glorot uniform init for weights, zero biases,
        # matching the thesis' saturation-avoidance choice.
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
