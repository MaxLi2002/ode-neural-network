"""Regenerate the pre-trained weights shipped with the package.

Trains the 10-seed tanh ensemble from the transfer experiment
(degree-4 polynomial forcing terms, 300 samples, 70/30 split,
weight decay 1e-6, seeds 3-12) and writes the member weights plus
configuration to ``src/ode_nn/weights.pt`` (~300 KB), which
``ode_nn.solve_ode`` loads at first call.

Usage (from the repository root, after ``pip install -e .``):

    python scripts/train_pretrained.py

Takes a few minutes on CPU. The saved checkpoint also records the
held-out polynomial test MSE and the zero-shot transfer MSEs, which
are printed for comparison against the README numbers
(sin(pi*x) 8.92e-04, exp(x) 6.48e-06, sin(x^2) 4.65e-07).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ode_nn.data import TRANSFER_FUNCTIONS, function_sample, polynomial_dataset
from ode_nn.train import mse, split_dataset, train_ensemble

CONFIG = {
    "nodes_num": 30,
    "hidden": [35, 35],
    "activation": "tanh",
    "a": 1.0,
    "max_degree": 4,
    "sample_num": 300,
    "seeds": list(range(3, 13)),
    "weight_decay": 1e-6,
}


def main() -> None:
    X, Y, _ = polynomial_dataset(
        CONFIG["sample_num"], CONFIG["nodes_num"], CONFIG["max_degree"], seed=3
    )
    X_train, Y_train, X_test, Y_test = split_dataset(X, Y, seed=3)
    ensemble = train_ensemble(
        X_train, Y_train,
        activation=CONFIG["activation"],
        hidden=tuple(CONFIG["hidden"]),
        seeds=CONFIG["seeds"],
        weight_decay=CONFIG["weight_decay"],
    )
    test_mse = mse(ensemble, X_test, Y_test)
    transfer = {}
    for name in ("sin(pi*x)", "exp(x)", "sin(x^2)"):
        X_f, Y_f, _ = function_sample(TRANSFER_FUNCTIONS[name], CONFIG["nodes_num"])
        transfer[name] = mse(ensemble, X_f, Y_f)

    out = Path(__file__).resolve().parents[1] / "src" / "ode_nn" / "weights.pt"
    torch.save(
        {
            "config": CONFIG,
            "members": [m.state_dict() for m in ensemble.members],
            "test_mse": test_mse,
            "transfer_mse": transfer,
        },
        out,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024:.0f} KB)")
    print(f"Held-out polynomial test MSE: {test_mse:.3e}")
    for name, value in transfer.items():
        print(f"Zero-shot {name}: MSE {value:.3e}")


if __name__ == "__main__":
    main()
