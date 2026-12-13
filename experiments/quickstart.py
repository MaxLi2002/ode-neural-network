"""Quick smoke test: train one tanh network and report test MSE.

Thesis benchmark configuration: nodes_num=30, Sample_num=300,
max degree 4, hidden [35, 35], a=1, u(-1)=0.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ode_nn.data import polynomial_dataset, validate_rk4
from ode_nn.train import mse, split_dataset, train_model


def main() -> None:
    print(f"RK4 validation max abs error: {validate_rk4(30):.3e} (threshold 1e-6)")
    X, Y, _ = polynomial_dataset(300, 30, 4, seed=3)
    Xtr, Ytr, Xte, Yte = split_dataset(X, Y, seed=3)
    model = train_model(Xtr, Ytr, activation="tanh", seed=3)
    print(f"Train MSE: {mse(model, Xtr, Ytr):.3e}")
    print(f"Test  MSE: {mse(model, Xte, Yte):.3e}")


if __name__ == "__main__":
    main()
