"""Experiment B: zero-shot transfer + degree dependence (thesis 4.2).

Train tanh networks on polynomial forcing terms only
(Sample_num=300, nodes_num=30, hidden [35,35], 70/30 split) with
maximum training degree in {2, 4, 7, 9, 12}, then test — without any
further training — on unseen exponential / trigonometric forcing
terms. Also saves prediction-vs-RK4 plots for exp(x) and sin(pi*x)
at training degree 4 (thesis Figs. 15-16).

Each degree uses a 10-member ensemble (init seeds 3-12, small weight
decay 1e-6, predictions averaged). Single networks give jagged
sin(pi*x) predictions (MSE ~1e-2, worse than the thesis 2.16e-03);
seed averaging plus the smoothness prior brings the ensemble to
MSE ~9e-4 with a smooth curve. See src/train.py module docstring,
including why a hand-written Levenberg-Marquardt (which fits the
training data far more precisely) makes transfer worse, not better.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ode_nn.data import TRANSFER_FUNCTIONS, function_sample, polynomial_dataset
from ode_nn.train import mse, predict, split_dataset, train_ensemble

DEGREES = [2, 4, 7, 9, 12]
NODES = 30
SEED = 3


def main() -> None:
    results: dict[str, dict[int, float]] = {name: {} for name in TRANSFER_FUNCTIONS}
    models = {}
    for degree in DEGREES:
        X, Y, _ = polynomial_dataset(300, NODES, degree, seed=SEED)
        Xtr, Ytr, Xte, Yte = split_dataset(X, Y, seed=SEED)
        model = train_ensemble(Xtr, Ytr, activation="tanh")
        models[degree] = model
        print(f"degree={degree}: polynomial test MSE={mse(model, Xte, Yte):.3e}")
        for name, f in TRANSFER_FUNCTIONS.items():
            Xt, Yt, _ = function_sample(f, NODES)
            results[name][degree] = mse(model, Xt, Yt)
            print(f"    {name:16s} MSE={results[name][degree]:.3e}")

    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    (out / "transfer.json").write_text(json.dumps(
        {k: {str(d): v for d, v in vals.items()} for k, vals in results.items()},
        indent=2))

    # Degree-dependence curve (log scale), thesis Tables 5-6 as a figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, vals in results.items():
        ax.semilogy(DEGREES, [vals[d] for d in DEGREES], marker="o", label=name)
    ax.set_xlabel("Maximum polynomial degree in training data")
    ax.set_ylabel("Zero-shot test MSE")
    ax.set_title("Zero-shot transfer MSE vs training polynomial degree")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "degree_dependence.png", dpi=200)
    plt.close(fig)

    # Prediction vs RK4 ground truth at training degree 4.
    for name in ("exp(x)", "sin(pi*x)"):
        Xt, Yt, x = function_sample(TRANSFER_FUNCTIONS[name], NODES)
        pred = predict(models[4], Xt)[0]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(x, Yt[0], label="RK4 ground truth")
        axes[0].plot(x, pred, "--", label="Network prediction")
        axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x)")
        axes[0].set_title(f"f(x) = {name} (degree-4 polynomials, 10-seed ensemble)")
        axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].semilogy(x, np.abs(pred - Yt[0]) + 1e-16)
        axes[1].set_xlabel("x"); axes[1].set_ylabel("|error|")
        axes[1].set_title(f"Absolute error (MSE = {results[name][4]:.2e})")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fname = "transfer_exp.png" if name == "exp(x)" else "transfer_sin.png"
        fig.savefig(out / fname, dpi=200)
        plt.close(fig)
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
