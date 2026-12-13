"""Experiment A: tanh vs ReLU, 5 seeds (thesis Section 3.1.3, Table 3).

Thesis setup: 6 sample configurations (max_degree, nodes_num) =
(2,15), (4,25), (6,35), (4,15), (4,35), (6,25); Sample_num=300;
hidden [35,35]; max 1500 LM epochs; 70/30 split; seeds rng(3..7).
For each seed the MSE is averaged over the 6 configurations, then a
two-tailed paired t-test compares tanh vs ReLU across seeds.
Thesis result: tanh ~1.4e-8, ReLU ~3.4e-5, t(4)=3.04, p=0.038.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ode_nn.data import polynomial_dataset, validate_rk4
from ode_nn.train import mse, split_dataset, train_model

CONFIGS = [(2, 15), (4, 25), (6, 35), (4, 15), (4, 35), (6, 25)]
SEEDS = [3, 4, 5, 6, 7]


def main() -> None:
    print(f"RK4 validation max abs error (30 nodes): {validate_rk4(30):.3e}")
    results = {"tanh": [], "relu": []}
    per_config = []
    for seed in SEEDS:
        seed_mse = {"tanh": [], "relu": []}
        for degree, nodes in CONFIGS:
            X, Y, _ = polynomial_dataset(300, nodes, degree, seed=seed)
            Xtr, Ytr, Xte, Yte = split_dataset(X, Y, seed=seed)
            row = {"seed": seed, "degree": degree, "nodes": nodes}
            for act in ("tanh", "relu"):
                model = train_model(Xtr, Ytr, activation=act, seed=seed)
                row[act] = mse(model, Xte, Yte)
                seed_mse[act].append(row[act])
            per_config.append(row)
            print(f"seed={seed} deg={degree} nodes={nodes}: "
                  f"tanh={row['tanh']:.3e} relu={row['relu']:.3e}")
        for act in ("tanh", "relu"):
            results[act].append(float(np.mean(seed_mse[act])))

    t_stat, p_val = stats.ttest_rel(results["relu"], results["tanh"])
    print("\nMean test MSE per seed:")
    for seed, t, r in zip(SEEDS, results["tanh"], results["relu"]):
        print(f"  seed {seed}: tanh={t:.3e}  relu={r:.3e}")
    print(f"Overall mean: tanh={np.mean(results['tanh']):.3e}  "
          f"relu={np.mean(results['relu']):.3e}")
    print(f"Paired t-test (ReLU vs tanh): t(4)={t_stat:.2f}, p={p_val:.4f}")

    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    (out / "activation_comparison.json").write_text(json.dumps(
        {"per_seed_mean_mse": results, "per_config": per_config,
         "t_statistic": float(t_stat), "p_value": float(p_val)},
        indent=2))
    print(f"Saved {out / 'activation_comparison.json'}")


if __name__ == "__main__":
    main()
