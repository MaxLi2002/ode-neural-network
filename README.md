# Deep Neural Network for ODE Solution — Python Reproduction

A PyTorch reproduction of my undergraduate dissertation,
*Deep Neural Network for Ordinary Differential Equation (ODE) solution*
(Brunel University London, BSc Mathematics for Data Science, 2026,
supervised by Professor Matthias Maischak). The original work was
implemented in MATLAB; this repository re-implements it in Python
(NumPy + PyTorch) and re-runs the key experiments.

## Problem

Can a neural network learn to solve an ODE directly — mapping the
forcing term to the solution in a single forward pass — and does it
generalise to forcing terms it has never seen?

We study the first-order linear non-homogeneous ODE

```
u' = -u + f(x),   x in [-1, 1],   u(-1) = 0
```

The network input is `f` sampled at `nodes_num` equally spaced points;
the output is the solution `u` sampled at the same points. Training
data are synthetic: `f` is a polynomial (coefficients uniform in
[-1, 1]) and labels are computed with a classical fourth-order
Runge–Kutta (RK4) solver, validated against an analytic solution
(max absolute error < 1e-6).

## Method

- **Architecture**: fully connected MLP, two hidden layers [35, 35],
  linear output layer, Xavier/Glorot initialisation.
- **Activation**: tanh (compared against ReLU, see below).
- **Data**: 300 polynomial ODE samples, 70/30 random train/test split.
  Benchmark configuration from the thesis ablation study:
  `nodes_num = 30`, `Sample_num = 300`, max polynomial degree 4.
- **Loss**: mean squared error over samples and nodes.
- **Optimiser**: the thesis used Levenberg–Marquardt (LM) in MATLAB.
  PyTorch has no built-in LM, so this reproduction uses Adam
  (3000 epochs, lr 2e-3, cosine decay) followed by an L-BFGS polish,
  in double precision. A hand-written LM was also tried: it drives
  the polynomial training MSE to ~1e-10, but zero-shot transfer to
  `sin(pi*x)` gets *worse* (MSE ~0.12) — the fully converged network
  overfits the polynomial training distribution. Transfer quality is
  limited by generalisation, not optimisation precision.
- **Ensemble (transfer experiment)**: each training degree uses 10
  networks differing only in initialisation seed (3–12), trained
  with a small weight decay (1e-6) and averaged at prediction time.
  Single networks give jagged `sin(pi*x)` predictions (MSE ~1e-2);
  seed averaging plus the smoothness prior gives a smooth curve at
  MSE **8.92e-04**, below the thesis value of 2.16e-03. The
  tanh-vs-ReLU comparison keeps single networks with no weight
  decay, as a like-for-like reproduction.

## Key findings (reproduction)

1. **tanh vs ReLU** (5 seeds × 6 configurations, paired t-test):
   tanh mean test MSE **9.10e-07**, ReLU **1.21e-05** — tanh is
   ~13x better, **t(4) = 4.39, p = 0.012**, confirming the thesis
   conclusion (thesis under LM: tanh ~1.4e-8, ReLU ~3.4e-5,
   t(4) = 3.04, p = 0.038).
2. **Zero-shot transfer** (10-seed ensemble): trained only on
   degree-4 polynomials, the ensemble solves unseen forcing terms —
   `f(x) = sin(pi*x)` at MSE **8.92e-04** with a smooth prediction
   curve (thesis: 2.16e-03; a single network here gives ~2.2e-02
   and a jagged curve), `f(x) = exp(x)` at **6.48e-06** and
   `f(x) = sin(x^2)` at **4.65e-07**
   (see `results/transfer_exp.png`, `results/transfer_sin.png`).
3. **Degree dependence**: transfer MSE generally decreases as the
   maximum training polynomial degree grows from 2 to 12
   (e.g. `sin(pi*x)`: 2.83e-02 → 2.06e-04 at degree 9, slight
   rebound to 3.29e-04 at degree 12), consistent with Taylor-series
   convergence and the Runge phenomenon at very high degrees
   (see `results/degree_dependence.png`).

The thesis found: (1) tanh significantly outperforms ReLU across
5 seeds (paired t-test t(4) = 3.04, p = 0.038; tanh MSE ~1e-8 vs
ReLU ~1e-5 under LM); (2) a network trained *only* on polynomial
forcing terms zero-shot transfers to unseen exponential and
trigonometric forcing terms, explained by Taylor–Maclaurin expansion
of analytic functions; (3) transfer MSE decreases as the maximum
training polynomial degree increases, with a slight rebound at very
high degrees consistent with the Runge phenomenon.

## Installation and quick start

The code is packaged as `ode-nn` (import name `ode_nn`), Python
>= 3.10, depending only on NumPy and PyTorch. Pre-trained weights
ship with the package, so solving needs no training:

```bash
git clone https://github.com/MaxLi2002/ode-neural-network
cd ode-neural-network
pip install -e .
```

```python
import numpy as np
from ode_nn import solve_ode

x, u = solve_ode(lambda t: np.sin(np.pi * t))
# x: 30 equally spaced grid points on [-1, 1]
# u: predicted solution values on x
```

### Scope — read this first

This package solves **one specific ODE family**, the one from the
dissertation: a first-order linear non-homogeneous ODE

```
u' = -u + f(x),   x in [-1, 1],   u(-1) = 0
```

(constant coefficient a = 1, fixed interval, zero initial
condition). You supply only the forcing term `f(x)`; the network
returns `u` sampled on the 30-point grid in one forward pass. It
is **not** a general ODE solver: non-linear or higher-order
equations, systems, other intervals or initial conditions, and
a != 1 with the pre-trained weights are out of scope.

### Input and output

- Input `f`: a callable accepting a NumPy array of grid points
  (e.g. `lambda x: np.sin(np.pi * x)`), or an array of `f` values
  already sampled on the grid, shape `(30,)` — `ODESolver.solve`
  additionally accepts batches of shape `(batch, 30)`.
- Output: `solve_ode` returns `(x, u)`, both shape `(30,)`; `x` is
  `np.linspace(-1, 1, 30)` and `u` is the predicted solution on it.

### Accuracy

The pre-trained weights are the 10-seed tanh ensemble from the
transfer experiment (trained on degree-4 polynomial forcing terms
only). Against the RK4 reference, zero-shot MSE on unseen forcing
terms is **8.92e-04** for `sin(pi*x)`, **6.48e-06** for `exp(x)`
and **4.65e-07** for `sin(x^2)`; held-out polynomial test MSE is
2.16e-06. Forcing terms far outside the training distribution are
much less accurate (e.g. `exp(exp(x))` MSE ~0.23 in the transfer
experiment) — treat this as a learned approximation within its
scope, not a replacement for a numerical solver.

### Retraining / lower-level API

```python
from ode_nn import ODESolver

solver = ODESolver(ensemble_size=1).fit()   # retrain from scratch
u = solver.solve(lambda t: np.exp(t))       # u sampled on solver.grid
print(solver.test_mse_)                     # held-out polynomial test MSE
print(solver.evaluate(lambda t: np.exp(t))) # MSE vs the RK4 reference
```

`ensemble_size=10` (the default) reproduces the smooth 10-seed
ensemble at roughly 10x the training cost of a single network.
Regenerate the shipped weights with
`python scripts/train_pretrained.py` (~1 minute on CPU, writes
`src/ode_nn/weights.pt`, ~286 KB). Lower-level pieces are
importable too, e.g.
`from ode_nn import ODEMLP, polynomial_dataset, rk4_solve, train_model`.

## Repository layout

```
pyproject.toml     Package metadata (ode-nn 0.1.0, src layout)
src/ode_nn/
  __init__.py      Public API exports
  solver.py        solve_ode / ODESolver fit/solve interface
  weights.pt       Pre-trained 10-seed ensemble weights (~286 KB)
  data.py          RK4 solver, synthetic polynomial dataset, transfer functions
  model.py         Two-hidden-layer MLP (tanh/ReLU, Xavier init)
  train.py         Training loop (Adam + L-BFGS), ensemble, MSE, 70/30 split
experiments/
  quickstart.py              Train one benchmark network, report test MSE
  activation_comparison.py   tanh vs ReLU, 5 seeds x 6 configurations, paired t-test
  transfer.py                Zero-shot transfer + degree dependence, plots
results/           Figures and JSON result tables from the runs above
scripts/
  train_pretrained.py        Regenerate src/ode_nn/weights.pt
tests/             pytest unit tests (data, model, solver API)
```

## Running the experiments

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[experiments,dev]"

python experiments/quickstart.py              # 1 network, ~15 seconds
python experiments/transfer.py                # 5 degrees x 10-seed ensembles + plots, ~6 minutes
python experiments/activation_comparison.py   # 60 networks, ~6 minutes
pytest                                        # unit tests
```

All experiments use fixed random seeds (3–7, matching the thesis)
and run on CPU.

## Notes on fidelity to the thesis

- Same ODE, interval, initial condition, coefficient distribution,
  architecture, sample size, split ratio and seed set.
- Different optimiser (Adam + L-BFGS instead of Levenberg–Marquardt)
  and different random number streams (NumPy/PyTorch vs MATLAB), so
  exact MSE values differ; see `REPRODUCTION_REPORT.md` for a detailed
  side-by-side comparison.
- The transfer experiment additionally averages a 10-seed ensemble
  with weight decay 1e-6 (the thesis used single networks). This is
  a deliberate, disclosed deviation: without it, single-network
  `sin(pi*x)` transfer is jagged and ~10x worse than the thesis;
  with it, the curve is smooth and the MSE is below the thesis
  value. Architecture, training data and split are unchanged.

## Citation

This repository reproduces my undergraduate dissertation:

> Li, R. (2026). *Deep Neural Network for Ordinary Differential
> Equation (ODE) Solution*. BSc Mathematics for Data Science
> dissertation, Brunel University London. Supervised by
> Professor Matthias Maischak.
