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
  in double precision. LM is a second-order method tailored to
  small non-linear least-squares problems and typically reaches
  lower MSE than first-order methods, so absolute MSE values here
  are higher than in the thesis; the qualitative conclusions are
  what we check.

## Key findings (reproduction)

1. **tanh vs ReLU** (5 seeds × 6 configurations, paired t-test):
   tanh mean test MSE **9.17e-07**, ReLU **1.19e-05** — tanh is
   ~13x better, **t(4) = 4.49, p = 0.011**, confirming the thesis
   conclusion (thesis under LM: tanh ~1.4e-8, ReLU ~3.4e-5,
   t(4) = 3.04, p = 0.038).
2. **Zero-shot transfer**: a network trained only on degree-4
   polynomials solves unseen forcing terms, e.g. `f(x) = exp(x)`
   at MSE **2.65e-06** and `f(x) = sin(x^2)` at **1.27e-05**
   (see `results/transfer_exp.png`, `results/transfer_sin.png`).
3. **Degree dependence**: transfer MSE generally decreases as the
   maximum training polynomial degree grows from 2 to 12
   (e.g. `sin(pi*x)`: 8.32e-01 → 6.23e-04 at degree 9, slight
   rebound at degree 12), consistent with Taylor-series convergence
   and the Runge phenomenon at very high degrees
   (see `results/degree_dependence.png`).

The thesis found: (1) tanh significantly outperforms ReLU across
5 seeds (paired t-test t(4) = 3.04, p = 0.038; tanh MSE ~1e-8 vs
ReLU ~1e-5 under LM); (2) a network trained *only* on polynomial
forcing terms zero-shot transfers to unseen exponential and
trigonometric forcing terms, explained by Taylor–Maclaurin expansion
of analytic functions; (3) transfer MSE decreases as the maximum
training polynomial degree increases, with a slight rebound at very
high degrees consistent with the Runge phenomenon.

## Repository layout

```
src/data.py        RK4 solver, synthetic polynomial dataset, transfer functions
src/model.py       Two-hidden-layer MLP (tanh/ReLU, Xavier init)
src/train.py       Training loop (Adam + L-BFGS), MSE, 70/30 split
experiments/
  quickstart.py              Train one benchmark network, report test MSE
  activation_comparison.py   tanh vs ReLU, 5 seeds x 6 configurations, paired t-test
  transfer.py                Zero-shot transfer + degree dependence, plots
results/           Figures and JSON result tables from the runs above
```

## Running

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python experiments/quickstart.py              # ~1 minute
python experiments/transfer.py                # 5 networks + plots
python experiments/activation_comparison.py   # 60 networks, longest
```

All experiments use fixed random seeds (3–7, matching the thesis)
and run on CPU.

## Notes on fidelity to the thesis

- Same ODE, interval, initial condition, coefficient distribution,
  architecture, sample size, split ratio and seed set.
- Different optimiser (Adam + L-BFGS instead of Levenberg–Marquardt)
  and different random number streams (NumPy/PyTorch vs MATLAB), so
  exact MSE values differ; see `复现对比报告.md` for a detailed
  side-by-side comparison.

## Citation

This repository reproduces my undergraduate dissertation:

> Li, R. (2026). *Deep Neural Network for Ordinary Differential
> Equation (ODE) Solution*. BSc Mathematics for Data Science
> dissertation, Brunel University London. Supervised by
> Professor Matthias Maischak.
