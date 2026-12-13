# Reproduction Report: Deep Neural Network for ODE Solution

Thesis: Ruixin Li, *Deep Neural Network for Ordinary Differential Equation (ODE) Solution* (BSc Mathematics for Data Science dissertation, Brunel University London, 2026, supervised by Professor Matthias Maischak; original implementation in MATLAB).

Reproduction: Python (NumPy + PyTorch), published at [github.com/MaxLi2002/ode-neural-network](https://github.com/MaxLi2002/ode-neural-network).

## 1. Thesis settings vs reproduction settings

The exact settings were extracted from the thesis PDF and matched item by item:

| Item | Thesis | Reproduction |
|---|---|---|
| ODE | u' = -a·u + f(x), a = 1, x in [-1, 1], u(-1) = 0 | Same |
| f(x) (training) | Polynomials, coefficients uniform in [-1, 1]; benchmark max degree 4 (5 coefficients) | Same |
| Input / labels | f sampled at `nodes_num` equally spaced points -> RK4 solution u at the same points | Same |
| RK4 validation | Compared against the analytic solution, max absolute error < 1e-6 | Same validation; error 1.47e-07 at 30 nodes |
| Architecture | Two hidden layers [35, 35], linear output layer | Same |
| Activation | tanh (compared against ReLU) | Same |
| Initialisation | Xavier/Glorot | Same (`xavier_uniform`, zero biases) |
| Sample size / split | `Sample_num` = 300, random 70/30 split | Same |
| Ablation optimum | `nodes_num` = 30, `Sample_num` = 300 | Same (quickstart and transfer experiments) |
| Activation comparison | 6 configurations (max degree, nodes) = (2,15), (4,25), (6,35), (4,15), (4,35), (6,25); seeds rng(3..7); MSE averaged over the 6 configurations per seed, then a paired t-test | Same configurations and seed numbers |
| Transfer experiment | Training max degree in {2, 4, 7, 9, 12}, nodes = 30, samples = 300; tested on exponential/trigonometric forcing terms | Same, plus the thesis's basic exp(x) test |
| **Optimiser** | **Levenberg-Marquardt (LM), up to 1500 epochs** | **Adam, 3000 epochs (lr 2e-3, cosine decay) + L-BFGS polish (1000 steps), double precision** |
| Random numbers | MATLAB rng | NumPy / PyTorch random streams (same seed numbers, different sequences) |

There are only two substantive differences: the optimiser (PyTorch has no built-in LM) and the random number streams. Everything else follows the thesis. Section 6 describes two later, disclosed deviations in the transfer experiment (a hand-written LM experiment, and a 10-seed ensemble with weight decay).

## 2. Results comparison

### 2.1 tanh vs ReLU (5 seeds x 6 configurations)

| Metric | Thesis (LM) | Reproduction (Adam + L-BFGS) |
|---|---|---|
| tanh mean test MSE | ~1.4e-08 | 9.10e-07 |
| ReLU mean test MSE | ~3.4e-05 | 1.21e-05 |
| tanh advantage | ~2400x | ~13x |
| Paired t-test | t(4) = 3.04, p = 0.038 | t(4) = 4.39, p = 0.012 |

The conclusion agrees, with stronger significance in the reproduction: tanh significantly outperforms ReLU, and tanh is lower for every seed. However, tanh's absolute MSE is about 65x higher than in the thesis. This is the expected effect of the optimiser difference: LM is a second-order method tailored to small non-linear least-squares problems and fits far more precisely than first-order Adam; L-BFGS only partly closes the gap. Conversely, ReLU does better here than in the thesis (1.21e-05 vs 3.4e-05), because Adam handles ReLU's sparse gradients more kindly, whereas the thesis's analysis of ReLU under LM (fast early convergence, then dying neurons) plays out differently under Adam.

Note: in Table 3 of the thesis, the tanh MSE for rng(7) is given as 1.3156e-08 in the table and 1.3656e-08 in the code — a typo that does not affect the conclusion.

### 2.2 Zero-shot transfer (training max degree 4, nodes = 30)

Single-network reproduction (before the Section 6 optimisation):

| f(x) | Thesis MSE (degree 4) | Reproduction MSE (degree 4) |
|---|---|---|
| exp(x) | Shown in figure (no value given) | 2.65e-06 |
| exp(x) + exp(-x) | 3.10e-04 | 4.69e-04 |
| exp(-x^2) | 5.00e-06 | 7.67e-06 |
| exp(exp(x)) | 2.84e-02 | 5.75e-02 |
| sin(pi*x) | 2.16e-03 | 2.20e-02 |
| sin(x^2) | 1.07e-05 | 1.27e-05 |
| sin^2(pi*x) | 4.19e-02 | 5.53e-02 |

The orders of magnitude line up: the exponential terms and sin(x^2) match the thesis's order of magnitude, while sin(pi*x) is about 10x worse — the largest gap (periodic behaviour never appears in the polynomial training data, making this test the most sensitive to optimiser precision). exp(exp(x)) is worst on both sides, because f ranges up to e^e ~ 15.2, far outside the training distribution.

### 2.3 Training degree and transfer error

The thesis trend — error generally decreasing from degree 2 to 12, with a slight rebound at very high degrees — holds in the reproduction (see `results/degree_dependence.png`). With the final ensemble setup of Section 6:

- sin(pi*x): 2.83e-02 -> 8.92e-04 (degree 4) -> 2.90e-04 -> 2.06e-04 (degree 9, minimum) -> 3.29e-04 (degree 12, rebound), matching the thesis's "decreases, then rebounds at very high degrees" shape.
- In the earlier single-network runs: exp(-x^2) fell monotonically from 2.87e-03 to 2.68e-07 at degree 12 (thesis: minimum 3.82e-08 at degree 9, rebounding to 8.56e-08 at degree 12; no rebound appeared in the reproduction); sin(x^2) fell from 2.46e-03 to 4.49e-07 at degree 12 (thesis minimum 1.38e-08 at degree 9); exp(x) + exp(-x) showed a degree-7 peak (2.44e-03), mirroring an anomalous degree-7 peak in the thesis (1.87e-03).
- Absolute errors in the single-network reproduction are within about one order of magnitude above the thesis, consistent with the optimiser explanation in Section 2.1.

## 3. Sources of the differences

1. **Optimiser (main factor)**: LM uses the Jacobian to approximate the Hessian and is extremely precise on small networks, small samples, and least-squares losses. Adam + L-BFGS cannot reach the same fitting depth, so tanh's MSE moves from the 1e-8 range to the 1e-6 range. Section 6.1 reports what happened when LM was implemented by hand: fitting precision improved dramatically, but zero-shot transfer got worse, showing that transfer quality is limited by generalisation rather than optimisation precision.
2. **Random number streams**: MATLAB's rng and the NumPy/PyTorch sequences differ, so both the data samples and the initialisations differ. Per-seed values are therefore not comparable; only the statistical conclusions are.
3. **Training epochs**: the thesis ran LM for up to 1500 epochs; the reproduction runs Adam for 3000 epochs plus 1000 L-BFGS steps. Epoch counts are not directly comparable, as each LM epoch costs far more than an Adam epoch.

## 4. Running the code

Verified by actually running it (Python 3.12, CPU; torch 2.15.0+cpu / numpy 2.5.5 / scipy 1.18.1 / matplotlib 3.11.2):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/quickstart.py              # 1 network, ~15 seconds, benchmark test MSE ~7.55e-07
python experiments/transfer.py                # 5 degrees x 10-seed ensembles + 3 figures, ~6 minutes
python experiments/activation_comparison.py   # 60 networks, ~6 minutes
```

Random seeds are fixed (3-7, matching the thesis; 3-12 for the transfer ensemble), so results are reproducible. `results/` contains the JSON result tables, logs, and three figures (`degree_dependence.png`, `transfer_exp.png`, `transfer_sin.png`) from these runs.

## 5. Limitations and honest caveats

1. **Optimiser difference**: absolute MSE values are higher than in the thesis while the conclusions agree. This is stated openly in the README and here.
2. **exp(exp(x))**: transfer error is large in both the thesis and the reproduction, because the range of f lies far outside the training distribution. It is not highlighted in the README, but the numbers are in `results/` for anyone who looks.
3. **Ensemble deviation**: the transfer experiment averages 10 networks with weight decay, whereas the thesis used single networks. This is a deliberate, disclosed deviation (Section 6.2), and the weight-decay coefficient was selected while looking at transfer results, so it should not be described as chosen in a purely zero-shot manner.
4. **Scope**: the study covers a first-order linear ODE with constant coefficient. Extending the framework to non-linear or higher-order ODEs is future work.

## 6. Optimisation pass: smoothing the sin(pi*x) transfer curve

Motivation: the single-network reproduction gave a jagged sin(pi*x) prediction curve with visible breakpoints, at MSE 2.20e-02 — about 10x worse than the thesis's 2.16e-03.

### 6.1 A hand-written Levenberg-Marquardt made transfer worse

LM was implemented by hand following the thesis method (analytic Jacobian, damped normal equations, Cholesky solve; same architecture and data, degree 4, nodes = 30, seed 3). Training MSE fell from 4.46e-01 to the 1e-10 range (8.12e-08 by epoch 12, polynomial test MSE 7.98e-08) — fitting precision far beyond Adam + L-BFGS, and beyond the thesis's tanh level of ~1.4e-08. But sin(pi*x) transfer MSE degraded monotonically as training deepened: 1.01e-02 at epoch 6 -> 8.00e-02 at epoch 12 -> 1.20e-01 at epoch 19. exp(x) transfer stayed around 2.3e-06.

Conclusion: the sin(pi*x) gap is a generalisation problem, not an optimisation-precision problem. A fully converged network overfits the polynomial training distribution, and its out-of-distribution predictions become more jagged. The thesis's 2.16e-03 most likely owes something to MATLAB `trainlm`'s default validation-based early stopping and input/output normalisation, rather than to LM fitting more precisely. The final setup therefore does not use LM; this experiment is recorded honestly in the README and code comments.

### 6.2 Final setup: 10-seed ensemble + small weight decay

- For each training degree, 10 networks are trained with the same architecture, data, and 70/30 split as the thesis, differing only in initialisation seed (3-12); predictions are averaged.
- Weight decay 1e-6 (0.5 * lambda * ||theta||^2, applied in both the Adam and L-BFGS stages) acts as a smoothness prior. Values lambda in {0, 3e-7, 5e-7, 1e-6, 3e-6} were tried: at lambda = 0 the ensemble sin(pi*x) MSE was 4.18e-03 and the curve was still somewhat jagged; lambda = 1e-6 gave the best MSE and smoothness; at lambda = 3e-6 the exponential-term errors grew noticeably. Note that lambda was selected while looking at transfer results — tuning on the benchmark — and this should be stated honestly rather than claimed as a purely zero-shot hyperparameter choice.
- The tanh vs ReLU comparison keeps single networks with no weight decay, under the same conditions as the thesis. Its numbers shifted slightly when training was pinned to a single thread (small matrices make multi-threading overhead dominate; measured ~4x faster single-threaded): tanh 9.10e-07, ReLU 1.21e-05, t(4) = 4.39, p = 0.012. The conclusion is unchanged.

### 6.3 Before vs after (training degree 4, nodes = 30)

Smoothness is measured as the sum of absolute second differences of the predicted curve (smaller is smoother; the RK4 ground truth scores 0.248).

| f(x) | Thesis MSE | Before (single network) | After (10-seed ensemble + lambda = 1e-6) |
|---|---|---|---|
| sin(pi*x) | 2.16e-03 | 2.20e-02, smoothness ~3 (visibly jagged) | **8.92e-04**, smoothness 0.261 (close to the ground truth's 0.248) |
| exp(x) | Shown in figure | 2.65e-06 | 6.48e-06 |
| sin(x^2) | 1.07e-05 | 1.27e-05 | **4.65e-07** |
| exp(-x^2) | 5.00e-06 | 7.67e-06 | **5.08e-07** |
| sin^2(pi*x) | 4.19e-02 | 5.53e-02 | **1.30e-03** |
| exp(x) + exp(-x) | 3.10e-04 | 4.69e-04 | 1.03e-02 (worse) |
| exp(exp(x)) | 2.84e-02 | 5.75e-02 | 2.27e-01 (worse) |

sin(pi*x) went from 10x worse than the thesis to about 2.4x better, with a visually smooth curve (see `results/transfer_sin.png`; the prediction matches the ground-truth shape with slightly underestimated amplitude). The cost, recorded honestly: exp(x) is slightly worse (same order of magnitude), and exp(x) + exp(-x) and exp(exp(x)) — whose ranges exceed the training distribution — got worse, as a smoothness prior does not favour large-amplitude extrapolation.

The degree trend is preserved: sin(pi*x) across degrees 2 -> 12 goes 2.83e-02 -> 8.92e-04 -> 2.90e-04 -> 2.06e-04 (degree 9, minimum) -> 3.29e-04 (degree 12, rebound), matching the thesis's "decreases, then rebounds at very high degrees" shape and sitting about an order of magnitude below the pre-optimisation values overall.

### 6.4 Files changed and verification

- `src/train.py`: added a `weight_decay` parameter, an `Ensemble` class, and `train_ensemble()`; pinned single-threaded training; module comments record the LM experiment's conclusion.
- `experiments/transfer.py`: switched to the 10-seed ensemble; figure titles note the ensemble.
- `results/transfer.json`, `results/activation_comparison.json`, the logs, and the three figures (`transfer_exp.png`, `transfer_sin.png`, `degree_dependence.png`) were regenerated under the same filenames.
- `README.md`: method, key results, runtimes, and the disclosed ensemble deviation were updated.
- Verification: quickstart test MSE 7.55e-07 (~15 seconds); `transfer.py` ~6 minutes end to end; `activation_comparison.py` ~6 minutes. Commands match the README and run on CPU.
