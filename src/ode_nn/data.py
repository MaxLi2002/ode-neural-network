"""Synthetic data generation and RK4 solver (NumPy).

Reproduces the data pipeline of the thesis:
  u' = -a*u + f(x),  x in [-1, 1],  u(-1) = 0,  a = 1 by default.
f(x) is a polynomial with coefficients drawn uniformly from [-1, 1].
The network input is f sampled at `nodes_num` equally spaced points;
the label is the RK4 solution u sampled at the same points.
"""
from __future__ import annotations

import numpy as np


def rk4_solve(f, x: np.ndarray, a: float = 1.0, u0: float = 0.0) -> np.ndarray:
    """Solve u' = -a*u + f(x) on grid x with classical RK4.

    f is a callable accepting a scalar/array x and returning f(x).
    Returns u values on the same grid, with u(x[0]) = u0.
    """
    x = np.asarray(x, dtype=float)
    u = np.empty_like(x)
    u[0] = u0
    for i in range(len(x) - 1):
        h = x[i + 1] - x[i]
        xi, ui = x[i], u[i]
        k1 = -a * ui + f(xi)
        k2 = -a * (ui + h * k1 / 2) + f(xi + h / 2)
        k3 = -a * (ui + h * k2 / 2) + f(xi + h / 2)
        k4 = -a * (ui + h * k3) + f(xi + h)
        u[i + 1] = ui + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u


def validate_rk4(nodes_num: int = 30) -> float:
    """Validate RK4 against the analytic solution of u' = -u + x, u(-1)=0.

    Analytic solution: u(x) = x - 1 + 2*exp(-(x+1)).
    Returns the maximum absolute error (thesis threshold: 1e-6).
    """
    x = np.linspace(-1, 1, nodes_num)
    u_num = rk4_solve(lambda t: t, x, a=1.0, u0=0.0)
    u_exact = x - 1 + 2 * np.exp(-(x + 1))
    return float(np.max(np.abs(u_num - u_exact)))


def polynomial_dataset(
    sample_num: int = 300,
    nodes_num: int = 30,
    max_degree: int = 4,
    a: float = 1.0,
    seed: int = 3,
):
    """Generate (X, Y): X = f sampled at nodes, Y = RK4 solution sampled.

    Coefficients are uniform in [-1, 1], as in the thesis (coe_term_num
    = max_degree + 1). Returns X, Y of shape (sample_num, nodes_num)
    and the grid x.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, nodes_num)
    powers = np.arange(max_degree + 1)
    vander = x[None, :] ** powers[:, None]          # (degree+1, nodes)
    coeffs = rng.uniform(-1, 1, size=(sample_num, max_degree + 1))
    X = coeffs @ vander                              # f sampled at nodes

    Y = np.empty_like(X)
    for i, c in enumerate(coeffs):
        Y[i] = rk4_solve(lambda t, c=c: np.sum(c * t ** powers), x, a=a)
    return X, Y, x


def function_sample(f, nodes_num: int = 30, a: float = 1.0):
    """One (input, label) pair for an arbitrary forcing term f(x)."""
    x = np.linspace(-1, 1, nodes_num)
    X = np.asarray(f(x), dtype=float)[None, :]
    Y = rk4_solve(f, x, a=a)[None, :]
    return X, Y, x


# Zero-shot transfer test functions from the thesis (Section 4.2).
TRANSFER_FUNCTIONS = {
    "exp(x)": lambda x: np.exp(x),
    "exp(x)+exp(-x)": lambda x: np.exp(x) + np.exp(-x),
    "exp(-x^2)": lambda x: np.exp(-x ** 2),
    "exp(exp(x))": lambda x: np.exp(np.exp(x)),
    "sin(pi*x)": lambda x: np.sin(np.pi * x),
    "sin(x^2)": lambda x: np.sin(x ** 2),
    "sin^2(pi*x)": lambda x: np.sin(np.pi * x) ** 2,
}
