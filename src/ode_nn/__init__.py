"""ode_nn: a neural network that learns to solve u' = -u + f(x).

Scope: one ODE family only — first-order linear non-homogeneous,
u' = -u + f(x) on [-1, 1] with u(-1) = 0. Not a general ODE solver.

Quick start (pre-trained weights ship with the package)::

    import numpy as np
    from ode_nn import solve_ode

    x, u = solve_ode(lambda t: np.sin(np.pi * t))

See :func:`ode_nn.solver.solve_ode` and
:class:`ode_nn.solver.ODESolver`, and the ``data``, ``model`` and
``train`` submodules for the lower-level pieces (RK4 labels, the
MLP, and the training loop).
"""
from .data import (
    TRANSFER_FUNCTIONS,
    function_sample,
    polynomial_dataset,
    rk4_solve,
    validate_rk4,
)
from .model import ODEMLP
from .solver import ODESolver, solve_ode
from .train import Ensemble, mse, predict, split_dataset, train_ensemble, train_model

__version__ = "0.1.0"

__all__ = [
    "solve_ode",
    "ODESolver",
    "ODEMLP",
    "Ensemble",
    "TRANSFER_FUNCTIONS",
    "function_sample",
    "polynomial_dataset",
    "rk4_solve",
    "validate_rk4",
    "train_model",
    "train_ensemble",
    "predict",
    "mse",
    "split_dataset",
    "__version__",
]
