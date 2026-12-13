"""Unit tests for ode_nn: data generation, model, and the solver API.

Training-heavy tests use reduced epoch counts so the suite stays fast
on CPU; the error thresholds are set accordingly (looser than the
full benchmark numbers reported in the README).
"""
import numpy as np
import pytest
import torch

from ode_nn import (
    ODESolver,
    ODEMLP,
    polynomial_dataset,
    rk4_solve,
    solve_ode,
    validate_rk4,
)


def test_rk4_matches_analytic_solution():
    # Thesis threshold: max absolute error below 1e-6 at 30 nodes.
    assert validate_rk4(30) < 1e-6


def test_rk4_initial_condition_and_shape():
    x = np.linspace(-1, 1, 30)
    u = rk4_solve(lambda t: np.exp(t), x)
    assert u.shape == (30,)
    assert u[0] == 0.0


def test_polynomial_dataset_shapes_and_determinism():
    X, Y, x = polynomial_dataset(50, 30, 4, seed=3)
    assert X.shape == Y.shape == (50, 30)
    assert x.shape == (30,)
    # u(-1) = 0 for every sample
    assert np.allclose(Y[:, 0], 0.0)
    X2, Y2, _ = polynomial_dataset(50, 30, 4, seed=3)
    assert np.array_equal(X, X2) and np.array_equal(Y, Y2)


def test_model_forward_shape_and_activations():
    for activation in ("tanh", "relu"):
        model = ODEMLP(nodes_num=30, hidden=(35, 35), activation=activation)
        out = model(torch.zeros(4, 30))
        assert out.shape == (4, 30)


def test_solve_ode_pretrained_zero_shot():
    # Pre-trained ensemble shipped with the package; thresholds are
    # the README transfer numbers with headroom.
    x, u = solve_ode(lambda t: np.sin(np.pi * t))
    assert x.shape == u.shape == (30,)
    assert np.allclose(x, np.linspace(-1, 1, 30))
    u_ref = rk4_solve(lambda t: np.sin(np.pi * t), x)
    assert np.mean((u - u_ref) ** 2) < 2e-3  # reported: 8.92e-04

    _, u_exp = solve_ode(lambda t: np.exp(t))
    u_exp_ref = rk4_solve(lambda t: np.exp(t), x)
    assert np.mean((u_exp - u_exp_ref) ** 2) < 1e-4  # reported: 6.48e-06


def test_solve_ode_accepts_sampled_array():
    x, u = solve_ode(np.sin(np.pi * np.linspace(-1, 1, 30)))
    assert u.shape == (30,)


def test_solver_requires_fit():
    solver = ODESolver(ensemble_size=1)
    with pytest.raises(RuntimeError):
        solver.solve(lambda x: np.exp(x))


@pytest.fixture(scope="module")
def fitted_solver():
    # Reduced training budget for test speed; full benchmark uses
    # adam_epochs=3000, lbfgs_steps=1000 (see README).
    return ODESolver(ensemble_size=1).fit(adam_epochs=1500, lbfgs_steps=300)


def test_solver_test_mse_reasonable(fitted_solver):
    assert fitted_solver.test_mse_ is not None
    assert fitted_solver.test_mse_ < 1e-4


def test_solver_solve_known_forcing_term(fitted_solver):
    # exp(x) is a zero-shot transfer function (never trained on);
    # full ensemble reaches MSE 6.48e-06, a single briefly-trained
    # network should still be well below 1e-3.
    assert fitted_solver.evaluate(lambda x: np.exp(x)) < 1e-3


def test_solver_solve_accepts_sampled_array(fitted_solver):
    x = fitted_solver.grid
    u_from_callable = fitted_solver.solve(lambda t: np.sin(np.pi * t))
    u_from_array = fitted_solver.solve(np.sin(np.pi * x))
    assert u_from_array.shape == (30,)
    assert np.allclose(u_from_callable, u_from_array)
    batch = fitted_solver.solve(np.stack([np.exp(x), np.sin(np.pi * x)]))
    assert batch.shape == (2, 30)


def test_solver_rejects_wrong_grid_size(fitted_solver):
    with pytest.raises(ValueError):
        fitted_solver.solve(np.zeros(10))
