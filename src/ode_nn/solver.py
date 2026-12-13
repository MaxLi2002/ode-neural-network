"""High-level solver API.

Scope — deliberately narrow. This package solves one specific ODE
family, the one from the dissertation it reproduces:

    u' = -a*u + f(x),   x in [-1, 1],   u(-1) = 0,   a = 1

i.e. a first-order linear non-homogeneous ODE with constant
coefficient ``a = 1``, fixed interval [-1, 1] and zero initial
condition. It is **not** a general ODE solver: other equations
(non-linear, higher-order, systems), other intervals or initial
conditions, and ``a != 1`` for the pre-trained weights are out of
scope. (``ODESolver(a=...)`` can be *retrained* for another constant
``a``, but that configuration is not part of the validated results.)

Within that scope the user only supplies the forcing term ``f(x)``:

>>> import numpy as np
>>> from ode_nn import solve_ode
>>> x, u = solve_ode(lambda t: np.sin(np.pi * t))

``solve_ode`` uses pre-trained ensemble weights shipped with the
package, so no training is needed. ``ODESolver`` exposes the same
prediction plus retraining (``fit``) for experimentation.

The network learns the map from ``f`` sampled at ``nodes_num``
equally spaced points to ``u`` sampled at the same points, trained
on synthetic polynomial forcing terms with RK4 labels
(see :mod:`ode_nn.data`).
"""
from __future__ import annotations

from collections.abc import Callable
from importlib import resources

import numpy as np
import torch

from .data import polynomial_dataset, rk4_solve
from .model import ODEMLP
from .train import Ensemble, predict, split_dataset, train_ensemble, train_model

_WEIGHTS_FILE = "weights.pt"


class ODESolver:
    """Neural-network solver for u' = -a*u + f(x) on [-1, 1], u(-1) = 0.

    Parameters
    ----------
    nodes_num:
        Number of equally spaced grid points at which ``f`` is sampled
        (network input) and ``u`` is predicted (network output).
    hidden:
        Hidden layer widths of the MLP. The thesis benchmark is
        ``(35, 35)``.
    activation:
        ``"tanh"`` (thesis benchmark; significantly better than ReLU in
        the reproduction) or ``"relu"``.
    ensemble_size:
        Number of networks averaged at prediction time. Members differ
        only in initialisation seed. ``1`` trains a single network
        (fast, but zero-shot transfer predictions can be jagged);
        ``10`` reproduces the transfer experiment's smooth ensemble
        (sin(pi*x) MSE 8.92e-04) at roughly 10x the training cost.
    a:
        Coefficient in u' = -a*u + f(x). Training data are generated
        with this value, so a solver is specific to one ``a``.

    Examples
    --------
    >>> import numpy as np
    >>> solver = ODESolver(ensemble_size=1).fit()
    >>> x = solver.grid
    >>> u = solver.solve(lambda t: np.exp(t))   # u sampled on x
    """

    def __init__(
        self,
        nodes_num: int = 30,
        hidden: tuple[int, int] = (35, 35),
        activation: str = "tanh",
        ensemble_size: int = 10,
        a: float = 1.0,
    ):
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be at least 1")
        self.nodes_num = nodes_num
        self.hidden = hidden
        self.activation = activation
        self.ensemble_size = ensemble_size
        self.a = a
        self._model = None
        self.test_mse_: float | None = None

    @property
    def grid(self) -> np.ndarray:
        """The equally spaced grid on [-1, 1] used for input/output."""
        return np.linspace(-1, 1, self.nodes_num)

    def fit(
        self,
        sample_num: int = 300,
        max_degree: int = 4,
        seed: int = 3,
        adam_epochs: int = 3000,
        lbfgs_steps: int = 1000,
    ) -> "ODESolver":
        """Train on synthetic polynomial forcing terms.

        Generates ``sample_num`` polynomial samples (coefficients
        uniform in [-1, 1], degree up to ``max_degree``), holds out
        30% as a test split, and records the held-out MSE in
        ``test_mse_``. Ensemble members use initialisation seeds
        ``seed .. seed + ensemble_size - 1`` and the small weight
        decay (1e-6) from the transfer experiment; a single network
        uses no weight decay, matching the thesis setup.
        """
        X, Y, _ = polynomial_dataset(
            sample_num, self.nodes_num, max_degree, a=self.a, seed=seed
        )
        X_train, Y_train, X_test, Y_test = split_dataset(X, Y, seed=seed)
        if self.ensemble_size == 1:
            self._model = train_model(
                X_train, Y_train,
                activation=self.activation, hidden=self.hidden, seed=seed,
                adam_epochs=adam_epochs, lbfgs_steps=lbfgs_steps,
            )
        else:
            # train_ensemble uses train_model's default epoch counts;
            # honour explicit overrides by training members directly
            # only when they differ from the defaults.
            if adam_epochs == 3000 and lbfgs_steps == 1000:
                self._model = train_ensemble(
                    X_train, Y_train,
                    activation=self.activation, hidden=self.hidden,
                    seeds=range(seed, seed + self.ensemble_size),
                )
            else:
                from .train import Ensemble

                self._model = Ensemble([
                    train_model(
                        X_train, Y_train,
                        activation=self.activation, hidden=self.hidden,
                        seed=s, adam_epochs=adam_epochs,
                        lbfgs_steps=lbfgs_steps, weight_decay=1e-6,
                    )
                    for s in range(seed, seed + self.ensemble_size)
                ])
        self.test_mse_ = float(np.mean((predict(self._model, X_test) - Y_test) ** 2))
        return self

    def solve(self, forcing_term) -> np.ndarray:
        """Predict the solution ``u`` sampled on :attr:`grid`.

        ``forcing_term`` is either a callable ``f(x)`` (accepting a
        NumPy array of grid points) or an array of ``f`` values already
        sampled on the grid, of shape ``(nodes_num,)`` or
        ``(batch, nodes_num)`` for several forcing terms at once.
        Returns ``u`` with the same leading shape.
        """
        if self._model is None:
            raise RuntimeError("ODESolver is not fitted yet; call fit() first")
        if callable(forcing_term):
            f_values = np.asarray(forcing_term(self.grid), dtype=float)
            single = True
        else:
            f_values = np.asarray(forcing_term, dtype=float)
            single = f_values.ndim == 1
        if f_values.shape[-1] != self.nodes_num:
            raise ValueError(
                f"forcing term must be sampled at {self.nodes_num} grid "
                f"points, got shape {f_values.shape}"
            )
        u = predict(self._model, f_values.reshape(-1, self.nodes_num))
        return u[0] if single else u

    def evaluate(self, forcing_term: Callable) -> float:
        """MSE of :meth:`solve` against the RK4 reference solution."""
        u_pred = self.solve(forcing_term)
        u_ref = rk4_solve(forcing_term, self.grid, a=self.a)
        return float(np.mean((u_pred - u_ref) ** 2))

    @classmethod
    def from_pretrained(cls) -> "ODESolver":
        """Load the pre-trained ensemble weights shipped with the package.

        The weights are the 10-seed tanh ensemble (seeds 3-12, weight
        decay 1e-6) from the transfer experiment: trained on degree-4
        polynomial forcing terms only, for a = 1, nodes_num = 30.
        Zero-shot accuracy against RK4: sin(pi*x) MSE 8.92e-04,
        exp(x) MSE 6.48e-06, sin(x^2) MSE 4.65e-07.
        Regenerate with ``python scripts/train_pretrained.py``.
        """
        path = resources.files(__package__).joinpath(_WEIGHTS_FILE)
        with resources.as_file(path) as weights_path:
            checkpoint = torch.load(weights_path, map_location="cpu",
                                    weights_only=True)
        config = checkpoint["config"]
        solver = cls(
            nodes_num=config["nodes_num"],
            hidden=tuple(config["hidden"]),
            activation=config["activation"],
            ensemble_size=len(checkpoint["members"]),
            a=config["a"],
        )
        members = []
        for state in checkpoint["members"]:
            member = ODEMLP(solver.nodes_num, solver.hidden,
                            solver.activation).to(torch.float64)
            member.load_state_dict(state)
            member.eval()
            members.append(member)
        solver._model = Ensemble(members)
        solver.test_mse_ = checkpoint.get("test_mse")
        return solver


_pretrained: ODESolver | None = None


def solve_ode(forcing_term) -> tuple[np.ndarray, np.ndarray]:
    """Solve u' = -u + f(x), x in [-1, 1], u(-1) = 0, in one call.

    This is the simplest entry point: no training, no configuration.
    It uses the pre-trained ensemble weights shipped with the package
    (see :meth:`ODESolver.from_pretrained`).

    Parameters
    ----------
    forcing_term:
        The non-homogeneous term ``f(x)``, either as a callable
        accepting a NumPy array of grid points (e.g.
        ``lambda x: np.sin(np.pi * x)``) or as an array of ``f``
        values sampled on the 30-point grid.

    Returns
    -------
    x:
        The 30 equally spaced grid points on [-1, 1].
    u:
        The predicted solution values on ``x``.

    Scope and accuracy: only this ODE (first-order linear,
    a = 1, [-1, 1], u(-1) = 0). The network was trained on
    polynomial forcing terms and generalises zero-shot to unseen
    analytic forcing terms: MSE vs RK4 is 8.92e-04 for sin(pi*x),
    6.48e-06 for exp(x) and 4.65e-07 for sin(x^2). Forcing terms
    far outside the training distribution (e.g. exp(exp(x))) are
    much less accurate — see the README.
    """
    global _pretrained
    if _pretrained is None:
        _pretrained = ODESolver.from_pretrained()
    return _pretrained.grid, _pretrained.solve(forcing_term)
