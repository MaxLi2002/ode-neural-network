"""Training loop.

The thesis (MATLAB) used the Levenberg-Marquardt (LM) algorithm, a
second-order method for non-linear least squares. PyTorch has no
built-in LM, so this reproduction uses Adam followed by L-BFGS
(quasi-Newton, the closest standard PyTorch analogue) to polish the
fit. See README.md / the comparison report for the impact of this
difference: LM typically reaches lower MSE on small least-squares
problems, so absolute MSE values here are expected to be higher
than in the thesis even when the qualitative conclusions match.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model import ODEMLP


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    activation: str = "tanh",
    hidden: tuple[int, int] = (35, 35),
    seed: int = 3,
    adam_epochs: int = 3000,
    adam_lr: float = 2e-3,
    lbfgs_steps: int = 1000,
    dtype: torch.dtype = torch.float64,
) -> ODEMLP:
    """Train one network. Architecture mirrors the thesis (hidden
    [35, 35], MSE loss). The thesis trained with Levenberg-Marquardt
    for up to 1500 epochs; here Adam (3000 epochs, lr 2e-3, cosine
    decay) + L-BFGS polish is used instead — see module docstring.
    Double precision is used because the target MSE is ~1e-8, below
    float32 resolution.
    """
    set_seed(seed)
    model = ODEMLP(X_train.shape[1], hidden, activation).to(dtype)
    X = torch.tensor(X_train, dtype=dtype)
    Y = torch.tensor(Y_train, dtype=dtype)
    loss_fn = nn.MSELoss()

    opt = torch.optim.Adam(model.parameters(), lr=adam_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_epochs)
    for _ in range(adam_epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        opt.step()
        sched.step()

    if lbfgs_steps > 0:
        opt = torch.optim.LBFGS(
            model.parameters(),
            max_iter=lbfgs_steps,
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            loss = loss_fn(model(X), Y)
            loss.backward()
            return loss

        opt.step(closure)
    return model


@torch.no_grad()
def predict(model: ODEMLP, X: np.ndarray) -> np.ndarray:
    dtype = next(model.parameters()).dtype
    return model(torch.tensor(X, dtype=dtype)).cpu().numpy()


def mse(model: ODEMLP, X: np.ndarray, Y: np.ndarray) -> float:
    """Mean squared error over all samples and nodes (thesis Eq. 28)."""
    return float(np.mean((predict(model, X) - Y) ** 2))


def split_dataset(X, Y, seed: int, train_frac: float = 0.7):
    """Random 70/30 split, as in the thesis."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_train = round(train_frac * len(X))
    tr, te = idx[:n_train], idx[n_train:]
    return X[tr], Y[tr], X[te], Y[te]
