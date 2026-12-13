"""Training loop.

The thesis (MATLAB) used the Levenberg-Marquardt (LM) algorithm, a
second-order method for non-linear least squares. PyTorch has no
built-in LM, so this reproduction uses Adam followed by L-BFGS
(quasi-Newton, the closest standard PyTorch analogue) to polish the
fit.

A hand-written LM was also tried (analytic Jacobian, damped normal
equations): it drives the polynomial training MSE to ~1e-10, far
below Adam+L-BFGS, but the zero-shot transfer to sin(pi*x) gets
*worse* (MSE ~0.12) — the fully converged network overfits the
polynomial training distribution and its prediction curve becomes
jagged. Transfer quality here is limited by generalisation, not by
optimisation precision.

What does help transfer is variance reduction plus a smoothness
prior: an ensemble of networks that differ only in their random
initialisation, averaged at prediction time, trained with a small
weight decay (see ``train_ensemble``). Individual members still
show jagged sin(pi*x) predictions (MSE ~1e-2); the ensemble average
is smooth and reaches MSE ~9e-4, below the thesis value. The
single-network path (``train_model``, no weight decay) is kept for
the tanh-vs-ReLU comparison so that experiment stays a like-for-like
reproduction of the thesis setup.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model import ODEMLP

# Full-batch training on tiny matrices: multi-threaded BLAS only adds
# synchronisation overhead (measured ~4x slower), so pin to 1 thread.
torch.set_num_threads(1)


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
    weight_decay: float = 0.0,
    dtype: torch.dtype = torch.float64,
) -> ODEMLP:
    """Train one network. Architecture mirrors the thesis (hidden
    [35, 35], MSE loss). The thesis trained with Levenberg-Marquardt
    for up to 1500 epochs; here Adam (3000 epochs, lr 2e-3, cosine
    decay) + L-BFGS polish is used instead — see module docstring.
    Double precision is used because the target MSE is ~1e-8, below
    float32 resolution.

    ``weight_decay`` adds a 0.5 * weight_decay * ||theta||^2 penalty
    (Adam's L2 term plus the same penalty in the L-BFGS closure).
    The default 0.0 reproduces the original single-network setup;
    the transfer ensemble uses 1e-6 as a smoothness prior.
    """
    set_seed(seed)
    model = ODEMLP(X_train.shape[1], hidden, activation).to(dtype)
    X = torch.tensor(X_train, dtype=dtype)
    Y = torch.tensor(Y_train, dtype=dtype)
    loss_fn = nn.MSELoss()

    opt = torch.optim.Adam(model.parameters(), lr=adam_lr,
                           weight_decay=weight_decay)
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
            if weight_decay > 0:
                loss = loss + 0.5 * weight_decay * sum(
                    (p ** 2).sum() for p in model.parameters())
            loss.backward()
            return loss

        opt.step(closure)
    return model


class Ensemble(nn.Module):
    """Average prediction of several ODEMLP members.

    Members share architecture, training data and split; they differ
    only in initialisation seed. Averaging cancels the seed-specific
    jaggedness that single networks show on out-of-distribution
    (zero-shot transfer) inputs.
    """

    def __init__(self, members: list[ODEMLP]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members]).mean(dim=0)


def train_ensemble(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    activation: str = "tanh",
    hidden: tuple[int, int] = (35, 35),
    seeds: range | list[int] = range(3, 13),
    weight_decay: float = 1e-6,
) -> Ensemble:
    """Train an ensemble of 10 networks (init seeds 3-12 by default).

    Same architecture and data as the single-network setup; the only
    additions are seed averaging and a small weight decay, both
    aimed at smoother out-of-distribution predictions. See module
    docstring for why this, rather than a more exact optimiser,
    is what improves zero-shot transfer.
    """
    members = [
        train_model(X_train, Y_train, activation=activation,
                    hidden=hidden, seed=seed, weight_decay=weight_decay)
        for seed in seeds
    ]
    return Ensemble(members)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    dtype = next(model.parameters()).dtype
    return model(torch.tensor(X, dtype=dtype)).cpu().numpy()


def mse(model: nn.Module, X: np.ndarray, Y: np.ndarray) -> float:
    """Mean squared error over all samples and nodes (thesis Eq. 28)."""
    return float(np.mean((predict(model, X) - Y) ** 2))


def split_dataset(X, Y, seed: int, train_frac: float = 0.7):
    """Random 70/30 split, as in the thesis."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_train = round(train_frac * len(X))
    tr, te = idx[:n_train], idx[n_train:]
    return X[tr], Y[tr], X[te], Y[te]
