from __future__ import annotations

from typing import Callable, Any
from dataclasses import dataclass

import numpy as np
from qiskit_algorithms.optimizers import ADAM, SPSA 

from scipy.optimize import minimize

from functools import partial


@dataclass(frozen=True)
class OptimizerAdapter:
    """Provide a consistent interface for SciPy and Qiskit optimizers."""

    name: str
    minimize: Callable[..., Any]
    supports_bounds: bool

def make_optimizer(name: str, maxiter: int = 400) -> OptimizerAdapter:
    if not isinstance(maxiter, int) or maxiter <= 0:
        raise ValueError("maxiter must be a positive integer.")

    if name == "L-BFGS-B":
        options = {"maxiter": maxiter, "maxfun": 1000, "ftol": 1e-12, "gtol": 1e-9, "eps": 1e-2}
        return OptimizerAdapter(
            name=name,
            minimize=partial(minimize, method="L-BFGS-B", options=options),
            supports_bounds=True,
        )
    if name == "COBYLA":
        options = {"maxiter": maxiter,"rhobeg": 0.2,"tol": 1e-4}

        return OptimizerAdapter(
            name=name,
            minimize=partial(
                minimize,
                method="COBYLA",
                options=options,
            ),
            supports_bounds=True,
        )
    if name == "ADAM":
        backend = ADAM(
            maxiter=maxiter,
            lr=0.1,
            eps=1e-6,
        )

        return OptimizerAdapter(
            name=name,
            minimize=backend.minimize,
            supports_bounds=False,
        )
    if name == "SPSA":
        backend = SPSA(
            maxiter=maxiter,
        )

        return OptimizerAdapter(
            name=name,
            minimize=backend.minimize,
            supports_bounds=False,
        )
    raise ValueError(f"Optimizer not configured: {name}")

def build_bounds(base: np.ndarray, bounds):
    """Return validated lower and upper bounds for the full vector."""
    if bounds is None:
        return (
            np.full(base.size, -np.inf),
            np.full(base.size, np.inf),
        )

    if len(bounds) != base.size:
        raise ValueError("Provide one bound pair per parameter.")

    pairs = np.asarray(bounds, dtype=object)

    if pairs.shape != (base.size, 2):
        raise ValueError("Each bound must be a (lower, upper) pair.")

    lower = np.array([
        -np.inf if lo is None else lo
        for lo, hi in pairs
    ], dtype=float)

    upper = np.array([
        np.inf if hi is None else hi
        for lo, hi in pairs
    ], dtype=float)

    if (
        np.isnan(lower).any()
        or np.isnan(upper).any()
        or np.isposinf(lower).any()
        or np.isneginf(upper).any()
        or np.any(lower > upper)
    ):
        raise ValueError("Invalid parameter bounds.")

    if np.any(base < lower) or np.any(base > upper):
        raise ValueError("The fallback is outside the bounds.")

    return lower, upper


def optimize_with_fallback(
    loss,
    initial_values,
    active_indices,
    optimizer: OptimizerAdapter,
    bounds=None,
):
    base = np.asarray(initial_values, dtype=float).copy()
    active = np.asarray(active_indices)

    if (
        base.ndim != 1
        or base.size == 0
        or not np.isfinite(base).all()
    ):
        raise ValueError(
            "initial_values must be a nonempty finite 1D vector."
        )

    if (
        active.ndim != 1
        or not np.issubdtype(active.dtype, np.integer)
    ):
        raise ValueError(
            "active_indices must be a 1D integer array."
        )

    if active.size == 0 or np.unique(active).size != active.size:
        raise ValueError(
            "active_indices must be nonempty and unique."
        )

    if np.any(active < 0) or np.any(active >= base.size):
        raise ValueError(
            "An active index is outside the parameter vector."
        )

    lower, upper = build_bounds(base, bounds)

    active_bounds = None

    if bounds is not None:
        if not optimizer.supports_bounds:
            raise ValueError(
                f"{optimizer.name} does not enforce bounds "
                "in this wrapper."
            )

        active_bounds = list(zip(
            lower[active],
            upper[active],
        ))

    baseline_loss = float(loss(base.copy()))

    if not np.isfinite(baseline_loss):
        raise ValueError(
            "The fallback objective must be finite."
        )

    best_values = base.copy()
    best_loss = baseline_loss

    n_evaluations = 1

    def tracked_loss(active_values):
        nonlocal best_values, best_loss, n_evaluations

        proposal = np.asarray(active_values, dtype=float)

        if (
            proposal.shape != (active.size,)
            or not np.isfinite(proposal).all()
        ):
            raise FloatingPointError(
                "Optimizer proposals must be finite vectors "
                "of the active size."
            )

        candidate = base.copy()
        candidate[active] = proposal

        n_evaluations += 1
        value = float(loss(candidate.copy()))

        if not np.isfinite(value):
            raise FloatingPointError(
                "The objective must be finite."
            )

        feasible = (
            np.all(candidate >= lower)
            and np.all(candidate <= upper)
        )

        if feasible and value < best_loss:
            best_values = candidate.copy()
            best_loss = value

        return value

    result = optimizer.minimize(
        fun=tracked_loss,
        x0=base[active].copy(),
        bounds=active_bounds,
    )

    # Check the returned point, which may not have been evaluated.
    tracked_loss(result.x)

    return {
        "values": best_values.copy(),
        "loss": best_loss,
        "baseline_loss": baseline_loss,
        "improved": best_loss < baseline_loss,
        "n_evaluations": n_evaluations,
        "optimizer_name": optimizer.name,
        "optimizer_result": result,
    }