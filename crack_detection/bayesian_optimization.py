"""Bayesian Optimisation (Gaussian-process based) over discrete beam positions."""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import OptimizeResult
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from skopt import gp_minimize
from skopt.space import Integer
from skopt.utils import use_named_args


@dataclass(frozen=True)
class BOParameters:
    """Settings passed to ``skopt.gp_minimize``.

    Attributes:
        random_state: Seed for ``gp_minimize``. If ``None`` (default), a fresh
            seed is drawn from NumPy's global RNG on every run, so repeated
            runs differ (like SA and DE) while ``np.random.seed`` still makes
            a whole experiment reproducible.
    """

    acquisition_function: str = "EI"
    n_calls: int = 40
    n_random_starts: int = 10
    random_state: Optional[int] = None


DEFAULT_BO_PARAMETERS = BOParameters()


@dataclass
class BayesOptResult:
    """Outcome of a Bayesian Optimisation run.

    Attributes:
        best_index: Index into ``x_values`` of the best sample.
        best_x: Position x/L of the best sample.
        best_error: Damage index at ``best_x``.
        sampled_x: Positions evaluated by the optimiser (in order).
        sampled_errors: Damage index at the sampled positions.
        surrogate_mean: Mean of the refitted GP surrogate on the full grid.
        surrogate_std: Standard deviation of the refitted GP surrogate.
        surrogate_fit_time: Wall-clock time [s] spent refitting the GP
            surrogate after the optimisation (not part of the search itself).
        raw: The raw ``skopt`` optimisation result.
    """

    best_index: int
    best_x: float
    best_error: float
    sampled_x: np.ndarray
    sampled_errors: np.ndarray
    surrogate_mean: np.ndarray
    surrogate_std: np.ndarray
    surrogate_fit_time: float
    raw: OptimizeResult


def _fit_surrogate(
    sampled_indices: np.ndarray,
    sampled_errors: np.ndarray,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Refit a low-noise Matern GP to the samples and predict on all indices."""
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5)
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-10,
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=0,
    )
    gpr.fit(sampled_indices.reshape(-1, 1), sampled_errors)

    grid = np.arange(n_points).reshape(-1, 1)
    mean, std = gpr.predict(grid, return_std=True)
    return mean, std


def run_bayesian_optimization(
    x_values: np.ndarray,
    errors: np.ndarray,
    parameters: BOParameters = DEFAULT_BO_PARAMETERS,
) -> BayesOptResult:
    """Minimise the damage index with GP-based Bayesian Optimisation.

    The search space is the integer index into ``x_values``. After the
    optimisation a separate GP surrogate is refitted on the sampled points to
    visualise the model over the whole beam.
    """
    errors = np.asarray(errors)
    n_points = len(x_values)

    space = [Integer(0, n_points - 1, name="idx")]

    @use_named_args(space)
    def objective(idx: int) -> float:
        return float(errors[int(idx)])

    random_state = parameters.random_state
    if random_state is None:
        random_state = int(np.random.randint(2**31 - 1))

    result = gp_minimize(
        func=objective,
        dimensions=space,
        acq_func=parameters.acquisition_function,
        n_calls=parameters.n_calls,
        n_random_starts=parameters.n_random_starts,
        random_state=random_state,
    )

    sampled_indices = np.array([int(point[0]) for point in result.x_iters])
    sampled_errors = errors[sampled_indices]

    surrogate_start = time.perf_counter()
    surrogate_mean, surrogate_std = _fit_surrogate(
        sampled_indices, sampled_errors, n_points
    )
    surrogate_fit_time = time.perf_counter() - surrogate_start

    best_index = int(result.x[0])
    return BayesOptResult(
        best_index=best_index,
        best_x=x_values[best_index],
        best_error=result.fun,
        sampled_x=x_values[sampled_indices],
        sampled_errors=sampled_errors,
        surrogate_mean=surrogate_mean,
        surrogate_std=surrogate_std,
        surrogate_fit_time=surrogate_fit_time,
        raw=result,
    )
