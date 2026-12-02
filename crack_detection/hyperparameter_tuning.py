"""Optuna-based hyperparameter tuning for Simulated Annealing.

The study searches over the core SA hyperparameters and the number of
independent restarts using a CMA-ES sampler and Hyperband pruning. Trials are
first evaluated cheaply (a quarter of the restarts) so that poor configurations
can be pruned early.
"""

import numpy as np
import optuna
from optuna.pruners import HyperbandPruner
from optuna.samplers import CmaEsSampler

from .simulated_annealing import simulated_annealing

#: Repetitions used for the cheap evaluation before the pruning decision.
PRELIMINARY_REPETITIONS = 2

#: Repetitions used for the full evaluation of non-pruned trials.
FINAL_REPETITIONS = 10


def _best_error_over_restarts(
    x_values: np.ndarray,
    errors: np.ndarray,
    n_restarts: int,
    initial_temperature: float,
    cooling_rate: float,
    iterations: int,
    step_size_std: float,
) -> float:
    """Run ``n_restarts`` SA searches and return the lowest error found."""
    return min(
        simulated_annealing(
            x_values,
            errors,
            initial_temperature=initial_temperature,
            cooling_rate=cooling_rate,
            iterations=iterations,
            step_size_std=step_size_std,
        ).best_error
        for _ in range(n_restarts)
    )


def make_objective(x_values: np.ndarray, errors: np.ndarray):
    """Create the Optuna objective for the given damage-index curve."""

    def objective(trial: optuna.Trial) -> float:
        initial_temperature = trial.suggest_float("T0", 0.1, 10.0, log=True)
        cooling_rate = trial.suggest_float("alpha", 0.90, 0.999)
        step_size_std = trial.suggest_float("step_std", 0.1, 2.0)
        iterations = trial.suggest_int("iterations", 100, 10000, log=True)
        n_restarts = trial.suggest_int("num_trials", 1, 50)

        sa_settings = dict(
            initial_temperature=initial_temperature,
            cooling_rate=cooling_rate,
            iterations=iterations,
            step_size_std=step_size_std,
        )

        # Rung 1: cheap evaluation used for the pruning decision.
        small_batch = max(1, n_restarts // 4)
        preliminary_errors = [
            _best_error_over_restarts(x_values, errors, small_batch, **sa_settings)
            for _ in range(PRELIMINARY_REPETITIONS)
        ]
        trial.report(np.mean(preliminary_errors), step=1)
        if trial.should_prune():
            raise optuna.TrialPruned()

        # Full evaluation for promising trials.
        final_errors = [
            _best_error_over_restarts(x_values, errors, n_restarts, **sa_settings)
            for _ in range(FINAL_REPETITIONS)
        ]
        return float(np.mean(final_errors))

    return objective


def tune_simulated_annealing(
    x_values: np.ndarray,
    errors: np.ndarray,
    n_trials: int = 100,
    seed: int = 42,
) -> optuna.Study:
    """Run the Optuna study and return it (see ``study.best_params``)."""
    study = optuna.create_study(
        direction="minimize",
        sampler=CmaEsSampler(seed=seed),
        pruner=HyperbandPruner(),
    )
    study.optimize(make_objective(x_values, errors), n_trials=n_trials)
    return study
