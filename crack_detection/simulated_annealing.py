"""Discrete Simulated Annealing with adaptive cooling and reheating."""

from dataclasses import asdict, dataclass

import numpy as np

from .results import OptimizationResult


@dataclass(frozen=True)
class SAParameters:
    """Simulated Annealing hyperparameters.

    Attributes:
        initial_temperature: Starting temperature T0.
        cooling_rate: Base cooling factor alpha (0 < alpha < 1).
        iterations: Number of annealing iterations.
        step_size_std: Std. dev. of the Gaussian proposal step (index units).
        reheating_patience: Iterations without improvement before T and alpha
            are reset to their initial values.
        acceptance_window: Number of moves used to measure the acceptance rate.
        target_acceptance: Desired acceptance rate for adaptive cooling.
        adapt_rate_up: Factor applied to alpha (slower cooling) when the
            acceptance rate is below the target.
        adapt_rate_down: Factor applied to alpha (faster cooling) otherwise.
    """

    initial_temperature: float = 0.8658
    cooling_rate: float = 0.93627
    iterations: int = 330
    step_size_std: float = 1.0863
    reheating_patience: int = 50
    acceptance_window: int = 50
    target_acceptance: float = 0.2
    adapt_rate_up: float = 1.01
    adapt_rate_down: float = 0.99


#: Tuned hyperparameters used in all experiments.
DEFAULT_SA_PARAMETERS = SAParameters()

#: Independent restarts per SA run; the best restart is returned.
DEFAULT_SA_RESTARTS = 19


def simulated_annealing(
    x_values: np.ndarray,
    errors: np.ndarray,
    initial_temperature: float = DEFAULT_SA_PARAMETERS.initial_temperature,
    cooling_rate: float = DEFAULT_SA_PARAMETERS.cooling_rate,
    iterations: int = DEFAULT_SA_PARAMETERS.iterations,
    step_size_std: float = DEFAULT_SA_PARAMETERS.step_size_std,
    reheating_patience: int = DEFAULT_SA_PARAMETERS.reheating_patience,
    acceptance_window: int = DEFAULT_SA_PARAMETERS.acceptance_window,
    target_acceptance: float = DEFAULT_SA_PARAMETERS.target_acceptance,
    adapt_rate_up: float = DEFAULT_SA_PARAMETERS.adapt_rate_up,
    adapt_rate_down: float = DEFAULT_SA_PARAMETERS.adapt_rate_down,
) -> OptimizationResult:
    """Run a single Simulated Annealing search over a discrete error array.

    The state is an index into ``x_values``. New candidates are proposed by a
    rounded Gaussian step and accepted using the Metropolis criterion. The
    cooling rate is adapted towards a target acceptance rate, and the
    temperature is reset whenever no improvement occurs for
    ``reheating_patience`` iterations.

    Returns:
        The best position, its error and the sequence of visited positions.
    """
    n_points = len(x_values)

    current_idx = np.random.randint(n_points)
    current_err = errors[current_idx]

    best_idx = current_idx
    best_err = current_err

    temperature = initial_temperature
    current_cooling_rate = cooling_rate

    history = [x_values[current_idx]]

    iterations_without_improvement = 0
    accepted_in_window = 0
    moves_in_window = 0

    for _ in range(iterations):
        # Propose a neighbouring index and clamp it to the valid range.
        step = int(round(np.random.normal(0, step_size_std)))
        candidate_idx = int(np.clip(current_idx + step, 0, n_points - 1))
        candidate_err = errors[candidate_idx]
        delta = candidate_err - current_err

        # Metropolis acceptance criterion.
        accepted = delta < 0 or np.random.rand() < np.exp(-delta / temperature)
        if accepted:
            current_idx = candidate_idx
            current_err = candidate_err

        accepted_in_window += int(accepted)
        moves_in_window += 1

        # Track the best solution and the reheating patience.
        if current_err < best_err:
            best_idx = current_idx
            best_err = current_err
            iterations_without_improvement = 0
        else:
            iterations_without_improvement += 1

        if iterations_without_improvement >= reheating_patience:
            temperature = initial_temperature
            current_cooling_rate = cooling_rate
            iterations_without_improvement = 0

        # Adapt the cooling rate towards the target acceptance rate.
        if moves_in_window >= acceptance_window:
            acceptance_rate = accepted_in_window / moves_in_window
            if acceptance_rate < target_acceptance:
                current_cooling_rate = min(current_cooling_rate * adapt_rate_up, 1.0)
            else:
                current_cooling_rate = max(current_cooling_rate * adapt_rate_down, 0.0)
            accepted_in_window = 0
            moves_in_window = 0

        temperature *= current_cooling_rate
        history.append(x_values[current_idx])

    return OptimizationResult(x_values[best_idx], best_err, history)


def run_simulated_annealing(
    x_values: np.ndarray,
    errors: np.ndarray,
    n_restarts: int = DEFAULT_SA_RESTARTS,
    parameters: SAParameters = DEFAULT_SA_PARAMETERS,
) -> OptimizationResult:
    """Run several independent SA searches and return the best one."""
    runs = [
        simulated_annealing(x_values, errors, **asdict(parameters))
        for _ in range(n_restarts)
    ]
    return min(runs, key=lambda run: run.best_error)
