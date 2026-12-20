#!/usr/bin/env python3
"""Benchmark SA, DE and BO on all cantilever-beam test scenarios.

For every scenario the damage index is computed once; then each algorithm is
run ``--trials`` times (interleaved DE -> SA -> BO per trial). A run counts as
a success if the returned position matches the true crack position within
``SUCCESS_TOLERANCE``. Success counts and average run times are printed and
written to a CSV file. For BO two times are reported: the full run time
including the post-hoc GP surrogate refit, and the time without that refit
(i.e. the optimisation itself).

Example:
    python run_all_scenarios.py
    python run_all_scenarios.py --trials 50 --output results/quick.csv
"""

import argparse
import csv
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from crack_detection.analysis import compute_damage_index
from crack_detection.bayesian_optimization import run_bayesian_optimization
from crack_detection.config import (
    BENCHMARK_TRIALS,
    CANTILEVER_CURVATURE_CSV,
    DEFAULT_MODES,
    GOOD_FREQUENCIES,
    RESULTS_DIR,
    SCENARIOS,
    SUCCESS_TOLERANCE,
    Scenario,
)
from crack_detection.differential_evolution import run_differential_evolution
from crack_detection.simulated_annealing import run_simulated_annealing

def _run_bo(x_values: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    result = run_bayesian_optimization(x_values, errors)
    return result.best_x, result.surrogate_fit_time


#: Algorithms in the order in which they are run inside each trial.
#: Each callable maps (x_values, errors) to (best position found, time [s]
#: spent on post-processing that is not part of the search itself).
ALGORITHMS: dict[str, Callable[[np.ndarray, np.ndarray], tuple[float, float]]] = {
    "DE": lambda x, e: (run_differential_evolution(x, e).best_x, 0.0),
    "SA": lambda x, e: (run_simulated_annealing(x, e).best_x, 0.0),
    "BO": _run_bo,
}

CSV_HEADER = [
    "true_x",
    *(f"{name}_successes" for name in ALGORITHMS),
    "DE_time_avg",
    "SA_time_avg",
    "BO_time_avg_with_refit",
    "BO_time_avg_without_refit",
]


@dataclass
class AlgorithmStats:
    successes: int = 0
    total_time: float = 0.0
    #: Run time excluding post-processing (for BO: without the GP refit).
    search_time: float = 0.0


@dataclass
class ScenarioResult:
    scenario: Scenario
    trials: int
    stats: dict[str, AlgorithmStats] = field(default_factory=dict)

    def average_time(self, name: str) -> float:
        return self.stats[name].total_time / self.trials

    def average_search_time(self, name: str) -> float:
        return self.stats[name].search_time / self.trials


def run_scenario(scenario: Scenario, trials: int) -> ScenarioResult:
    """Run every algorithm ``trials`` times on one scenario."""
    x_values, errors = compute_damage_index(
        GOOD_FREQUENCIES,
        scenario.bad_frequencies_array,
        CANTILEVER_CURVATURE_CSV,
        modes=DEFAULT_MODES,
    )

    result = ScenarioResult(scenario, trials, {name: AlgorithmStats() for name in ALGORITHMS})
    for _ in range(trials):
        for name, algorithm in ALGORITHMS.items():
            start = time.perf_counter()
            best_x, postprocessing_time = algorithm(x_values, errors)
            elapsed = time.perf_counter() - start
            result.stats[name].total_time += elapsed
            result.stats[name].search_time += elapsed - postprocessing_time

            if abs(best_x - scenario.true_x) <= SUCCESS_TOLERANCE:
                result.stats[name].successes += 1

    return result


def format_summary(result: ScenarioResult) -> str:
    parts = [
        f"{name} {result.stats[name].successes}/{result.trials} in "
        f"{result.average_time(name):.4f}s on average per trial"
        for name in ALGORITHMS
    ]
    parts[-1] += f" ({result.average_search_time('BO'):.4f}s without GP refit)"
    return f"x={result.scenario.true_x:.3f}: " + ", ".join(parts)


def to_csv_row(result: ScenarioResult) -> list:
    return [
        result.scenario.true_x,
        *(result.stats[name].successes for name in ALGORITHMS),
        f"{result.average_time('DE'):.6f}",
        f"{result.average_time('SA'):.6f}",
        f"{result.average_time('BO'):.6f}",
        f"{result.average_search_time('BO'):.6f}",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--trials",
        type=int,
        default=BENCHMARK_TRIALS,
        help=f"repetitions per algorithm and scenario (default: {BENCHMARK_TRIALS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "benchmark_results.csv",
        help="CSV file for the results (default: results/benchmark_results.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for NumPy's global RNG (default: unseeded)",
    )
    return parser.parse_args()


def silence_library_warnings() -> None:
    """Hide repetitive skopt/sklearn warnings that flood the console."""
    warnings.filterwarnings("ignore", message="The objective has been evaluated at point")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)


def main() -> None:
    args = parse_args()
    silence_library_warnings()
    if args.seed is not None:
        np.random.seed(args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(SCENARIOS)} scenarios x {args.trials} trials "
          f"for {', '.join(ALGORITHMS)}\n")

    with args.output.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_HEADER)

        for scenario in SCENARIOS:
            result = run_scenario(scenario, args.trials)
            print(format_summary(result), flush=True)
            writer.writerow(to_csv_row(result))
            csv_file.flush()

    print(f"\nFinished. Results in {args.output}")


if __name__ == "__main__":
    main()
