#!/usr/bin/env python3
"""Run one algorithm once on a cantilever measurement and plot the result.

Without ``--scenario`` the measurement used by the original demo of each
algorithm is taken (SA: measurement A, DE: measurement B, BO: x/L = 0.486).

Example:
    python run_single_experiment.py sa
    python run_single_experiment.py bo --scenario 0.724 --no-show
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from crack_detection.analysis import compute_damage_index
from crack_detection.bayesian_optimization import run_bayesian_optimization
from crack_detection.config import (
    CANTILEVER_CURVATURE_CSV,
    GOOD_FREQUENCIES,
    MEASUREMENT_A,
    MEASUREMENT_B,
    RESULTS_DIR,
    SCENARIOS,
)
from crack_detection.differential_evolution import (
    EXTENDED_DE_PARAMETERS,
    run_differential_evolution,
)
from crack_detection.plotting import (
    plot_bayesian_optimization,
    plot_damage_index,
    plot_search_path,
)
from crack_detection.simulated_annealing import (
    DEFAULT_SA_PARAMETERS,
    DEFAULT_SA_RESTARTS,
    simulated_annealing,
)

SCENARIOS_BY_X = {scenario.true_x: scenario for scenario in SCENARIOS}

DEFAULT_MEASUREMENTS = {
    "sa": MEASUREMENT_A,
    "de": MEASUREMENT_B,
    "bo": SCENARIOS_BY_X[0.486].bad_frequencies_array,
}


def run_sa(x_values: np.ndarray, errors: np.ndarray) -> plt.Figure:
    print("Running simulated annealing with adaptive cooling & reheating...")
    runs = []
    for restart in range(1, DEFAULT_SA_RESTARTS + 1):
        run = simulated_annealing(x_values, errors)
        runs.append(run)
        print(f"Restart {restart:2d}: Best x = {run.best_x:.4f}, Error = {run.best_error:.6f}")

    best = min(runs, key=lambda r: r.best_error)
    print("\nBest overall Simulated Annealing result:")
    print(f"  Best x: {best.best_x}")
    print(f"  Minimum sum of relative errors: {best.best_error}")
    print(f"  Parameters: {DEFAULT_SA_PARAMETERS}")
    return plot_search_path(
        x_values, errors, best,
        title="SA with Adaptive Cooling & Reheating",
        path_label="Best SA Path",
        solution_label="Best Overall Solution",
    )


def run_de(x_values: np.ndarray, errors: np.ndarray) -> plt.Figure:
    result = run_differential_evolution(x_values, errors, EXTENDED_DE_PARAMETERS)
    print("Differential Evolution result:")
    print(f"  Best x: {result.best_x}")
    print(f"  Error : {result.best_error}")
    print(f"  Parameters: {EXTENDED_DE_PARAMETERS}")
    return plot_search_path(
        x_values, errors, result,
        title="Differential Evolution Convergence",
        path_label="DE Best-So-Far Path",
        solution_label="DE Final Solution",
    )


def run_bo(x_values: np.ndarray, errors: np.ndarray) -> plt.Figure:
    result = run_bayesian_optimization(x_values, errors)
    print(f"BayesOpt found best index = {result.best_index}")
    print(f"Corresponding x           = {result.best_x:.6f}")
    print(f"Minimum error             = {result.best_error:.6f}")
    return plot_bayesian_optimization(x_values, errors, result)


RUNNERS = {"sa": run_sa, "de": run_de, "bo": run_bo}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("algorithm", choices=RUNNERS)
    parser.add_argument(
        "--scenario",
        type=float,
        choices=sorted(SCENARIOS_BY_X),
        help="use the test scenario with this true crack position x/L",
    )
    parser.add_argument("--seed", type=int, default=None, help="seed for NumPy's global RNG")
    parser.add_argument("--no-show", action="store_true", help="only save the figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    if args.scenario is not None:
        bad_frequencies = SCENARIOS_BY_X[args.scenario].bad_frequencies_array
        print(f"Scenario: true crack position x/L = {args.scenario}")
    else:
        bad_frequencies = DEFAULT_MEASUREMENTS[args.algorithm]
    print(f"Cracked-beam frequencies: {bad_frequencies}\n")

    x_values, errors = compute_damage_index(
        GOOD_FREQUENCIES, bad_frequencies, CANTILEVER_CURVATURE_CSV
    )

    damage_fig = plot_damage_index(x_values, errors)
    result_fig = RUNNERS[args.algorithm](x_values, errors)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    damage_fig.savefig(RESULTS_DIR / f"{args.algorithm}_damage_index.png", dpi=150)
    result_fig.savefig(RESULTS_DIR / f"{args.algorithm}_single_run.png", dpi=150)
    print(f"\nFigures saved to {RESULTS_DIR}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
