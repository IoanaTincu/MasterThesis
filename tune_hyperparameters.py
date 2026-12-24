#!/usr/bin/env python3
"""Tune the Simulated Annealing or Differential Evolution hyperparameters with Optuna.

Uses cantilever measurement A, a CMA-ES sampler (seed 42) and Hyperband
pruning for both algorithms. The objective is the mean best damage index over
repeated runs. The measurement is not one of the benchmark scenarios, so the
tuning does not leak into the benchmark results.

Example:
    python tune_hyperparameters.py            # SA (default)
    python tune_hyperparameters.py de
    python tune_hyperparameters.py de --n-trials 20
"""

import argparse

import numpy as np

from crack_detection.analysis import compute_damage_index
from crack_detection.config import CANTILEVER_CURVATURE_CSV, GOOD_FREQUENCIES, MEASUREMENT_A
from crack_detection.hyperparameter_tuning import (
    tune_differential_evolution,
    tune_simulated_annealing,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "algorithm",
        nargs="?",
        choices=("sa", "de"),
        default="sa",
        help="algorithm to tune (default: sa)",
    )
    parser.add_argument(
        "--n-trials", type=int, default=100, help="number of Optuna trials (default: 100)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed for the CMA-ES sampler and NumPy's global RNG (default: 42)",
    )
    return parser.parse_args()


def report_sa(study) -> None:
    best = study.best_params
    print("Best SA + restart-count parameters found by Optuna:")
    print(f"  T0         = {best['T0']:.4f}")
    print(f"  alpha      = {best['alpha']:.5f}")
    print(f"  step_std   = {best['step_std']:.4f}")
    print(f"  iterations = {best['iterations']}")
    print(f"  num_trials = {best['num_trials']}")
    print(f"  mean error = {study.best_value:.6f}")


def report_de(study) -> None:
    best = study.best_params
    print("Best DE parameters found by Optuna:")
    print(f"  F               = {best['F']:.4f}")
    print(f"  CR              = {best['CR']:.4f}")
    print(f"  population_size = {best['population_size']}")
    print(f"  generations     = {best['generations']}")
    print(f"  mean error      = {study.best_value:.6f}")
    evaluations = best["population_size"] * (best["generations"] + 1)
    print(f"  error evaluations per run = {evaluations}")


TUNERS = {
    "sa": (tune_simulated_annealing, report_sa),
    "de": (tune_differential_evolution, report_de),
}


def main() -> None:
    args = parse_args()
    # The objective runs stochastic algorithms; seed them so the study is repeatable.
    np.random.seed(args.seed)

    x_values, errors = compute_damage_index(
        GOOD_FREQUENCIES, MEASUREMENT_A, CANTILEVER_CURVATURE_CSV
    )

    tune, report = TUNERS[args.algorithm]
    study = tune(x_values, errors, n_trials=args.n_trials, seed=args.seed)
    report(study)

    finished = [t for t in study.trials if t.state.name == "COMPLETE"]
    ties = sum(t.value == study.best_value for t in finished)
    print(f"\n{len(finished)} of {len(study.trials)} trials finished; "
          f"{ties} reached the best value (ties).")


if __name__ == "__main__":
    main()
