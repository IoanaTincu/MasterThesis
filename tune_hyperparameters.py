#!/usr/bin/env python3
"""Tune the Simulated Annealing hyperparameters with Optuna.

Uses cantilever measurement A, a CMA-ES sampler (seed 42) and Hyperband
pruning, as in the original tuning script.

Example:
    python tune_hyperparameters.py
    python tune_hyperparameters.py --n-trials 20
"""

import argparse

from crack_detection.analysis import compute_damage_index
from crack_detection.config import CANTILEVER_CURVATURE_CSV, GOOD_FREQUENCIES, MEASUREMENT_A
from crack_detection.hyperparameter_tuning import tune_simulated_annealing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--n-trials", type=int, default=100, help="number of Optuna trials (default: 100)"
    )
    parser.add_argument("--seed", type=int, default=42, help="CMA-ES sampler seed (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x_values, errors = compute_damage_index(
        GOOD_FREQUENCIES, MEASUREMENT_A, CANTILEVER_CURVATURE_CSV
    )

    study = tune_simulated_annealing(x_values, errors, n_trials=args.n_trials, seed=args.seed)

    best = study.best_params
    print("Best SA + restart-count parameters found by Optuna:")
    print(f"  T0         = {best['T0']:.4f}")
    print(f"  alpha      = {best['alpha']:.5f}")
    print(f"  step_std   = {best['step_std']:.4f}")
    print(f"  iterations = {best['iterations']}")
    print(f"  num_trials = {best['num_trials']}")
    print(f"  mean error = {study.best_value:.6f}")


if __name__ == "__main__":
    main()
