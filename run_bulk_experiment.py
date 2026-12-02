#!/usr/bin/env python3
"""Repeat SA or DE many times and plot how often each position wins.

Uses cantilever measurement B, as in the original bulk experiments:

* SA: each run is the best of ``DEFAULT_SA_RESTARTS`` (19) restarts.
* DE: each run uses the extended settings (population 30, 200 generations).

Example:
    python run_bulk_experiment.py sa
    python run_bulk_experiment.py de --runs 200 --no-show
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from crack_detection.analysis import compute_damage_index
from crack_detection.config import (
    BULK_RUNS,
    CANTILEVER_CURVATURE_CSV,
    GOOD_FREQUENCIES,
    MEASUREMENT_B,
    RESULTS_DIR,
)
from crack_detection.differential_evolution import (
    EXTENDED_DE_PARAMETERS,
    run_differential_evolution,
)
from crack_detection.plotting import plot_best_position_frequency
from crack_detection.simulated_annealing import run_simulated_annealing

ALGORITHMS = {
    "sa": (
        lambda x, e: run_simulated_annealing(x, e).best_x,
        "Frequency of Best Crack Position over {n} Experiments",
    ),
    "de": (
        lambda x, e: run_differential_evolution(x, e, EXTENDED_DE_PARAMETERS).best_x,
        "DE: Frequency of Best Crack Position over {n} Runs",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument(
        "--runs", type=int, default=BULK_RUNS, help=f"number of runs (default: {BULK_RUNS})"
    )
    parser.add_argument("--seed", type=int, default=None, help="seed for NumPy's global RNG")
    parser.add_argument("--no-show", action="store_true", help="only save the figure")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    x_values, errors = compute_damage_index(
        GOOD_FREQUENCIES, MEASUREMENT_B, CANTILEVER_CURVATURE_CSV
    )

    run_once, title = ALGORITHMS[args.algorithm]
    best_positions = np.array([run_once(x_values, errors) for _ in range(args.runs)])

    unique_x, counts = np.unique(best_positions, return_counts=True)
    print(f"{args.algorithm.upper()} best positions over {args.runs} runs:")
    for x, count in zip(unique_x, counts):
        print(f"  x/L = {x:.3f}: {count}")

    fig = plot_best_position_frequency(x_values, best_positions, title.format(n=args.runs))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f"{args.algorithm}_bulk_experiment.png"
    fig.savefig(output, dpi=150)
    print(f"\nFigure saved to {output}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
