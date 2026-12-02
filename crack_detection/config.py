"""Experiment configuration for the cantilever (fixed-free) beam.

All constants used by the experiments live here so that the scripts and the
algorithm modules share a single source of truth.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

#: Squared normalised mode-shape curvature of the cantilever beam
#: (index: x/L, columns: "mode 1" ... "mode 8").
CANTILEVER_CURVATURE_CSV = DATA_DIR / "data_fixed-free.csv"

# ---------------------------------------------------------------------------
# Beam and analysis settings
# ---------------------------------------------------------------------------
#: Natural frequencies [Hz] of the undamaged cantilever beam (modes 1-4).
GOOD_FREQUENCIES = np.array([4.0898875, 25.626546, 71.7547, 140.6276])

#: Zero-based indices of the vibration modes used in the analysis.
DEFAULT_MODES = (0, 1, 2, 3)

#: Small constant that prevents division by zero.
EPSILON = 1e-12


# ---------------------------------------------------------------------------
# Test scenarios
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """A single crack with a known position and its measured frequencies."""

    true_x: float
    bad_frequencies: tuple[float, ...]

    @property
    def bad_frequencies_array(self) -> np.ndarray:
        return np.array(self.bad_frequencies)


#: Cracked-beam frequencies for known crack positions (x/L) on the cantilever.
#: The scenario at x/L = 0.160 was disabled in the original benchmark and is
#: therefore kept out of the active list.
SCENARIOS: tuple[Scenario, ...] = (
    Scenario(0.034, (4.045295165, 25.41086103, 71.29162699, 139.9644108)),
    Scenario(0.288, (4.071814686, 25.60315798, 71.39114897, 140.2604982)),
    Scenario(0.338, (4.075531655, 25.56798562, 71.404525, 140.5964223)),
    Scenario(0.486, (4.083670228, 25.47336461, 71.75182685, 139.8021504)),
    Scenario(0.512, (4.084682696, 25.46802407, 71.74828707, 139.7996931)),
    Scenario(0.526, (4.085180188, 25.46705387, 71.73169608, 139.853626)),
    Scenario(0.542, (4.085709196, 25.46757244, 71.70099339, 139.9555079)),
    Scenario(0.724, (4.089215845, 25.55702933, 71.26625271, 140.0709586)),
    Scenario(0.788, (4.089637779, 25.59325429, 71.40191511, 139.6646287)),
    Scenario(0.838, (4.089797979, 25.61236645, 71.56344587, 139.8527608)),
    Scenario(0.938, (4.089885384, 25.62609804, 71.74619849, 140.5731103)),
)

DISABLED_SCENARIOS: tuple[Scenario, ...] = (
    Scenario(0.160, (4.060647006, 25.61175438, 71.71539639, 140.1549286)),
)

#: Additional cracked-beam measurements (unknown crack position) used by the
#: single-run demos, the bulk experiments and the hyperparameter tuning.
MEASUREMENT_A = np.array([4.0401, 23.843, 70.97, 134.32])
MEASUREMENT_B = np.array([3.8855, 25.278, 67.839, 137.93])

# ---------------------------------------------------------------------------
# Benchmark settings
# ---------------------------------------------------------------------------
#: Independent repetitions of every algorithm per scenario.
BENCHMARK_TRIALS = 1000

#: A run is a success if |found x - true x| <= this tolerance.
SUCCESS_TOLERANCE = 1e-6

#: Number of repetitions in the bulk (frequency-of-best-position) experiments.
BULK_RUNS = 1000
