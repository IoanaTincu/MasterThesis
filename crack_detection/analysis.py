"""Damage-index computation based on relative frequency shifts (RFS).

For every candidate crack position x/L the ratio between squared mode-shape
curvature and RFS should be identical across all modes if the crack is located
at x/L. The damage index is the sum of relative deviations of these ratios from
their mean; its minimum indicates the most likely crack position.
"""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import DEFAULT_MODES, EPSILON


def relative_frequency_shift(
    good_frequencies: np.ndarray,
    bad_frequencies: np.ndarray,
    epsilon: float = EPSILON,
) -> np.ndarray:
    """Return RFS = (f_good - f_bad) / f_good with near-zero values replaced."""
    rfs = (good_frequencies - bad_frequencies) / good_frequencies
    return np.where(np.abs(rfs) < epsilon, epsilon, rfs)


def load_curvature_data(
    csv_file: str | Path,
    modes: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Load the squared normalised curvature table.

    The index is converted to numeric x/L values, incomplete rows are dropped
    and the beam end (x/L == 1.0) is excluded. If ``modes`` is given, only the
    columns of those zero-based mode indices are kept.
    """
    data = pd.read_csv(csv_file, header=0, index_col=0, skip_blank_lines=True)
    data.index = pd.to_numeric(data.index.astype(str).str.strip(), errors="coerce")
    data = data.dropna(axis=0, how="any")
    data = data[data.index != 1.0]

    if modes is not None:
        selected_columns = [data.columns[i] for i in modes]
        data = data[selected_columns]

    return data


def compute_damage_index(
    good_frequencies: np.ndarray,
    bad_frequencies: np.ndarray,
    csv_file: str | Path,
    modes: Sequence[int] | None = DEFAULT_MODES,
    epsilon: float = EPSILON,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the sum of relative errors at each position along the beam.

    Args:
        good_frequencies: Natural frequencies of the undamaged beam.
        bad_frequencies: Natural frequencies of the cracked beam.
        csv_file: Path to the squared normalised curvature CSV.
        modes: Zero-based mode indices to use; ``None`` uses all modes.
        epsilon: Small constant that prevents division by zero.

    Returns:
        x_values: Normalised positions x/L.
        sum_rel_errors: Damage index (sum of relative errors) at each x/L.
    """
    safe_rfs = relative_frequency_shift(good_frequencies, bad_frequencies, epsilon)
    data = load_curvature_data(csv_file, None if modes is None else list(modes))

    x_values = data.index.values
    curvature_rows = data.to_numpy(dtype=float)

    sum_rel_errors = np.empty(len(curvature_rows))
    for row_idx, curvature in enumerate(curvature_rows):
        curvature = np.where(np.abs(curvature) < epsilon, epsilon, curvature)

        # Inverse damage parameter: 1 / gamma = curvature / RFS
        inv_gamma = curvature / safe_rfs

        mean_inv_gamma = np.mean(inv_gamma)
        if np.abs(mean_inv_gamma) < epsilon:
            mean_inv_gamma = epsilon

        relative_errors = np.abs(inv_gamma - mean_inv_gamma) / mean_inv_gamma
        sum_rel_errors[row_idx] = np.sum(relative_errors)

    return x_values, sum_rel_errors
