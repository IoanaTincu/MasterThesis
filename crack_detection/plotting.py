"""Matplotlib figures for the crack-detection experiments."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .analysis import load_curvature_data, relative_frequency_shift
from .bayesian_optimization import BayesOptResult
from .config import DEFAULT_MODES, EPSILON
from .results import OptimizationResult

X_LABEL = "Normalized Position along Beam (x/L)"
Y_LABEL = "Sum of Relative Errors"


def plot_damage_index(x_values: np.ndarray, errors: np.ndarray) -> plt.Figure:
    """Plot the damage index (sum of relative errors) along the beam."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, errors, "o-", label="Sum of Relative Errors")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title("Crack Detection: Sum of Relative Errors vs. x")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_rfs_vs_curvature(
    good_frequencies: np.ndarray,
    bad_frequencies: np.ndarray,
    csv_file: str | Path,
    x_position: float,
    modes: Sequence[int] = DEFAULT_MODES,
    epsilon: float = EPSILON,
) -> plt.Figure:
    """Bar chart of normalised RFS vs. normalised curvature at one position."""
    rfs = relative_frequency_shift(good_frequencies, bad_frequencies, epsilon)
    rfs_normalized = rfs / np.max(np.abs(rfs))

    data = load_curvature_data(csv_file, list(modes))
    if x_position not in data.index:
        raise ValueError(f"x_position {x_position} not found in CSV index.")

    curvature = data.loc[x_position].to_numpy(dtype=float)
    curvature = np.where(np.abs(curvature) < epsilon, epsilon, curvature)
    curvature_normalized = curvature / np.max(curvature)

    positions = np.arange(len(modes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(positions - width / 2, rfs_normalized, width, label="Normalized RFS")
    ax.bar(positions + width / 2, curvature_normalized, width, label="Normalized Curvature")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"Mode {i + 1}" for i in modes])
    ax.set_ylabel("Normalized Value")
    mode_numbers = ", ".join(str(i + 1) for i in modes)
    ax.set_title(f"Modes {mode_numbers} at x/L = {x_position:.3f}")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    fig.tight_layout()
    return fig


def plot_search_path(
    x_values: np.ndarray,
    errors: np.ndarray,
    result: OptimizationResult,
    title: str,
    path_label: str,
    solution_label: str,
) -> plt.Figure:
    """Plot the damage index with the search path and best solution (SA/DE)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, errors, marker="o", linestyle="-", label="Data Points")
    ax.plot(
        result.history,
        np.interp(result.history, x_values, errors),
        color="orange",
        marker="o",
        linestyle="-",
        markersize=3,
        label=path_label,
    )
    ax.scatter(result.best_x, result.best_error, color="red", label=solution_label, zorder=15)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_bayesian_optimization(
    x_values: np.ndarray,
    errors: np.ndarray,
    result: BayesOptResult,
) -> plt.Figure:
    """Plot BO samples together with the refitted GP surrogate (mean +/- 2 sigma)."""
    mean, std = result.surrogate_mean, result.surrogate_std

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, errors, "b-", lw=2, label="True sum_rel_errors")
    ax.scatter(
        result.sampled_x,
        result.sampled_errors,
        c="red",
        s=50,
        alpha=0.8,
        label="BO samples",
        zorder=5,
    )
    ax.plot(x_values, mean, "g--", lw=2, label="Refit GP mean")
    ax.fill_between(
        x_values, mean - 2 * std, mean + 2 * std, color="green", alpha=0.2, label="GP ±2σ"
    )
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title("Bayesian Optimization Samples + Refit GP Surrogate")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_best_position_frequency(
    x_values: np.ndarray,
    best_positions: np.ndarray,
    title: str,
) -> plt.Figure:
    """Bar chart of how often each position was returned as the best one."""
    unique_x, counts = np.unique(best_positions, return_counts=True)
    order = np.argsort(unique_x)
    unique_x, counts = unique_x[order], counts[order]

    grid_spacing = x_values[1] - x_values[0]
    bar_width = min(grid_spacing * 10.0, 1.0)
    n_runs = len(best_positions)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(unique_x, counts, width=bar_width, edgecolor="k", linewidth=1)
    for x, count in zip(unique_x, counts):
        ax.text(x, count + 1, f"{count}\n({x:.3f})", ha="center", va="bottom", fontsize=9)

    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(f"Count (out of {n_runs})")
    ax.set_title(title)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig
