"""Common result container returned by the optimisation algorithms."""

from dataclasses import dataclass, field


@dataclass
class OptimizationResult:
    """Outcome of a single optimisation run.

    Attributes:
        best_x: Position x/L with the lowest damage index found.
        best_error: Damage index at ``best_x``.
        history: Positions recorded during the run (algorithm specific).
    """

    best_x: float
    best_error: float
    history: list[float] = field(default_factory=list)
