"""Crack localisation in a cantilever beam using metaheuristic optimisation.

The damage index along the beam is derived from relative frequency shifts and
mode-shape curvatures; three optimisers search for its minimum:

* Simulated Annealing (``simulated_annealing``), tuned with Optuna
  (``hyperparameter_tuning``)
* Bayesian Optimisation (``bayesian_optimization``)
* Differential Evolution (``differential_evolution``), also tuned with Optuna

The Optuna module is not imported here so that the package can be used without
Optuna installed.
"""

from .analysis import compute_damage_index
from .bayesian_optimization import BayesOptResult, run_bayesian_optimization
from .differential_evolution import differential_evolution, run_differential_evolution
from .results import OptimizationResult
from .simulated_annealing import run_simulated_annealing, simulated_annealing

__all__ = [
    "BayesOptResult",
    "OptimizationResult",
    "compute_damage_index",
    "differential_evolution",
    "run_bayesian_optimization",
    "run_differential_evolution",
    "run_simulated_annealing",
    "simulated_annealing",
]
