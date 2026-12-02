"""Differential Evolution on a discrete set of beam positions."""

from dataclasses import asdict, dataclass

import numpy as np

from .results import OptimizationResult


@dataclass(frozen=True)
class DEParameters:
    """Differential Evolution hyperparameters.

    Attributes:
        population_size: Number of individuals in the population.
        mutation_factor: Differential weight F.
        crossover_rate: Probability CR of taking the mutant.
        generations: Number of generations to evolve.
    """

    population_size: int = 20
    mutation_factor: float = 0.8
    crossover_rate: float = 0.9
    generations: int = 100


#: Settings used in the benchmark over all test scenarios.
DEFAULT_DE_PARAMETERS = DEParameters()

#: Larger population and more generations, used in the single-run demo and
#: the bulk experiment.
EXTENDED_DE_PARAMETERS = DEParameters(population_size=30, generations=200)


def differential_evolution(
    x_values: np.ndarray,
    errors: np.ndarray,
    population_size: int = DEFAULT_DE_PARAMETERS.population_size,
    mutation_factor: float = DEFAULT_DE_PARAMETERS.mutation_factor,
    crossover_rate: float = DEFAULT_DE_PARAMETERS.crossover_rate,
    generations: int = DEFAULT_DE_PARAMETERS.generations,
) -> OptimizationResult:
    """Run Differential Evolution over a discrete error array.

    Each individual is a continuous index in ``[0, n_points - 1]`` which is
    rounded to the nearest integer for evaluation. Individuals are updated in
    place during a generation (the population is not double-buffered).

    Returns:
        The best position, its error and the best-so-far position recorded
        after initialisation and after every generation.
    """
    n_points = len(x_values)
    max_index = n_points - 1

    def to_index(individual: float) -> int:
        return int(np.clip(round(individual), 0, max_index))

    def fitness_of(individual: float) -> float:
        return errors[to_index(individual)]

    # Initialise the population uniformly over the index range.
    population = np.random.uniform(0, max_index, size=population_size)
    fitness = np.array([fitness_of(individual) for individual in population])

    best_member = np.argmin(fitness)
    best = population[best_member]
    best_fitness = fitness[best_member]
    history = [x_values[int(round(best))]]

    for _ in range(generations):
        for i in range(population_size):
            # Mutation: combine three distinct individuals other than i.
            others = [j for j in range(population_size) if j != i]
            r1, r2, r3 = np.random.choice(others, 3, replace=False)
            mutant = population[r1] + mutation_factor * (population[r2] - population[r3])
            mutant = np.clip(mutant, 0, max_index)

            # Crossover (single gene): take the mutant with probability CR.
            trial = mutant if np.random.rand() < crossover_rate else population[i]

            # Greedy selection.
            trial_fitness = fitness_of(trial)
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness
                if trial_fitness < best_fitness:
                    best = trial
                    best_fitness = trial_fitness

        history.append(x_values[int(round(best))])

    return OptimizationResult(x_values[int(round(best))], best_fitness, history)


def run_differential_evolution(
    x_values: np.ndarray,
    errors: np.ndarray,
    parameters: DEParameters = DEFAULT_DE_PARAMETERS,
) -> OptimizationResult:
    """Run Differential Evolution with a parameter set."""
    return differential_evolution(x_values, errors, **asdict(parameters))
