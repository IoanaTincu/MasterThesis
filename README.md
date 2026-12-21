# Crack Localisation in a Cantilever Beam

Locates a crack in a cantilever (fixed-free) beam from the shift of its first
four natural frequencies. The method compares relative frequency shifts (RFS)
with squared mode-shape curvatures at each position along the beam. The
position where they agree best (minimum *sum of relative errors*) is the
estimated crack location. Three optimisers search for this minimum:

| Algorithm | Module | Notes |
|---|---|---|
| Simulated Annealing (SA) | `crack_detection/simulated_annealing.py` | adaptive cooling + reheating, best of 19 restarts; hyperparameters tuned with Optuna |
| Bayesian Optimisation (BO) | `crack_detection/bayesian_optimization.py` | `skopt.gp_minimize` (EI, 40 calls, 10 random starts) + refitted GP surrogate |
| Differential Evolution (DE) | `crack_detection/differential_evolution.py` | discrete index encoding, F = 0.8, CR = 0.9 |

## Project structure

```
MasterThesis/
├── crack_detection/            # library code
│   ├── config.py               # beam data, test scenarios, benchmark settings
│   ├── analysis.py             # damage index (sum of relative errors)
│   ├── simulated_annealing.py
│   ├── bayesian_optimization.py
│   ├── differential_evolution.py
│   ├── hyperparameter_tuning.py  # Optuna study for SA
│   ├── plotting.py
│   └── results.py
├── data/
│   ├── data_fixed-free.csv     # squared normalised curvature, modes 1-8
│   └── default_good_freq.csv   # undamaged natural frequencies
├── results/                    # generated CSVs and figures
├── run_all_scenarios.py        # benchmark: all scenarios x all algorithms
├── run_single_experiment.py    # one run of one algorithm + plot
├── run_bulk_experiment.py      # SA/DE repeated 1000x, histogram of results
└── tune_hyperparameters.py     # Optuna tuning of SA
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Usage

```bash
# Benchmark all 11 test scenarios, 1000 trials per algorithm (takes many hours:
# BO needs ~5 s per run)
python run_all_scenarios.py

# Quick check with fewer trials and a reproducible seed
python run_all_scenarios.py --trials 10 --seed 0 --output results/quick.csv

# Single runs with plots
python run_single_experiment.py sa
python run_single_experiment.py de
python run_single_experiment.py bo --scenario 0.724

# Distribution of best positions over repeated runs
python run_bulk_experiment.py sa
python run_bulk_experiment.py de

# Hyperparameter tuning of SA
python tune_hyperparameters.py
```

## Benchmark methodology

* The damage index is computed once per scenario using modes 1-4.
* In each trial DE, SA and BO run in that order. Each run is timed with
  `time.perf_counter`.
* A run succeeds if `|x_found - x_true| <= 1e-6`, i.e. it finds the
  exact grid point.
* The output CSV holds the success count and average run time per algorithm
  for each scenario. BO has two time columns: `BO_time_avg_with_refit`
  (full run, including the post-hoc GP surrogate refit used for plotting) and
  `BO_time_avg_without_refit` (the `gp_minimize` search only). The refit is
  timed inside `run_bayesian_optimization` (`BayesOptResult.surrogate_fit_time`)
  and subtracted from the measured wall-clock time of the same run.

BO draws a new `gp_minimize` seed from NumPy's global RNG on every run, so
its trials differ just like those of SA and DE. Pass `--seed` to make the
whole benchmark reproducible.
