# Nurse Rostering Optimization Project

This repository contains the implementation of **Mixed Integer Linear Programming (MILP)** and **Metaheuristic** approaches to solve the **Nurse Rostering (Nurse Scheduling) Problem**. Developed as a team project for the Optimization course at the *Universitat Politècnica de València (ETSINF)*.

**Authors:** Xavier Ventura Puchol, David Gilsanz Domínguez, Jinhao Zhang Guo.

## Overview

Nurse rostering is an NP-hard combinatorial optimization problem that involves constructing structured shift schedules for hospital staff over a planning horizon. The goal is to generate feasible schedules that satisfy strict operational requirements while minimizing deviations from legal contracts, hospital staffing demands, and individual nurse preferences.

## Problem Description

Problem instances are provided in JSON format under `data/instances/`, defining the planning horizon (`number_of_days`), required `skills`, daily `shifts` with fluctuating demand, and `nurses` with specific contracts and preferences.

### Hard Constraints (Feasibility)
A schedule is considered feasible if:
- At least one nurse with the required skill is assigned to every shift each day.
- No nurse is assigned to more than one shift on the same day.

### Soft Constraints (Objective Function)
The objective is to minimize the total number of deviations from the ideal schedule across the following criteria (each unit of deviation costs 1):
* **Shift Demand:** Deviations (understaffing or overstaffing) from the preferred number of nurses per day and shift.
* **Total Assignments:** Working fewer than `min_assignments` or more than `max_assignments` during the planning period.
* **Consecutive Working Days:** Violating the `min_consecutive_days` or `max_consecutive_days` limits.
* **Consecutive Free Days:** Violating the `min_consecutive_free_days` or `max_consecutive_free_days` rest limits.
* **Weekend Policies:** Failing to assign both Saturday and Sunday (`complete_weekends`) or assigning different shifts on Saturday and Sunday (`same_shift_weekend`) when a nurse works a weekend.
* **Unwanted Patterns:** Assigning forbidden consecutive shift sequences (e.g., night shift followed by an early shift).
* **Personal Requests:** Assigning a nurse on requested `days_off_requests` or to specific avoided shifts (`shift_off_requests`).

Streaks that touch the beginning or the end of the planning period are treated as complete streaks, in both approaches.

## Optimization Approaches

The project tackles the problem using two distinct methodologies:

1. **MILP model (`milp.py`):** A goal-programming model built with Google OR-Tools (`pywraplp`). The hard constraints are exact; every soft constraint is linearized with penalty variables weighted so that the objective equals the official deviation count. Streak limits use sliding windows, and minimum streaks are weighted by the number of missing days. CBC is the default solver (SCIP and HiGHS are also supported through `solver_type`). The solver time limit is the deadline minus the time already used for reading and building the model, minus a safety margin of `min(30, 0.25 * deadline)` seconds.
2. **Metaheuristic (`metaheuristic.py`):** A simulated annealing (SA) algorithm that only visits feasible schedules (no repair is needed). It starts from a randomized greedy roster and applies three moves (`CHANGE` 70 %, `SWAP` 15 %, `BLOCK` 15 %, blocks of up to 7 days), scored with an exact windowed delta evaluation. The temperature is calibrated per instance and follows a geometric cooling schedule driven by the clock, so it ends right at the time limit (default parameters: `accept0 = 0.05`, `tf = 0.001`).

### Results

All runs use one thread and a 120 s limit. `*` marks a proven optimum.

| Instance | MILP (CBC) | Metaheuristic (SA, mean of 10 seeds) |
| -------- | ---------- | ------------------------------------ |
| 01 | 162* | 162.0 |
| 02 | 185* | 185.0 |
| 03 | 198* | 198.0 |
| 04 | 232* | 232.0 |
| 05 | 213* | 213.0 |
| 06 | 132 | 21.7 (best 17) |
| 07 | 147 | 57.4 (best 57) |

CBC outperforms SCIP and HiGHS in the solver benchmark and proves optimality on instances 01–05 (the reference optima for the metaheuristic), but it remains far from the metaheuristic on the larger instances 06 and 07. The full experimental design, statistical tests (Friedman, Wilcoxon, Holm) and discussion are in the project report.

## Repository Structure

```
.
├── data/instances/                 # 01.json ... 07.json (training instances)
├── scripts/
│   ├── metaheuristic.py            # Metaheuristic class (simulated annealing)
│   ├── milp.py                     # MILP class (OR-Tools model)
│   ├── experiments_metaheuristic.py
│   ├── experiments_milp.py
│   └── tester.py                   # runs an algorithm under the time limit
├── results_milp_3solvers.csv       # MILP benchmark behind the report (CBC, SCIP, HiGHS)
├── ai_logs/                        # prompt logs of the generative AI use
└── requirements.txt
```

* `metaheuristic.py`: Contains the `Metaheuristic` class implementing `read_problem_instance()`, `run()` and `get_best_solution()`. Hyperparameters are optional constructor arguments (`seed`, `accept0`, `tf`, `p_change`, `p_swap`, `max_block`, `safety_margin`); their defaults are the best values found in the experiments.
* `milp.py`: Contains the `MILP` class (`MILP(time_deadline, problem_path, solver_type="CBC")`) with the same three public methods. After `run()`, `status` and `best_objective` are available.
* `experiments_metaheuristic.py` & `experiments_milp.py`: Reproducible scripts for hyperparameter tuning, operator selection, and solver benchmarking (see below).
* `tester.py`: Executes an algorithm within the strict time limit and checks the output format.

### Output Format
The `get_best_solution()` method returns a list of lists of strings representing the schedule for each worker per day, using `"OFF"` for unassigned days.

## Installation and Usage

```bash
pip install -r requirements.txt
```

The algorithms themselves only need the Python standard library and OR-Tools (the metaheuristic uses no external package). `click` and `func_timeout` are needed by `tester.py`, and `pandas` and `scipy` by the analysis in the experiment scripts.

### Run one algorithm

```bash
python scripts/tester.py -d 120 -i data/instances/01.json -a milp -s CBC
python scripts/tester.py -d 120 -i data/instances/01.json -a metaheuristic
```

### MILP experiments (solver benchmark)

```bash
python scripts/experiments_milp.py                                   # CBC, SCIP and HiGHS on every instance, 120 s each
python scripts/experiments_milp.py --solvers CBC SCIP --time-limit 60 --output-csv my_results.csv
python scripts/experiments_milp.py --solo-analisis results_milp_3solvers.csv   # statistics only, no solver runs
```

The benchmark writes a CSV (`results_milp.csv` by default, which is overwritten on every run; use `--output-csv` to keep previous results) and prints the mean objective, mean time, mean rank, the Friedman test and paired Wilcoxon comparisons against CBC. It can take up to about 40 minutes.

### Metaheuristic experiments

```bash
python scripts/experiments_metaheuristic.py analizar         # statistics of the saved results, no runs
python scripts/experiments_metaheuristic.py 3 4              # run only some phases
python scripts/experiments_metaheuristic.py all              # every phase, then the analysis
```

Phases: `1` pilot of the baselines' parameters, `2` comparison of six methods, `3` SA tuning, `4` hold-out validation, `5` final comparison against hill climbing, and `A`–`E` one-change-at-a-time experiments on instances 06 and 07 (E1–E9). Each phase writes a CSV to the results folder (`scripts/resultados/` by default, configurable with `--resultados`) and is skipped if its CSV already exists, so the saved CSVs let `analizar` reproduce every table without rerunning the campaign.

Runs are time-based and executed in parallel (`--trabajadores`, 10 by default). Use at most (number of cores − 1) workers: with fewer cores the runs compete for the CPU and complete fewer iterations, which changes the results. The complete campaign takes about 9 hours with 10 cores.

## Technical Constraints & Evaluation

Both models are benchmarked against baseline strategies (Random Search, a baseline Genetic Algorithm, and a baseline MILP) and competing team submissions in a tournament evaluated via average ranking across hidden test instances.

* **Language:** Python 3.10
* **Allowed Libraries:** Python Standard Library, `NumPy`, `Scikit-learn`, and `OR-Tools` (`pywraplp`)
* **Time Limit:** 120 seconds per run (including instance reading and initialization)
* **Hardware Limits:** Single-threaded execution (no parallelism), maximum 8GB RAM, and no disk read/write operations during execution

## Use of Generative AI

Generative AI was used for coding support, experiment execution and drafting. Where it was used, the errors it introduced and how they were detected and corrected are described in the project report, and the prompt logs are stored in `ai_logs/`. Every result was checked independently: costs are recomputed from scratch, the MILP objective is compared with an independent checker, and delta evaluations are compared with full evaluations.
