# Nurse Rostering Optimization Project

This repository contains the implementation of **Mixed Integer Linear Programming (MILP)** and **Metaheuristic** approaches to solve the **Nurse Rostering (Nurse Scheduling) Problem**. Developed as a team project for the Optimization course at the *Universitat Politècnica de València (ETSINF)*.

## Overview

Nurse rostering is an NP-hard combinatorial optimization problem that involves constructing structured shift schedules for hospital staff over a planning horizon. The goal is to generate feasible schedules that satisfy strict operational requirements while minimizing deviations from legal contracts, hospital staffing demands, and individual nurse preferences.

## Problem Description

Problem instances are provided in JSON format under `data/instances/`, defining the planning horizon (`number_of_days`), required `skills`, daily `shifts` with fluctuating demand, and `nurses` with specific contracts and preferences.

### Hard Constraints (Feasibility)
A schedule is considered feasible if:
- At least one nurse with the required skill is assigned to every shift each day.
- No nurse is assigned to more than one shift on the same day.

### Soft Constraints (Objective Function)
The objective is to minimize the total number of deviations from the ideal schedule across the following criteria:
- **Shift Demand:** Deviations (understaffing or overstaffing) from the preferred number of nurses per day and shift.
- **Total Assignments:** Working fewer than `min_assignments` or more than `max_assignments` during the planning period.
- **Consecutive Working Days:** Violating the `min_consecutive_days` or `max_consecutive_days` limits.
- **Consecutive Free Days:** Violating the `min_consecutive_free_days` or `max_consecutive_free_days` rest limits.
- **Weekend Policies:** Failing to assign both Saturday and Sunday (`complete_weekends`) or assigning different shifts on Saturday and Sunday (`same_shift_weekend`) when a nurse works a weekend.
- **Unwanted Patterns:** Assigning forbidden consecutive shift sequences (e.g., night shift followed by an early shift).
- **Personal Requests:** Assigning a nurse on requested `days_off` or to specific avoided shifts (`shift_off`).

## Optimization Approaches

The project tackles the problem using two distinct methodologies:
1. **MILP Model (`milp.py`):** A mathematical optimization model built with Google OR-Tools (`pywraplp`). It uses **CBC** as the default solver (selected after benchmarking against **SCIP** and **HiGHS** across all 7 instances).
2. **Metaheuristic (`metaheuristic.py`):** A heuristic search algorithm designed to respect hard constraints while optimizing soft constraint penalties within the 120-second limit *(update with your specific algorithm, e.g., Genetic Algorithm / Simulated Annealing / Tabu Search)*.

## Repository Structure

```text
.
├── data/
│   └── instances/                    # JSON problem instances (01.json - 07.json)
├── scripts/
│   ├── experiments_milp.py           # Benchmark script comparing CBC, SCIP, and HiGHS
│   └── experiments_metaheuristic.py  # Hyperparameter tuning and operator experiments
├── milp.py                           # MILP class (read_problem_instance, run, get_best_solution)
├── metaheuristic.py                  # Metaheuristic class
└── tester.py                         # Tournament execution template with time limit
```

### Output Format
The `get_best_solution()` method returns a list of lists of strings representing the schedule for each worker per day, using `"OFF"` for unassigned days.

## Usage

### 1. Environment Setup
Requires Python 3.10+. Install the allowed dependencies:

```bash
pip install ortools numpy scikit-learn
```

### 2. Running the MILP Benchmark
Execute the benchmark across all instances in `data/instances/` (120s limit per run, comparing CBC, SCIP, and HiGHS):

```bash
python scripts/experiments_milp.py
```

You can customize the instances directory, time limit, solvers, and output CSV:

```bash
python scripts/experiments_milp.py --instances-dir ./data/instances --time-limit 120 --solvers CBC SCIP HIGHS --output-csv results_milp.csv
```

### 3. Running a Single Instance (`tester.py`)
To test either algorithm under tournament conditions:

```bash
python tester.py
```

## Technical Constraints & Evaluation

Both models are benchmarked against baseline strategies (Random Search, a baseline Genetic Algorithm, and a baseline MILP) and competing team submissions in a tournament evaluated via average ranking across hidden test instances.

- **Language:** Python 3.10
- **Allowed Libraries:** Python Standard Library, `NumPy`, `Scikit-learn`, and `OR-Tools` (`pywraplp`)
- **Time Limit:** 120 seconds per run (including instance reading and initialization)
- **Hardware Limits:** Single-threaded execution (no parallelism), maximum 8GB RAM, and no disk read/write operations during execution
