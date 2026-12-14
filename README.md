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
1. **MILP Model (`scripts/milp.py`):** A mathematical optimization model built with Google OR-Tools (`pywraplp`). It uses **CBC** as the default solver (selected after benchmarking against **SCIP** and **HiGHS**, proving optimality on 5/7 instances in 6–16s with an average objective of 181.3).
2. **Metaheuristic (`scripts/metaheuristic.py`):** A **Simulated Annealing (SA)** algorithm implemented in pure Python (standard library only), fully encapsulated within the `Metaheuristic` class:
   - **Initialization:** GRASP-like randomized greedy constructive heuristic prioritizing scarce skills while guaranteeing hard-constraint feasibility.
   - **Neighborhoods:** Feasibility-preserving `CHANGE` (70%), single-day `SWAP` (15%), and multi-day `BLOCK` (15%, 2–7 days) operators.
   - **Evaluation & Cooling:** Windowed incremental delta evaluation, auto-calibrated initial temperature ($T_0$ targeting 5% acceptance of worsening moves), and clock-driven geometric cooling ($t_f = 0.001$) to fit any time deadline reliably.

## Repository Structure

```text
.
├── data/
│   └── instances/                    # JSON problem instances (01.json - 07.json)
├── scripts/
│   ├── milp.py                       # MILP class (read_problem_instance, run, get_best_solution)
│   ├── metaheuristic.py              # Metaheuristic class (Simulated Annealing)
│   ├── tester.py                     # Tournament execution runner with strict timeout
│   ├── experiments_milp.py           # Benchmark script comparing CBC, SCIP, and HiGHS
│   └── experiments_metaheuristic.py  # Hyperparameter tuning and operator experiments
├── requirements.txt                  # Python dependencies
```

### Output Format
The `get_best_solution()` method returns a list of lists of strings representing the schedule for each worker per day, using `"OFF"` for unassigned days.

## Usage

### 1. Environment Setup
Requires Python 3.10+. Install the dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 2. Running a Single Instance (`scripts/tester.py`)
Run either algorithm under tournament conditions with a strict time limit:

```bash
# MILP (CBC by default)
python scripts/tester.py -d 120 -i data/instances/01.json -a milp

# MILP with a specific solver (CBC, SCIP, HIGHS)
python scripts/tester.py -d 120 -i data/instances/01.json -a milp -s CBC

# Metaheuristic (Simulated Annealing)
python scripts/tester.py -d 120 -i data/instances/01.json -a metaheuristic
```

### Example Output

```console
$ python scripts/tester.py -d 10 -i data/instances/01.json -a metaheuristic
Algorithm : METAHEURISTIC
Instance  : data/instances/01.json
Time      : 9.00s / 10s
Status    : FINISHED
Objective : 164
Solution  : Valid format (49 nurses x 28 days)
```

### 3. Running the MILP Benchmark
Execute the benchmark across all instances in `data/instances/` (120s limit per run, comparing CBC, SCIP, and HiGHS):

```bash
python scripts/experiments_milp.py
```

Custom parameters example:

```bash
python scripts/experiments_milp.py --instances-dir ./data/instances --time-limit 120 --solvers CBC SCIP HIGHS --output-csv results_milp.csv
```

## Technical Constraints & Evaluation

Both models are benchmarked against baseline strategies (Random Search, a baseline Genetic Algorithm, and a baseline MILP) and competing team submissions in a tournament evaluated via average ranking across hidden test instances.

- **Language:** Python 3.10
- **Allowed Libraries:** Python Standard Library, `NumPy`, `Scikit-learn`, and `OR-Tools` (`pywraplp`)
- **Time Limit:** 120 seconds per run (including instance reading and initialization)
- **Hardware Limits:** Single-threaded execution (no parallelism), maximum 8GB RAM, and no disk read/write operations during execution
