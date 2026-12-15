"""
Example of how to call this file from the terminal:
    python tester.py -d 120 -i data/instances/01.json
    python tester.py --deadline 120 --instance data/instances/01.json --algorithm milp --solver CBC
    python tester.py --deadline 120 --instance data/instances/01.json --algorithm metaheuristic
"""

import time
import click
from func_timeout import func_timeout, FunctionTimedOut

from milp import MILP
from metaheuristic import Metaheuristic


@click.command()
@click.option(
    "-d",
    "--deadline",
    type=int,
    default=120,
    help="Execution deadline in seconds",
)
@click.option(
    "-i",
    "--instance",
    type=click.Path(exists=True),
    required=True,
    help="Path to the problem instance to be solved",
)
@click.option(
    "-a",
    "--algorithm",
    type=click.Choice(["milp", "metaheuristic"], case_sensitive=False),
    default="milp",
    help="Algorithm to run (milp or metaheuristic)",
)
@click.option(
    "-s",
    "--solver",
    type=str,
    default="CBC",
    help="Solver type for MILP (e.g., CBC, SCIP, HIGHS)",
)
def run_algorithm(deadline, instance, algorithm, solver):
    if algorithm.lower() == "milp":
        algo = MILP(deadline, instance, solver_type=solver)
    else:
        algo = Metaheuristic(deadline, instance)

    timed_out = False
    t1 = time.time()
    try:
        func_timeout(deadline, algo.run)
        total_time = time.time() - t1
    except FunctionTimedOut:
        total_time = deadline
        timed_out = True

    solution = algo.get_best_solution()
    status = getattr(algo, "status", "TIMEOUT" if timed_out else "FINISHED")
    objective = getattr(algo, "best_objective", None)

    print(f"Algorithm : {algorithm.upper()}" + (f" ({solver})" if algorithm.lower() == "milp" else ""))
    print(f"Instance  : {instance}")
    print(f"Time      : {total_time:.2f}s / {deadline}s" + (" (TIMED OUT)" if timed_out else ""))
    print(f"Status    : {status}")
    if objective is not None:
        print(f"Objective : {objective}")

    if solution is None:
        print("Solution  : None (no feasible solution found)")
    else:
        n_nurses = len(solution)
        n_days = len(solution[0]) if n_nurses > 0 else 0
        print(f"Solution  : Valid format ({n_nurses} nurses x {n_days} days)")


if __name__ == "__main__":
    run_algorithm()