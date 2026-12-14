import json
from ortools.linear_solver import pywraplp
import time

class MILP:
    """
    In this class you should implement your MILP model proposal. The code that you submit for the tournament should be 
    included in this class. Please, bear in mind that the current template includes all the mandatory methods, but you can implement any
    other method that you need to. In fact, you are highly encouraged to make a good software design a decompose the behavior of your algorithm
    into several iindependent components or methods.

    The HEADERS for the provided methods CANNOT be modified. Failing to do so will result in your algorithm not participating in the tournament.
    """

    def read_problem_instance(self, problem_path):
        """
        TODO: This method is MANDATORY. The goal of this method is reading a hard drive path that contains a text file with a problem instance.
        The method should read all of the information in the problem instance and store it inside attributes of the Metaheuristic object. 
        This method SHOULD NOT SEARCH nor carry out tasks that indirectly contribute to searching. Typically, you will prepare
        data structures to hold relevant information from the problem instance. Please, DO NOT BUILD THE MODEL in this method. The model should be built in the run() method.
        Args:
            problem_path: Text file that contains information about a problem instance
        """
        with open(problem_path, 'r', encoding='utf-8') as file:
            self.data = json.load(file)
        self.nurses = self.data["nurses"]
        self.shifts = self.data["shifts"]
        self.num_days = self.data["number_of_days"]
        

    def get_best_solution(self):
        """
        This method is used to return EXTERNALLY the best solution found so far in the metaheuristic. The solution should be returned in a very
        specific format. For that, you are addressed to the project specification. Please, bear in mind that, INTERNALLY, you can represent
        solutions in any format that you see fit. However, externally, solutions should always be returned in the same way in order to participate in the tournament.
        If you follow this template, self.best_solution should contain the best solution found so far and you should return that solution encoded in the specified format.
        If the returned solution does not follow the format specified in the project specification, you will be disqualified from the tournament.
        """
        return self.best_solution


    def run(self):
        """
        This method is in charge of reading the problem instance from a file and then executing the whole logic of the metaheuristic, including initialization
        and the main search procedure.
        TODO: You should implement from the pass statement.
        """
        self.read_problem_instance(self.problem_path)
        t1 = time.time()
        solver = pywraplp.Solver.CreateSolver(self.solver_type)
        if solver is None:  # respaldo si el solver no está disponible
            solver = pywraplp.Solver.CreateSolver('CBC')

        solver.SetNumThreads(1)

        weekends = [(7 * w + 5, 7 * w + 6) for w in range(self.num_days // 7)]
        patterns = {
            nurse["nurse_id"]: [p.split("-") for p in nurse.get("unwanted_patterns", [])]
            for nurse in self.nurses
        }

        vars_dict = self._create_variables(solver, weekends, patterns)
        self._add_hard_constraints(solver, vars_dict)
        self._add_soft_constraints(solver, vars_dict, weekends, patterns)
        self._set_objective(solver, vars_dict)

        print(f"Variables: {solver.NumVariables()}")
        print(f"Restricciones: {solver.NumConstraints()}")

        t2 = time.time()
        safety_margin = min(10.0, self.time_deadline * 0.1)
        remaining_ms = int(max(1.0, self.time_deadline - (t2 - t1) - safety_margin) * 1000)
        solver.SetTimeLimit(remaining_ms)

        result_type = solver.Solve()

        if result_type in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            self.best_solution = self._extract_solution(vars_dict["x"])
            self.best_objective = solver.Objective().Value()
            self.status = "OPTIMAL" if result_type == pywraplp.Solver.OPTIMAL else "FEASIBLE"
        else:
            self.status = "NO_SOLUTION"

    def __init__(self,time_deadline,problem_path, solver_type='CBC', **kwargs):
        """
        Class initializer. It takes as an argument the maximum computation time (in seconds), controlled externally, and the path that contains the problem instance to be solved
        YOU CAN MODIFY THE HEADER TO INCLUDE OPTIONAL PARAMETERS WITH DEFAULT VALUES ( e.g., __init__(self, time_deadline, problem_path, mut_prob=0.5) )
        You should configure the algorithm before its execution in this method (i.e., hyperparameter values, data structure initialization, etc.)
        Args:
            problem_path: String that contains the path to the file that describes the problem instance
            time_deadline: Computation time limit for the metaheuristic
            kwargs: Other arguments can be passed to the algorithm using key-value pairs. For instance, Metaheuristic(20, 'instance1.txt', mut_prob=0.3) would call the initializer with 20 seconds, for reading the instance1.txt file and passing an optional parameter of mut_prob=0.3
        """
        self.problem_path = problem_path # This attribute is meant to contain the path to the problem instance
        self.best_solution = None #This attribute is meant to hold, at any time, the best solution found by the algorithm so far. Hence, you should update it accordingly. The solution enconding does not matter.
        self.time_deadline = time_deadline # Computation limit (in seconds) for the metaheuristic 
        self.solver_type = solver_type # Type of solver to use (default is 'SCIP')

        self.num_days = 0
        self.skills = []
        self.shifts = []
        self.nurses = []

    def _create_variables(self, solver, weekends, patterns):
        D = self.num_days
        T = range(D)
        inf = solver.infinity()

        x = {}
        u = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            nurse_skills = set(nurse["skills"])
            for t in T:
                u[(n_id, t)] = solver.BoolVar(f"u_{n_id}_{t}")
                for shift in self.shifts:
                    s_id = shift["shift_id"]
                    if shift["needed_skill"] in nurse_skills:
                        x[(n_id, t, s_id)] = solver.BoolVar(f"x_{n_id}_{t}_{s_id}")

        # Demand deviations
        d_dem_plus = {}
        d_dem_minus = {}
        for t in T:
            for shift in self.shifts:
                s_id = shift["shift_id"]
                d_dem_plus[(t, s_id)] = solver.IntVar(0, inf, f"d_dem_plus_{t}_{s_id}")
                d_dem_minus[(t, s_id)] = solver.IntVar(0, inf, f"d_dem_minus_{t}_{s_id}")

        # Total assignment deviations
        delta_ass_minus = {}
        delta_ass_plus = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            delta_ass_minus[n_id] = solver.IntVar(0, inf, f"delta_ass_minus_{n_id}")
            delta_ass_plus[n_id] = solver.IntVar(0, inf, f"delta_ass_plus_{n_id}")

        # Max consecutive working / free days
        delta_work_max = {}
        delta_free_max = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for t in range(D - nurse["max_consecutive_days"]):
                delta_work_max[(n_id, t)] = solver.NumVar(0, 1, f"delta_work_max_{n_id}_{t}")
            for t in range(D - nurse["max_consecutive_free_days"]):
                delta_free_max[(n_id, t)] = solver.NumVar(0, 1, f"delta_free_max_{n_id}_{t}")

        # Min consecutive working / free days
        y_work_min = {}
        y_free_min = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for k in range(1, nurse["min_consecutive_days"]):
                for t in range(D - k + 1):
                    y_work_min[(n_id, t, k)] = solver.NumVar(0, 1, f"y_work_min_{n_id}_{t}_{k}")
            for k in range(1, nurse["min_consecutive_free_days"]):
                for t in range(D - k + 1):
                    y_free_min[(n_id, t, k)] = solver.NumVar(0, 1, f"y_free_min_{n_id}_{t}_{k}")

        # Weekends
        y_incomp = {}
        y_diff = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for w in range(len(weekends)):
                if nurse["complete_weekends"]:
                    y_incomp[(n_id, w)] = solver.NumVar(0, 1, f"y_incomp_{n_id}_{w}")
                if nurse["same_shift_weekend"]:
                    y_diff[(n_id, w)] = solver.NumVar(0, 1, f"y_diff_{n_id}_{w}")

        # Unwanted patterns
        y_pattern = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for p_idx, pat in enumerate(patterns[n_id]):
                L = len(pat)
                for t in range(D - L + 1):
                    keys = [(n_id, t + l, s_id) for l, s_id in enumerate(pat)]
                    if all(k in x for k in keys):
                        y_pattern[(n_id, t, p_idx)] = solver.NumVar(0, 1, f"y_pat_{n_id}_{t}_{p_idx}")

        # Day-off and shift-off requests
        y_dayoff = {}
        y_shiftoff = {}
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for t in nurse.get("days_off_requests", []):
                y_dayoff[(n_id, t)] = solver.NumVar(0, 1, f"y_dayoff_{n_id}_{t}")
            for req in nurse.get("shift_off_requests", []):
                t, s_id = req["day"], req["shift_type"]
                if (n_id, t, s_id) in x:
                    y_shiftoff[(n_id, t, s_id)] = solver.NumVar(0, 1, f"y_shiftoff_{n_id}_{t}_{s_id}")

        return {
            "x": x,
            "u": u,
            "d_dem_plus": d_dem_plus,
            "d_dem_minus": d_dem_minus,
            "delta_ass_minus": delta_ass_minus,
            "delta_ass_plus": delta_ass_plus,
            "delta_work_max": delta_work_max,
            "delta_free_max": delta_free_max,
            "y_work_min": y_work_min,
            "y_free_min": y_free_min,
            "y_incomp": y_incomp,
            "y_diff": y_diff,
            "y_pattern": y_pattern,
            "y_dayoff": y_dayoff,
            "y_shiftoff": y_shiftoff,
        }

    def _add_hard_constraints(self, solver, v):
        T = range(self.num_days)
        inf = solver.infinity()
        x, u = v["x"], v["u"]

        # At least one qualified nurse per shift and day
        for t in T:
            for shift in self.shifts:
                s_id = shift["shift_id"]
                c = solver.Constraint(1, inf)
                for nurse in self.nurses:
                    n_id = nurse["nurse_id"]
                    if (n_id, t, s_id) in x:
                        c.SetCoefficient(x[(n_id, t, s_id)], 1)

        # At most one shift per nurse and day (u[n, t] = sum_s x[n, t, s])
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for t in T:
                c = solver.Constraint(0, 0)
                c.SetCoefficient(u[(n_id, t)], 1)
                for shift in self.shifts:
                    s_id = shift["shift_id"]
                    if (n_id, t, s_id) in x:
                        c.SetCoefficient(x[(n_id, t, s_id)], -1)

    def _add_soft_constraints(self, solver, v, weekends, patterns):
        D = self.num_days
        T = range(D)
        inf = solver.infinity()
        x, u = v["x"], v["u"]

        # 1. Demand deviations: sum x - d_plus + d_minus = demand
        for t in T:
            for shift in self.shifts:
                s_id = shift["shift_id"]
                demand_val = shift["demand"][t]
                c = solver.Constraint(demand_val, demand_val)
                for nurse in self.nurses:
                    n_id = nurse["nurse_id"]
                    if (n_id, t, s_id) in x:
                        c.SetCoefficient(x[(n_id, t, s_id)], 1)
                c.SetCoefficient(v["d_dem_plus"][(t, s_id)], -1)
                c.SetCoefficient(v["d_dem_minus"][(t, s_id)], 1)

        # 2. Total assignments
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            c_min = solver.Constraint(nurse["min_assignments"], inf)
            c_max = solver.Constraint(-inf, nurse["max_assignments"])
            for t in T:
                c_min.SetCoefficient(u[(n_id, t)], 1)
                c_max.SetCoefficient(u[(n_id, t)], 1)
            c_min.SetCoefficient(v["delta_ass_minus"][n_id], 1)
            c_max.SetCoefficient(v["delta_ass_plus"][n_id], -1)

        # 3. Max consecutive working days
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            max_w = nurse["max_consecutive_days"]
            for t in range(D - max_w):
                c = solver.Constraint(-inf, max_w)
                for tau in range(t, t + max_w + 1):
                    c.SetCoefficient(u[(n_id, tau)], 1)
                c.SetCoefficient(v["delta_work_max"][(n_id, t)], -1)

        # 4. Max consecutive free days
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            max_f = nurse["max_consecutive_free_days"]
            for t in range(D - max_f):
                c = solver.Constraint(1, inf)
                for tau in range(t, t + max_f + 1):
                    c.SetCoefficient(u[(n_id, tau)], 1)
                c.SetCoefficient(v["delta_free_max"][(n_id, t)], 1)

        # 5. Min consecutive working days
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for k in range(1, nurse["min_consecutive_days"]):
                for t in range(D - k + 1):
                    e = t + k
                    c = solver.Constraint(1 - k, inf)
                    c.SetCoefficient(v["y_work_min"][(n_id, t, k)], 1)
                    for tau in range(t, e):
                        c.SetCoefficient(u[(n_id, tau)], -1)
                    if t > 0:
                        c.SetCoefficient(u[(n_id, t - 1)], 1)
                    if e < D:
                        c.SetCoefficient(u[(n_id, e)], 1)

        # 6. Min consecutive free days
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for k in range(1, nurse["min_consecutive_free_days"]):
                for t in range(D - k + 1):
                    e = t + k
                    nb = (1 if t == 0 else 0) + (1 if e == D else 0)
                    c = solver.Constraint(-1 + nb, inf)
                    c.SetCoefficient(v["y_free_min"][(n_id, t, k)], 1)
                    for tau in range(t, e):
                        c.SetCoefficient(u[(n_id, tau)], 1)
                    if t > 0:
                        c.SetCoefficient(u[(n_id, t - 1)], -1)
                    if e < D:
                        c.SetCoefficient(u[(n_id, e)], -1)

        # 7. Complete weekends
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            if not nurse["complete_weekends"]:
                continue
            for w, (sat, sun) in enumerate(weekends):
                c1 = solver.Constraint(-inf, 0)
                c1.SetCoefficient(u[(n_id, sat)], 1)
                c1.SetCoefficient(u[(n_id, sun)], -1)
                c1.SetCoefficient(v["y_incomp"][(n_id, w)], -1)

                c2 = solver.Constraint(-inf, 0)
                c2.SetCoefficient(u[(n_id, sun)], 1)
                c2.SetCoefficient(u[(n_id, sat)], -1)
                c2.SetCoefficient(v["y_incomp"][(n_id, w)], -1)

        # 8. Same shift on weekends
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            if not nurse["same_shift_weekend"]:
                continue
            for w, (sat, sun) in enumerate(weekends):
                for shift in self.shifts:
                    s_id = shift["shift_id"]
                    if (n_id, sat, s_id) not in x:
                        continue
                    c1 = solver.Constraint(-inf, 1)
                    c1.SetCoefficient(x[(n_id, sat, s_id)], 1)
                    c1.SetCoefficient(x[(n_id, sun, s_id)], -1)
                    c1.SetCoefficient(v["y_diff"][(n_id, w)], -1)
                    c1.SetCoefficient(u[(n_id, sun)], 1)

                    c2 = solver.Constraint(-inf, 1)
                    c2.SetCoefficient(x[(n_id, sun, s_id)], 1)
                    c2.SetCoefficient(x[(n_id, sat, s_id)], -1)
                    c2.SetCoefficient(v["y_diff"][(n_id, w)], -1)
                    c2.SetCoefficient(u[(n_id, sat)], 1)

        # 9. Unwanted patterns
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            for p_idx, pat in enumerate(patterns[n_id]):
                L = len(pat)
                for t in range(D - L + 1):
                    keys = [(n_id, t + l, s_id) for l, s_id in enumerate(pat)]
                    if any(k not in x for k in keys):
                        continue
                    c = solver.Constraint(-inf, L - 1)
                    for k in keys:
                        c.SetCoefficient(x[k], 1)
                    c.SetCoefficient(v["y_pattern"][(n_id, t, p_idx)], -1)

        # 10. Day-off and shift-off requests
        for (n_id, t), y in v["y_dayoff"].items():
            c = solver.Constraint(-inf, 0)
            c.SetCoefficient(u[(n_id, t)], 1)
            c.SetCoefficient(y, -1)

        for (n_id, t, s_id), y in v["y_shiftoff"].items():
            c = solver.Constraint(-inf, 0)
            c.SetCoefficient(x[(n_id, t, s_id)], 1)
            c.SetCoefficient(y, -1)

    def _set_objective(self, solver, v):
        objective = solver.Objective()
        objective.SetMinimization()
        nurse_by_id = {nu["nurse_id"]: nu for nu in self.nurses}

        for key in (
            "d_dem_plus",
            "d_dem_minus",
            "delta_ass_minus",
            "delta_ass_plus",
            "delta_work_max",
            "delta_free_max",
            "y_incomp",
            "y_diff",
            "y_pattern",
            "y_dayoff",
            "y_shiftoff",
        ):
            for var in v[key].values():
                objective.SetCoefficient(var, 1)

        for (n_id, t, k), var in v["y_work_min"].items():
            objective.SetCoefficient(var, nurse_by_id[n_id]["min_consecutive_days"] - k)

        for (n_id, t, k), var in v["y_free_min"].items():
            objective.SetCoefficient(var, nurse_by_id[n_id]["min_consecutive_free_days"] - k)

    def _extract_solution(self, x):
        T = range(self.num_days)
        solution = []
        for nurse in self.nurses:
            n_id = nurse["nurse_id"]
            row = []
            for t in T:
                assigned = "OFF"
                for shift in self.shifts:
                    s_id = shift["shift_id"]
                    if (n_id, t, s_id) in x and x[(n_id, t, s_id)].solution_value() > 0.5:
                        assigned = s_id
                        break
                row.append(assigned)
            solution.append(row)
        return solution




    

