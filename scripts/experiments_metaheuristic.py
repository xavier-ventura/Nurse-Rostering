"""
experiments_metaheuristic.py - all the experiments used to design and configure metaheuristic.py.

Every run respects the tournament rules: 120 s (30 s in the screening phases), one thread per run,
cost re-evaluated from scratch, infeasible = inf. The i-th run of every configuration uses seed i, so
the initial roster of the i-th run is the same for all the configurations that are compared
(paired design). Several independent runs are executed at the same time (one per core).

Phases (each one writes a CSV in the results folder; if the CSV exists it is loaded, not re-run):
  1 piloto      pilot of the hyper-parameters of GA, tabu search and LAHC        (2 inst. x 2 seeds, 30 s)
  2 metodos     comparison of 6 methods: random search, GA, hill climbing, tabu,
                LAHC, simulated annealing                                         (7 inst. x 5 seeds, 30 s)
  3 ajuste      tuning of the SA (temperature and move mix) on 01, 04, 06         (5 seeds, 30 s)
  4 validacion  default vs tuned SA on the hold-out instances 02, 03, 05, 07      (5 seeds, 30 s)
  5 final       tuned SA vs hill climbing                                         (7 inst. x 10 seeds, 120 s)
  A             E1: full-row scoring vs window scoring                            (06, 07 x 10 seeds)
  B             E2-E7: one change at a time on the window version                 (06, 07 x 10 seeds)
  C             confirmation of E1 with new seeds                                 (7 inst. x 10 seeds)
  D             re-test of E4b and E5b with 30 new seeds                          (06)
  E             E8 (60 / 120 / 240 s) and E9 (move mix)                           (06, 07 x 10 seeds)
  analizar      statistics of every phase (Friedman, Wilcoxon, Holm) + E10 (early stopping, from traces)

Usage:
  python experiments_metaheuristic.py all                  # every phase (~9 h with 10 cores), then analysis
  python experiments_metaheuristic.py 3 4                  # only some phases
  python experiments_metaheuristic.py analizar --originales  # analyse the results of our original campaign
Options: --trabajadores N (parallel runs, default 10), --resultados DIR (default ./resultados)

Note: phases 1-5 and A/C use the "full-row" scoring (fila_entera=True), which is how the algorithm
was evaluated at that point of the project; phases A-E use the final "window" scoring otherwise.
Standard library + pandas/scipy (only for the analysis). The algorithm itself is in metaheuristic.py.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metaheuristic import Metaheuristic  # noqa: E402
OFF = Metaheuristic.OFF
Problem = Metaheuristic._Problem
Roster = Metaheuristic._Roster
evaluate = Metaheuristic._evaluate
greedy_roster = Metaheuristic._greedy_roster
local_cost = Metaheuristic._local_cost
nurse_cost = Metaheuristic._nurse_cost


INSTANCIAS = ["01", "02", "03", "04", "05", "06", "07"]
DIFICILES = ["06", "07"]
BEST_KNOWN = {"01": 162, "02": 185, "03": 198, "04": 232, "05": 213, "06": 17, "07": 57}
DIR_INST = next(p for p in [
    os.path.join(HERE, "data", "instances"),
    os.path.join(os.path.dirname(HERE), "data", "instances"),
    os.path.join(HERE, "instances"),
    os.path.join(os.path.dirname(HERE), "instances"),
] if os.path.isdir(p))

# =====================================================================================================
# 1. Building blocks that the final algorithm does not need
# =====================================================================================================
def random_roster(P, rng):
    """Random feasible roster: every day, first one random qualified nurse per shift (hard rule),
    then random nurses until the demand is reached."""
    order = sorted(range(P.S), key=lambda s: sum(P.can[n][s] for n in range(P.N)))
    sol = [[OFF] * P.D for _ in range(P.N)]
    for d in range(P.D):
        free = list(range(P.N))
        rng.shuffle(free)
        for target_of in (lambda s: 1, lambda s: P.demand[s][d]):
            for s in order:
                have = sum(sol[n][d] == s for n in range(P.N))
                for n in list(free):
                    if have >= target_of(s):
                        break
                    if P.can[n][s]:
                        sol[n][d] = s
                        free.remove(n)
                        have += 1
    return sol


def repair_coverage(P, sol, rng):
    """Repair operator for the GA (course, Lab 4): removes unskilled assignments and gives every
    uncovered (day, shift) to a qualified nurse."""
    for n in range(P.N):
        for d in range(P.D):
            if sol[n][d] != OFF and not P.can[n][sol[n][d]]:
                sol[n][d] = OFF
    for d in range(P.D):
        for s in range(P.S):
            if any(sol[n][d] == s for n in range(P.N)):
                continue
            cands = [n for n in range(P.N) if P.can[n][s] and sol[n][d] == OFF]
            if not cands:          # take a qualified nurse from a shift that is covered more than once
                cnt = [0] * P.S
                for n in range(P.N):
                    if sol[n][d] != OFF:
                        cnt[sol[n][d]] += 1
                cands = [n for n in range(P.N) if P.can[n][s] and sol[n][d] != OFF and cnt[sol[n][d]] > 1]
            sol[rng.choice(cands)][d] = s
    return sol


class RosterFilaEntera(Roster):
    """Scoring before E1: the change of a nurse's cost is computed by re-scoring her full row (28 days)."""

    def try_change(self, n, d, v):
        row = self.sol[n]
        old = row[d]
        if old == v:
            return None
        cov, dem = self.cov, self.P.demand
        delta = 0
        if old != OFF:
            c = cov[old][d]
            if c <= 1:
                return None
            delta += abs(c - 1 - dem[old][d]) - abs(c - dem[old][d])
        if v != OFF:
            c = cov[v][d]
            delta += abs(c + 1 - dem[v][d]) - abs(c - dem[v][d])
        row[d] = v
        new_cost = nurse_cost(self.P, n, row)
        row[d] = old
        return delta + new_cost - self.ncost[n], new_cost

    def try_swap(self, n1, n2, d1, d2):
        r1, r2, can = self.sol[n1], self.sol[n2], self.P.can
        changed = False
        for d in range(d1, d2 + 1):
            a, b = r1[d], r2[d]
            if a != b:
                changed = True
                if (b != OFF and not can[n1][b]) or (a != OFF and not can[n2][a]):
                    return None
        if not changed:
            return None
        r1[d1:d2 + 1], r2[d1:d2 + 1] = r2[d1:d2 + 1], r1[d1:d2 + 1]
        c1, c2 = nurse_cost(self.P, n1, r1), nurse_cost(self.P, n2, r2)
        r1[d1:d2 + 1], r2[d1:d2 + 1] = r2[d1:d2 + 1], r1[d1:d2 + 1]
        return c1 + c2 - self.ncost[n1] - self.ncost[n2], c1, c2


class RunMixin:
    """E5: RUN move = nurse n gets the same value v (a shift or OFF) on the days d1..d2."""

    def try_run(self, n, d1, d2, v):
        row, cov, dem = self.sol[n], self.cov, self.P.demand
        delta, changed, dw = 0, False, 0
        for d in range(d1, d2 + 1):
            old = row[d]
            if old == v:
                continue
            changed = True
            if old != OFF:
                c = cov[old][d]
                if c <= 1:
                    return None
                delta += abs(c - 1 - dem[old][d]) - abs(c - dem[old][d])
                dw -= 1
            if v != OFF:
                c = cov[v][d]
                delta += abs(c + 1 - dem[v][d]) - abs(c - dem[v][d])
                dw += 1
        if not changed:
            return None
        saved = row[d1:d2 + 1]
        if isinstance(self, RosterFilaEntera):
            row[d1:d2 + 1] = [v] * (d2 - d1 + 1)
            new_cost = nurse_cost(self.P, n, row)
            row[d1:d2 + 1] = saved
            return delta + new_cost - self.ncost[n], new_cost
        before = local_cost(self.P, n, row, d1, d2)
        row[d1:d2 + 1] = [v] * (d2 - d1 + 1)
        after = local_cost(self.P, n, row, d1, d2)
        row[d1:d2 + 1] = saved
        w = self.worked[n]
        dn = after - before + self._asg(n, w + dw) - self._asg(n, w)
        return delta + dn, self.ncost[n] + dn

    def do_run(self, n, d1, d2, v, new_cost, delta):
        row = self.sol[n]
        for d in range(d1, d2 + 1):
            old = row[d]
            if old == v:
                continue
            if old != OFF:
                self.cov[old][d] -= 1
                self.worked[n] -= 1
            if v != OFF:
                self.cov[v][d] += 1
                self.worked[n] += 1
            row[d] = v
        self.ncost[n] = new_cost
        self.cost += delta

    def random_run(self, rng, max_len):
        P = self.P
        n = rng.randrange(P.N)
        L = rng.randint(2, max_len)
        d1 = rng.randrange(P.D - L + 1)
        options = P.allowed[n]
        k = rng.randrange(len(options) + 1)
        v = OFF if k == len(options) else options[k]
        res = self.try_run(n, d1, d1 + L - 1, v)
        return None if res is None else (res[0], ("R", n, d1, d1 + L - 1, v, res[1]))

    def apply(self, move, delta):
        if move[0] == "R":
            self.do_run(*move[1:], delta)
        else:
            super().apply(move, delta)


class RosterVentana(RunMixin, Roster):
    pass


class RosterFilaEnteraRun(RunMixin, RosterFilaEntera):
    pass


# =====================================================================================================
# 2. The six candidate methods (phases 1, 2, 5)
# =====================================================================================================
DEFAULT_MOVES = (0.5, 0.25, 7)        # CHANGE / SWAP / longest BLOCK before tuning


class BaseSearch:
    """Same interface as the tournament class; subclasses implement search()."""

    def __init__(self, time_deadline, problem_path, seed=0, safety_margin=1.0, fila_entera=True, **params):
        self.problem_path, self.time_deadline, self.seed = problem_path, time_deadline, seed
        self.safety_margin, self.params = safety_margin, params
        self.RosterCls = RosterFilaEntera if fila_entera else Roster
        self.best_solution, self.best_cost, self.iterations, self.trace = None, math.inf, 0, []

    def get_best_solution(self):
        return None if self.best_solution is None else self.P.to_output(self.best_solution)

    def run(self):
        self.t_start = time.time()
        self.P = Problem(self.problem_path)
        self.P.prepare()
        self.t_end = self.t_start + self.time_deadline - self.safety_margin
        self.rng = random.Random(self.seed + 1000)
        self.search()

    def initial_roster(self):
        return greedy_roster(self.P, random.Random(self.seed))       # same seed -> same start

    def update_best(self, sol, cost):
        if cost < self.best_cost:
            self.best_cost, self.best_solution = cost, [list(r) for r in sol]
            self.trace.append((round(time.time() - self.t_start, 3), cost))


class RandomSearch(BaseSearch):
    """Course baseline 1: random feasible rosters, keep the best."""

    def search(self):
        rng = random.Random(self.seed)
        while time.time() < self.t_end:
            sol = random_roster(self.P, rng)
            self.update_best(sol, evaluate(self.P, sol))
            self.iterations += 1


class GeneticAlgorithm(BaseSearch):
    """Course baseline 2: generational GA with elitism, binary tournament, uniform crossover by nurse,
    cell mutation and repair of the coverage."""

    def search(self):
        P, rng = self.P, random.Random(self.seed)
        pop_size = self.params.get("pop_size", 40)
        p_cross = self.params.get("p_cross", 0.9)
        p_mut = self.params.get("p_mut", 10.0 / (P.N * P.D))
        pop = [random_roster(P, rng) for _ in range(pop_size)]
        fit = [evaluate(P, s) for s in pop]
        for s, f in zip(pop, fit):
            self.update_best(s, f)

        def tournament():
            i, j = rng.randrange(pop_size), rng.randrange(pop_size)
            return pop[i] if fit[i] <= fit[j] else pop[j]

        while time.time() < self.t_end:
            elite = min(range(pop_size), key=fit.__getitem__)
            new_pop, new_fit = [pop[elite]], [fit[elite]]
            while len(new_pop) < pop_size and time.time() < self.t_end:
                a, b = tournament(), tournament()
                child = ([list(a[n]) if rng.random() < 0.5 else list(b[n]) for n in range(P.N)]
                         if rng.random() < p_cross else [list(r) for r in a])
                for n in range(P.N):
                    opts = P.allowed[n] + [OFF]
                    for d in range(P.D):
                        if rng.random() < p_mut:
                            child[n][d] = rng.choice(opts)
                repair_coverage(P, child, rng)
                f = evaluate(P, child)
                new_pop.append(child)
                new_fit.append(f)
                self.update_best(child, f)
            pop, fit = new_pop, new_fit
            pop_size = len(pop)
            self.iterations += 1


class HillClimbing(BaseSearch):
    """Accept a random neighbour if it is not worse (delta <= 0 walks on plateaus)."""

    def search(self):
        R = self.RosterCls(self.P, self.initial_roster())
        self.update_best(R.sol, R.cost)
        rng, mv = self.rng, self.params
        moves = (mv.get("p_change", 0.5), mv.get("p_swap", 0.25), mv.get("max_block", 7))
        it = 0
        while True:
            if it & 1023 == 0 and time.time() >= self.t_end:
                break
            it += 1
            res = R.random_move(rng, *moves)
            if res is not None and res[0] <= 0:
                R.apply(res[1], res[0])
                if R.cost < self.best_cost:
                    self.update_best(R.sol, R.cost)
        self.iterations = it


class TabuSearch(BaseSearch):
    """Tabu search on a sampled neighbourhood: best of `sample` random moves that is not tabu
    (aspiration if it gives a new best); the modified cells are tabu for `tenure` iterations."""

    def search(self):
        R = self.RosterCls(self.P, self.initial_roster())
        self.update_best(R.sol, R.cost)
        rng = self.rng
        sample, tenure = self.params.get("sample", 60), self.params.get("tenure", 25)
        tabu_until, it = {}, 0
        while time.time() < self.t_end:
            it += 1
            best = None
            for _ in range(sample):
                res = R.random_move(rng, *DEFAULT_MOVES)
                if res is None:
                    continue
                delta, move = res
                cells = ([(move[1], move[2])] if move[0] == "C"
                         else [(n, d) for n in (move[1], move[2]) for d in range(move[3], move[4] + 1)])
                if any(tabu_until.get(c, 0) > it for c in cells) and R.cost + delta >= self.best_cost:
                    continue
                if best is None or delta < best[0]:
                    best = (delta, move, cells)
            if best is None:
                continue
            delta, move, cells = best
            R.apply(move, delta)
            for c in cells:
                tabu_until[c] = it + tenure
            if R.cost < self.best_cost:
                self.update_best(R.sol, R.cost)
        self.iterations = it


class LateAcceptance(BaseSearch):
    """LAHC (Burke & Bykov, 2017): accept if not worse than the current roster or than the roster
    `history` iterations ago."""

    def search(self):
        R = self.RosterCls(self.P, self.initial_roster())
        self.update_best(R.sol, R.cost)
        rng, L = self.rng, self.params.get("history", 5000)
        hist, it = [R.cost] * L, 0
        while True:
            if it & 1023 == 0 and time.time() >= self.t_end:
                break
            res = R.random_move(rng, *DEFAULT_MOVES)
            if res is None:
                continue
            delta, move = res
            k = it % L
            if R.cost + delta <= hist[k] or delta <= 0:
                R.apply(move, delta)
                if R.cost < self.best_cost:
                    self.update_best(R.sol, R.cost)
            hist[k] = R.cost
            it += 1
        self.iterations = it


# =====================================================================================================
# 3. The final algorithm with switches for every experiment
# =====================================================================================================
class MetaheuristicaExperimental(Metaheuristic):
    """metaheuristic.Metaheuristic + switches. With the default values it is the submitted algorithm.
      fila_entera (E1) | inicio 'voraz'/'aleatorio' (E2) | accept0, tf (E3, ajuste) | max_block (E4)
      p_run, run_len (E5) | ils_stall, kick (E6) | multistart (E7) | time limit (E8) | p_change, p_swap (E9)"""

    EXTRA = ["fila_entera", "inicio", "p_run", "run_len", "ils_stall", "kick", "multistart"]

    def __init__(self, time_deadline, problem_path, seed=None, **kwargs):
        extra = {k: kwargs.pop(k) for k in self.EXTRA if k in kwargs}
        super().__init__(time_deadline, problem_path, seed=seed, **kwargs)
        self.fila_entera = extra.get("fila_entera", False)
        self.inicio = extra.get("inicio", "voraz")
        self.p_run, self.run_len = extra.get("p_run", 0.0), extra.get("run_len", 4)
        self.ils_stall, self.kick = extra.get("ils_stall"), extra.get("kick", 30)
        self.multistart = extra.get("multistart", 1)
        self.n_kicks = 0

    def run(self):
        self.t_start = time.time()
        self.read_problem_instance(self.problem_path)
        self.t_end = self.t_start + self.time_deadline - self.safety_margin
        self.rng = random.Random(self.seed + 1000)
        Cls = RosterFilaEnteraRun if self.fila_entera else RosterVentana
        start = time.time()
        for i in range(self.multistart):
            seg_end = start + (self.t_end - start) * (i + 1) / self.multistart
            rng0 = random.Random(self.seed + 7919 * i)
            sol = random_roster(self.P, rng0) if self.inicio == "aleatorio" else greedy_roster(self.P, rng0)
            R = Cls(self.P, sol)
            self.update_best(R)
            self._recocer(R, seg_end, Cls)

    def _move(self, R):
        if self.p_run and self.rng.random() < self.p_run:
            return R.random_run(self.rng, self.run_len)
        return R.random_move(self.rng, *self.moves)

    def _recocer(self, R, t_end, Cls):
        rng = self.rng
        T0 = self.calibrate_t0(R)
        t0 = time.time()
        total = max(1e-6, t_end - t0)
        T, exp, rand = T0, math.exp, rng.random
        last_improve, it = t0, 0
        while True:
            if it & 255 == 0:
                now = time.time()
                if now >= t_end:
                    break
                T = T0 * self.tf ** ((now - t0) / total)
                if self.ils_stall and now - last_improve > self.ils_stall:      # E6
                    R = Cls(self.P, self.best_solution)
                    done = 0
                    while done < self.kick:
                        res = R.random_move(rng, *self.moves)
                        if res is not None:
                            R.apply(res[1], res[0])
                            done += 1
                    self.n_kicks += 1
                    last_improve = now
            it += 1
            res = self._move(R)
            if res is None:
                continue
            delta, move = res
            if delta <= 0 or rand() < exp(-delta / T):
                R.apply(move, delta)
                if R.cost < self.best_cost:
                    self.update_best(R)
                    last_improve = time.time()
        self.iterations += it


# =====================================================================================================
# 4. The experimental design
# =====================================================================================================
METODOS = {"RandomSearch": RandomSearch, "GA": GeneticAlgorithm, "HillClimbing": HillClimbing,
           "TabuSearch": TabuSearch, "LAHC": LateAcceptance}
SA_DEFAULT = {"accept0": 0.5, "tf": 0.05, "p_change": 0.5, "p_swap": 0.25, "max_block": 7}
SA_TUNED = {"accept0": 0.05, "tf": 0.001, "p_change": 0.7, "p_swap": 0.15, "max_block": 7}
PILOTO = {"GA": [{"pop_size": 20}, {"pop_size": 50}, {"pop_size": 100}],
          "TabuSearch": [{"sample": 30, "tenure": 15}, {"sample": 30, "tenure": 50},
                         {"sample": 100, "tenure": 15}, {"sample": 100, "tenure": 50}],
          "LAHC": [{"history": 20}, {"history": 100}, {"history": 500}, {"history": 2000}]}
MEJOR_PILOTO = {"GA": {"pop_size": 100}, "TabuSearch": {"sample": 100, "tenure": 15},
                "LAHC": {"history": 20}, "RandomSearch": {}, "HillClimbing": {}}   # result of phase 1
AJUSTE = {"default": {}, "tf=0.001": {"tf": 0.001}, "tf=0.01": {"tf": 0.01}, "tf=0.2": {"tf": 0.2},
          "accept0=0.05": {"accept0": 0.05}, "accept0=0.2": {"accept0": 0.2}, "accept0=0.8": {"accept0": 0.8},
          "more CHANGE": {"p_change": 0.7, "p_swap": 0.15}, "no BLOCK": {"p_change": 0.67, "p_swap": 0.33},
          "only CHANGE": {"p_change": 1.0, "p_swap": 0.0}}
FASE_B = {"B0 fast (reference)": {}, "E2 random start": {"inicio": "aleatorio"},
          "E3a accept0=0.01": {"accept0": 0.01}, "E3b accept0=0.2": {"accept0": 0.2},
          "E3c tf=0.0001": {"tf": 0.0001}, "E3d tf=0.01": {"tf": 0.01},
          "E4a max_block=3": {"max_block": 3}, "E4b max_block=14": {"max_block": 14},
          "E5a RUN move 10%": {"p_run": 0.10}, "E5b RUN move 25%": {"p_run": 0.25},
          "E6a ILS stall 10s": {"ils_stall": 10, "kick": 20}, "E6b ILS stall 3s": {"ils_stall": 3, "kick": 50},
          "E7 multi-start x3": {"multistart": 3}}
LENTA = {"fila_entera": True}
SA = {"algo": "SA"}      # marker: run MetaheuristicaExperimental


def job(tag, algo, inst, seed, budget, params):
    return dict(tag=tag, algo=algo, instance=inst, seed=seed, budget=budget, params=params)


def jobs_for(tag, algo, insts, seeds, budget, params):
    return [job(tag, algo, i, s, budget, params) for i in insts for s in seeds]


def FASES():
    f = {}
    f["1"] = ("pilot.csv", [j for a, grid in PILOTO.items() for p in grid
                            for j in jobs_for("pilot", a, ["01", "06"], [0, 1], 30, p)])
    f["2"] = ("screen_30s.csv", [j for a in METODOS for j in jobs_for("screen", a, INSTANCIAS, range(5), 30, MEJOR_PILOTO[a])]
              + jobs_for("screen", "SA", INSTANCIAS, range(5), 30, {**SA_DEFAULT, **LENTA}))
    f["3"] = ("sa_tuning.csv", [j for n, c in AJUSTE.items()
                                for j in jobs_for("tune:" + n, "SA", ["01", "04", "06"], range(5), 30, {**SA_DEFAULT, **c, **LENTA})])
    f["4"] = ("sa_holdout.csv", jobs_for("holdout:default", "SA", ["02", "03", "05", "07"], range(5), 30, {**SA_DEFAULT, **LENTA})
              + jobs_for("holdout:tuned", "SA", ["02", "03", "05", "07"], range(5), 30, {**SA_TUNED, **LENTA}))
    f["5"] = ("final_120s.csv", jobs_for("final", "Final", INSTANCIAS, range(10), 120, {**SA_TUNED, **LENTA})
              + jobs_for("challenger", "HillClimbing", INSTANCIAS, range(10), 120, {}))
    f["A"] = ("A_speed.csv", jobs_for("v1 (submitted)", "SA", DIFICILES, range(10), 120, LENTA)
              + jobs_for("E1 fast delta", "SA", DIFICILES, range(10), 120, {}))
    f["B"] = ("B_components.csv", [j for e, p in FASE_B.items() for j in jobs_for(e, "SA", DIFICILES, range(10), 120, p)])
    f["C"] = ("C_confirmation.csv", jobs_for("v1 (submitted)", "SA", INSTANCIAS, range(10, 20), 120, LENTA)
              + jobs_for("v2 (improved)", "SA", INSTANCIAS, range(10, 20), 120, {}))
    f["D"] = ("D_followup.csv", [j for e, p in [("B0 fast (reference)", {}), ("E5b RUN move 25%", {"p_run": 0.25}),
                                               ("E4b max_block=14", {"max_block": 14})]
                                 for j in jobs_for(e, "SA", ["06"], range(20, 50), 120, p)])
    f["E"] = ("E_budget_mix.csv", jobs_for("v2 120 s (reference)", "SA", DIFICILES, range(50, 60), 120, {})
              + jobs_for("E8a v2 60 s", "SA", DIFICILES, range(50, 60), 60, {})
              + jobs_for("E8b v2 240 s", "SA", DIFICILES, range(50, 60), 240, {})
              + jobs_for("E9a p_change=0.5", "SA", DIFICILES, range(50, 60), 120, {"p_change": 0.5, "p_swap": 0.25})
              + jobs_for("E9b p_change=0.85", "SA", DIFICILES, range(50, 60), 120, {"p_change": 0.85, "p_swap": 0.075}))
    return f


def run_one(j):
    path = os.path.join(DIR_INST, j["instance"] + ".json")
    if j["algo"] in ("SA", "Final"):
        alg = MetaheuristicaExperimental(j["budget"], path, seed=j["seed"], **j["params"])
    else:
        alg = METODOS[j["algo"]](j["budget"], path, seed=j["seed"], **j["params"])
    t = time.time()
    alg.run()
    elapsed = time.time() - t
    cost = evaluate(Problem(path), alg.get_best_solution())          # independent re-evaluation
    return dict(tag=j["tag"], exp=j["tag"], algo=j["algo"], instance=j["instance"], seed=j["seed"],
                budget=j["budget"], cost=cost, time=round(elapsed, 2), time_to_best=alg.trace[-1][0],
                iterations=alg.iterations, kicks=getattr(alg, "n_kicks", 0),
                params=json.dumps(j["params"]), trace=json.dumps(alg.trace))


def ejecutar(fase, carpeta, trabajadores):
    import pandas as pd
    archivo, jobs = FASES()[fase]
    path = os.path.join(carpeta, archivo)
    if os.path.exists(path):
        print(f"[{fase}] already done -> {path}")
        return
    jobs = sorted(jobs, key=lambda j: -j["budget"])
    print(f"[{fase}] {len(jobs)} runs, ~{sum(j['budget'] for j in jobs) / trabajadores / 60:.0f} min", flush=True)
    with Pool(trabajadores) as pool:
        filas = list(pool.imap_unordered(run_one, jobs))
    os.makedirs(carpeta, exist_ok=True)
    pd.DataFrame(filas).sort_values(["tag", "instance", "seed"]).to_csv(path, index=False)


# =====================================================================================================
# 5. Analysis (statistics as recommended by Derrac et al., 2011)
# =====================================================================================================
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def emparejar(df, col, ref, var):
    """Paired differences (same instance and seed) and two-sided Wilcoxon p-value."""
    from scipy import stats
    a = df[df[col] == ref].set_index(["instance", "seed"])["cost"]
    b = df[df[col] == var].set_index(["instance", "seed"])["cost"].reindex(a.index)
    d = b - a
    p = 1.0 if (d == 0).all() else stats.wilcoxon(b, a).pvalue
    return d, p


def analizar(carpetas):
    import pandas as pd
    from scipy import stats
    pd.set_option("display.width", 200)

    def leer(nombre):
        for c in carpetas:
            p = os.path.join(c, nombre)
            if os.path.exists(p):
                df = pd.read_csv(p, dtype={"instance": str})
                if "tag" not in df:
                    df["tag"] = df["exp"]
                return df
        return None

    print("\n=== Phase 2: comparison of methods (30 s) ===")
    s = leer("screen_30s.csv")
    if s is not None:
        print(s.pivot_table(index="algo", columns="instance", values="cost", aggfunc="mean").round(1))
        ranks = s.pivot_table(index=["instance", "seed"], columns="algo", values="cost").rank(axis=1)
        print("mean rank:\n", ranks.mean().sort_values().round(2).to_string())
        print("Friedman p =", stats.friedmanchisquare(*[ranks[c] for c in ranks]).pvalue)
    for nombre, titulo in [("sa_tuning.csv", "Phase 3: SA tuning (train 01, 04, 06)"),
                           ("sa_holdout.csv", "Phase 4: hold-out (02, 03, 05, 07)")]:
        t = leer(nombre)
        if t is not None:
            print(f"\n=== {titulo} ===")
            print(t.pivot_table(index="tag", columns="instance", values="cost", aggfunc="mean").round(1))
    f = leer("final_120s.csv")
    if f is not None:
        print("\n=== Phase 5: tuned SA vs hill climbing (120 s) ===")
        print(f.pivot_table(index="tag", columns="instance", values="cost", aggfunc="mean").round(2))
        for i in DIFICILES:
            d, p = emparejar(f[f.instance == i], "tag", "challenger", "final")
            print(f"  {i}: mean diff SA - HC = {d.mean():+.2f}, Wilcoxon p = {p:.3f}")

    print("\n=== Experiments E1-E9 (paired, two-sided Wilcoxon, Holm within each phase) ===")
    REF = {"A_speed.csv": "v1 (submitted)", "B_components.csv": "B0 fast (reference)",
           "C_confirmation.csv": "v1 (submitted)", "D_followup.csv": "B0 fast (reference)",
           "E_budget_mix.csv": "v2 120 s (reference)"}
    for nombre, ref in REF.items():
        df = leer(nombre)
        if df is None:
            continue
        filas = []
        for v in [x for x in df.tag.unique() if x != ref]:
            d, p = emparejar(df, "tag", ref, v)
            filas.append(dict(variant=v, mean_diff=round(d.mean(), 2),
                              win_tie_loss=f"{(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}", p=p))
        out = pd.DataFrame(filas)
        out["p_holm"] = holm(list(out.p))
        print(f"\n-- {nombre} (reference: {ref})")
        print(out.round(4).to_string(index=False))

    print("\n=== E10: stop after S seconds without improvement? (exact, from the traces of phase C) ===")
    c = leer("C_confirmation.csv")
    if c is not None:
        c = c[c.tag == "v2 (improved)"]
        for S in [10, 30, 60]:
            filas = []
            for _, r in c.iterrows():
                tr = json.loads(r.trace)
                last, best, stop = tr[0][0], tr[0][1], None
                for t, cost in tr[1:]:
                    if t - last >= S:
                        stop = last + S
                        break
                    last, best = t, cost
                filas.append((r.instance, best - r.cost, stop if stop is not None else min(119.0, last + S)))
            g = pd.DataFrame(filas, columns=["instance", "loss", "time"]).groupby("instance").mean().round(2)
            print(f"S = {S} s:\n{g.T.to_string()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fases", nargs="+", help="1 2 3 4 5 A B C D E, 'all' or 'analizar'")
    ap.add_argument("--trabajadores", type=int, default=10)
    ap.add_argument("--resultados", default=os.path.join(HERE, "resultados"))
    ap.add_argument("--originales", action="store_true",
                    help="analyse the CSV files of the original campaign (../results and ../experiments/results)")
    a = ap.parse_args()
    fases = list("12345ABCDE") if a.fases == ["all"] else [x for x in a.fases if x != "analizar"]
    for fase in fases:
        ejecutar(fase, a.resultados, a.trabajadores)
    if "analizar" in a.fases or a.fases == ["all"]:
        root = os.path.dirname(HERE)
        analizar([os.path.join(root, "results"), os.path.join(root, "experiments", "results")]
                 if a.originales else [a.resultados])
