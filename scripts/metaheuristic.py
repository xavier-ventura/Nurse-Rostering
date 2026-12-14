import json
import math
import random
import time


class Metaheuristic:
    """
    In this class you should implement your metaheuristic proposal. The code that you submit for the tournament should be
    included in this class. Please, bear in mind that the current template includes all the mandatory methods, but you can implement any
    other method that you need to. In fact, you are highly encouraged to make a good software design a decompose the behavior of your algorithm
    into several independent components or methods.

    The HEADERS for the provided methods CANNOT be modified. Failing to do so will result in your algorithm not participating in the tournament.
    """

    OFF = -1

    FINAL_PARAMS = {
        "accept0": 0.05,
        "tf": 0.001,
        "p_change": 0.7,
        "p_swap": 0.15,
        "max_block": 7,
    }

    class _Problem:
        """All the data of one instance, stored in plain lists indexed by integers."""

        def __init__(self, path):
            OFF = Metaheuristic.OFF
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.D = data["number_of_days"]
            self.shift_ids = [s["shift_id"] for s in data["shifts"]]
            self.S = len(self.shift_ids)
            self.shift_index = {s: i for i, s in enumerate(self.shift_ids)}
            self.demand = [list(s["demand"]) for s in data["shifts"]]
            skill = [s["needed_skill"] for s in data["shifts"]]
            nurses = data["nurses"]
            self.N = len(nurses)
            self.can = [[skill[s] in nu["skills"] for s in range(self.S)] for nu in nurses]
            self.allowed = [[s for s in range(self.S) if self.can[n][s]] for n in range(self.N)]
            self.min_a = [nu["min_assignments"] for nu in nurses]
            self.max_a = [nu["max_assignments"] for nu in nurses]
            self.min_cw = [nu["min_consecutive_days"] for nu in nurses]
            self.max_cw = [nu["max_consecutive_days"] for nu in nurses]
            self.min_cf = [nu["min_consecutive_free_days"] for nu in nurses]
            self.max_cf = [nu["max_consecutive_free_days"] for nu in nurses]
            self.complete_we = [bool(nu.get("complete_weekends", False)) for nu in nurses]
            self.same_shift_we = [bool(nu.get("same_shift_weekend", False)) for nu in nurses]
            self.patterns = [
                [
                    tuple(
                        OFF if t.strip().upper() == "OFF" else self.shift_index.get(t.strip(), -99)
                        for t in p.split("-")
                    )
                    for p in nu.get("unwanted_patterns", [])
                ]
                for nu in nurses
            ]
            self.days_off = [sorted(set(nu.get("days_off_requests", []))) for nu in nurses]
            self.shift_off = [
                sorted(
                    {
                        (r["day"], self.shift_index[r["shift_type"]])
                        for r in nu.get("shift_off_requests", [])
                        if r["shift_type"] in self.shift_index
                    }
                )
                for nu in nurses
            ]
            self.weekends = [(d, d + 1) for d in range(5, self.D - 1, 7)]

        def prepare(self):
            if hasattr(self, "weekend_of"):
                return
            D, N = self.D, self.N
            self.weekend_of = [None] * D
            for sat, sun in self.weekends:
                self.weekend_of[sat] = self.weekend_of[sun] = (sat, sun)
            self.doff = [[0] * D for _ in range(N)]
            self.soff = [[() for _ in range(D)] for _ in range(N)]
            self.pfirst, self.plen = [], []
            for n in range(N):
                for d in self.days_off[n]:
                    self.doff[n][d] = 1
                for d, s in self.shift_off[n]:
                    self.soff[n][d] = self.soff[n][d] + (s,)
                first = {}
                for p in self.patterns[n]:
                    first.setdefault(p[0], []).append(p)
                self.pfirst.append(first)
                self.plen.append(max((len(p) for p in self.patterns[n]), default=1))

        def to_output(self, sol):
            OFF = Metaheuristic.OFF
            return [["OFF" if v == OFF else self.shift_ids[v] for v in row] for row in sol]

        def from_output(self, out):
            OFF = Metaheuristic.OFF
            return [[OFF if v == "OFF" else self.shift_index[v] for v in row] for row in out]

    @staticmethod
    def _dev(x, lo, hi):
        return lo - x if x < lo else (x - hi if x > hi else 0)

    @staticmethod
    def _nurse_cost(P, n, row):
        OFF = Metaheuristic.OFF
        dev = Metaheuristic._dev
        cost = 0
        worked = 0
        prev, run = None, 0
        for v in row:
            w = v != OFF
            worked += w
            if w == prev:
                run += 1
            else:
                if run:
                    cost += dev(run, P.min_cw[n], P.max_cw[n]) if prev else dev(run, P.min_cf[n], P.max_cf[n])
                prev, run = w, 1
        cost += dev(run, P.min_cw[n], P.max_cw[n]) if prev else dev(run, P.min_cf[n], P.max_cf[n])
        cost += dev(worked, P.min_a[n], P.max_a[n])
        for sat, sun in P.weekends:
            a, b = row[sat], row[sun]
            cost += P.complete_we[n] and (a == OFF) != (b == OFF)
            cost += P.same_shift_we[n] and a != OFF and b != OFF and a != b
        for p in P.patterns[n]:
            cost += sum(tuple(row[d : d + len(p)]) == p for d in range(P.D - len(p) + 1))
        cost += sum(row[d] != OFF for d in P.days_off[n])
        cost += sum(row[d] == s for d, s in P.shift_off[n])
        return int(cost)

    @staticmethod
    def _coverage(P, sol):
        OFF = Metaheuristic.OFF
        cov = [[0] * P.D for _ in range(P.S)]
        for row in sol:
            for d, v in enumerate(row):
                if v != OFF:
                    cov[v][d] += 1
        return cov

    @staticmethod
    def _demand_cost(P, cov):
        return sum(abs(cov[s][d] - P.demand[s][d]) for s in range(P.S) for d in range(P.D))

    @staticmethod
    def _is_feasible(P, sol):
        OFF = Metaheuristic.OFF
        if len(sol) != P.N or any(len(r) != P.D for r in sol):
            return False
        if any(v != OFF and not (0 <= v < P.S and P.can[n][v]) for n, row in enumerate(sol) for v in row):
            return False
        cov = Metaheuristic._coverage(P, sol)
        return all(cov[s][d] >= 1 for s in range(P.S) for d in range(P.D))

    @staticmethod
    def _evaluate(P, sol):
        if sol is None:
            return math.inf
        if isinstance(sol[0][0], str):
            sol = P.from_output(sol)
        if not Metaheuristic._is_feasible(P, sol):
            return math.inf
        return Metaheuristic._demand_cost(P, Metaheuristic._coverage(P, sol)) + sum(
            Metaheuristic._nurse_cost(P, n, sol[n]) for n in range(P.N)
        )

    @staticmethod
    def _greedy_roster(P, rng, noise=0.3):
        OFF = Metaheuristic.OFF
        order = sorted(range(P.S), key=lambda s: sum(P.can[n][s] for n in range(P.N)))
        sol = [[OFF] * P.D for _ in range(P.N)]
        load = [0] * P.N
        days_off = [set(x) for x in P.days_off]
        shift_off = [set(x) for x in P.shift_off]
        for d in range(P.D):
            free = set(range(P.N))
            for phase in (0, 1):
                for s in order:
                    target = 1 if phase == 0 else P.demand[s][d]
                    have = sum(sol[n][d] == s for n in range(P.N))
                    while have < target:
                        best, best_score = None, math.inf
                        for n in free:
                            if not P.can[n][s]:
                                continue
                            score = load[n] / max(1, P.max_a[n]) + noise * rng.random()
                            score += 2.0 * (load[n] >= P.max_a[n])
                            score += 1.0 * (d in days_off[n]) + 1.0 * ((d, s) in shift_off[n])
                            if score < best_score:
                                best, best_score = n, score
                        if best is None or (phase == 1 and best_score >= 2.0):
                            break
                        sol[best][d] = s
                        free.discard(best)
                        load[best] += 1
                        have += 1
        return sol

    @staticmethod
    def _local_cost(P, n, row, a, b, streaks=True):
        OFF = Metaheuristic.OFF
        D = P.D
        c = 0
        if streaks:
            lo = a - 1 if a > 0 else 0
            hi = b + 1 if b < D - 1 else D - 1
            w0 = row[lo] != OFF
            s = lo
            while s > 0 and (row[s - 1] != OFF) == w0:
                s -= 1
            mincw, maxcw, mincf, maxcf = P.min_cw[n], P.max_cw[n], P.min_cf[n], P.max_cf[n]
            d = s
            while d <= hi:
                wd = row[d] != OFF
                e = d
                while e + 1 < D and (row[e + 1] != OFF) == wd:
                    e += 1
                run = e - d + 1
                if wd:
                    c += (mincw - run) if run < mincw else ((run - maxcw) if run > maxcw else 0)
                else:
                    c += (mincf - run) if run < mincf else ((run - maxcf) if run > maxcf else 0)
                d = e + 1
        cw, ssw = P.complete_we[n], P.same_shift_we[n]
        if cw or ssw:
            seen = None
            for d in range(a, b + 1):
                we = P.weekend_of[d]
                if we is None or we == seen:
                    continue
                seen = we
                x, y = row[we[0]], row[we[1]]
                if cw and (x == OFF) != (y == OFF):
                    c += 1
                if ssw and x != OFF and y != OFF and x != y:
                    c += 1
        first = P.pfirst[n]
        if first:
            st0 = a - P.plen[n] + 1
            for st in range(st0 if st0 > 0 else 0, b + 1):
                ps = first.get(row[st])
                if ps:
                    for p in ps:
                        L = len(p)
                        if st + L <= D:
                            k = 1
                            while k < L and row[st + k] == p[k]:
                                k += 1
                            c += k == L
        doff, soff = P.doff[n], P.soff[n]
        for d in range(a, b + 1):
            v = row[d]
            if v != OFF:
                c += doff[d]
                if v in soff[d]:
                    c += 1
        return c

    class _Roster:
        def __init__(self, P, sol):
            OFF = Metaheuristic.OFF
            P.prepare()
            self.P = P
            self.sol = [list(r) for r in sol]
            self.cov = Metaheuristic._coverage(P, self.sol)
            self.ncost = [Metaheuristic._nurse_cost(P, n, self.sol[n]) for n in range(P.N)]
            self.worked = [sum(v != OFF for v in r) for r in self.sol]
            self.cost = Metaheuristic._demand_cost(P, self.cov) + sum(self.ncost)

        def _asg(self, n, w):
            return Metaheuristic._dev(w, self.P.min_a[n], self.P.max_a[n])

        def try_change(self, n, d, v):
            OFF = Metaheuristic.OFF
            local_cost = Metaheuristic._local_cost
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
            st = (old == OFF) != (v == OFF)
            before = local_cost(self.P, n, row, d, d, st)
            row[d] = v
            after = local_cost(self.P, n, row, d, d, st)
            row[d] = old
            w = self.worked[n]
            dn = after - before + self._asg(n, w + (v != OFF) - (old != OFF)) - self._asg(n, w)
            return delta + dn, self.ncost[n] + dn

        def do_change(self, n, d, v, new_cost, delta):
            OFF = Metaheuristic.OFF
            old = self.sol[n][d]
            if old != OFF:
                self.cov[old][d] -= 1
            if v != OFF:
                self.cov[v][d] += 1
            self.worked[n] += (v != OFF) - (old != OFF)
            self.sol[n][d] = v
            self.ncost[n] = new_cost
            self.cost += delta

        def try_swap(self, n1, n2, d1, d2):
            OFF = Metaheuristic.OFF
            local_cost = Metaheuristic._local_cost
            P = self.P
            r1, r2, can = self.sol[n1], self.sol[n2], P.can
            changed = st = False
            w1 = w2 = 0
            for d in range(d1, d2 + 1):
                a, b = r1[d], r2[d]
                w1 += a != OFF
                w2 += b != OFF
                if (a == OFF) != (b == OFF):
                    st = True
                if a != b:
                    changed = True
                    if (b != OFF and not can[n1][b]) or (a != OFF and not can[n2][a]):
                        return None
            if not changed:
                return None
            b1 = local_cost(P, n1, r1, d1, d2, st)
            b2 = local_cost(P, n2, r2, d1, d2, st)
            r1[d1 : d2 + 1], r2[d1 : d2 + 1] = r2[d1 : d2 + 1], r1[d1 : d2 + 1]
            a1 = local_cost(P, n1, r1, d1, d2, st)
            a2 = local_cost(P, n2, r2, d1, d2, st)
            r1[d1 : d2 + 1], r2[d1 : d2 + 1] = r2[d1 : d2 + 1], r1[d1 : d2 + 1]
            W1, W2 = self.worked[n1], self.worked[n2]
            dn1 = a1 - b1 + self._asg(n1, W1 - w1 + w2) - self._asg(n1, W1)
            dn2 = a2 - b2 + self._asg(n2, W2 - w2 + w1) - self._asg(n2, W2)
            return dn1 + dn2, self.ncost[n1] + dn1, self.ncost[n2] + dn2

        def do_swap(self, n1, n2, d1, d2, c1, c2, delta):
            OFF = Metaheuristic.OFF
            r1, r2 = self.sol[n1], self.sol[n2]
            w1 = sum(v != OFF for v in r1[d1 : d2 + 1])
            w2 = sum(v != OFF for v in r2[d1 : d2 + 1])
            self.worked[n1] += w2 - w1
            self.worked[n2] += w1 - w2
            r1[d1 : d2 + 1], r2[d1 : d2 + 1] = r2[d1 : d2 + 1], r1[d1 : d2 + 1]
            self.ncost[n1], self.ncost[n2] = c1, c2
            self.cost += delta

        def random_move(self, rng, p_change, p_swap, max_block):
            OFF = Metaheuristic.OFF
            P = self.P
            r = rng.random()
            if r < p_change:
                n, d = rng.randrange(P.N), rng.randrange(P.D)
                options = P.allowed[n]
                k = rng.randrange(len(options) + 1)
                v = OFF if k == len(options) else options[k]
                res = self.try_change(n, d, v)
                return None if res is None else (res[0], ("C", n, d, v, res[1]))
            n1 = rng.randrange(P.N)
            n2 = rng.randrange(P.N - 1)
            n2 += n2 >= n1
            if r < p_change + p_swap:
                d1 = d2 = rng.randrange(P.D)
            else:
                L = rng.randint(2, min(max_block, P.D))
                d1 = rng.randrange(P.D - L + 1)
                d2 = d1 + L - 1
            res = self.try_swap(n1, n2, d1, d2)
            return None if res is None else (res[0], ("S", n1, n2, d1, d2, res[1], res[2]))

        def apply(self, move, delta):
            if move[0] == "C":
                self.do_change(*move[1:], delta)
            else:
                self.do_swap(*move[1:], delta)

    def read_problem_instance(self, problem_path):
        """
        TODO: This method is MANDATORY. The goal of this method is reading a hard drive path that contains a text file with a problem instance.
        The method should read all of the information in the problem instance and store it inside attributes of the Metaheuristic object.
        This method SHOULD NOT SEARCH nor carry out tasks that indirectly contribute to searching. Typically, you will prepare
        data structures to hold relevant information from the problem instance
        Args:
            problem_path: Text file that contains information about a problem instance
        """
        self.P = self._Problem(problem_path)

    def get_best_solution(self):
        """
        This method is used to return EXTERNALLY the best solution found so far in the metaheuristic. The solution should be returned in a very
        specific format. For that, you are addressed to the project specification. Please, bear in mind that, INTERNALLY, you can represent
        solutions in any format that you see fit. However, externally, solutions should always be returned in the same way in order to participate in the tournament.
        If you follow this template, self.best_solution should contain the best solution found so far and you should return that solution encoded in the specified format.
        If the returned solution does not follow the format specified in the project specification, you will be disqualified from the tournament.
        """
        if self.best_solution is None:
            return None
        return self.P.to_output(self.best_solution)

    def run(self):
        """
        This method is in charge of reading the problem instance from a file and then executing the whole logic of the metaheuristic, including initialization
        and the main search procedure.
        TODO: You should implement from the pass statement.
        """
        self.t_start = time.time()
        self.read_problem_instance(self.problem_path)  # You should keep this line. Otherwise, disqualified from the tournament
        self.t_end = self.t_start + self.time_deadline - self.safety_margin
        self.rng = random.Random(self.seed + 1000)
        R = self._Roster(self.P, self._greedy_roster(self.P, random.Random(self.seed)))
        self.update_best(R)
        self.anneal(R)

    def __init__(self, time_deadline, problem_path, **kwargs):
        """
        Class initializer. It takes as an argument the maximum computation time (in seconds), controlled externally, and the path that contains the problem instance to be solved
        YOU CAN MODIFY THE HEADER TO INCLUDE OPTIONAL PARAMETERS WITH DEFAULT VALUES ( e.g., __init__(self, time_deadline, problem_path, mut_prob=0.5) )
        You should configure the algorithm before its execution in this method (i.e., hyperparameter values, data structure initialization, etc.)
        Args:
            problem_path: String that contains the path to the file that describes the problem instance
            time_deadline: Computation time limit for the metaheuristic
            kwargs: Other arguments can be passed to the algorithm using key-value pairs. For instance, Metaheuristic(20, 'instance1.txt', mut_prob=0.3) would call the initializer with 20 seconds, for reading the instance1.txt file and passing an optional parameter of mut_prob=0.3
        """
        self.problem_path = problem_path
        self.best_solution = None
        self.time_deadline = time_deadline

        seed = kwargs.get("seed", None)
        self.seed = random.randrange(10**6) if seed is None else seed
        p = dict(self.FINAL_PARAMS)
        p.update(kwargs)
        self.safety_margin = p.get("safety_margin", 1.0)
        self.accept0, self.tf = p["accept0"], p["tf"]
        self.moves = (p["p_change"], p["p_swap"], p["max_block"])
        self.best_cost = math.inf
        self.best_objective = math.inf
        self.iterations = 0
        self.trace = []

    def update_best(self, R):
        if R.cost < self.best_cost:
            self.best_cost = R.cost
            self.best_objective = R.cost
            self.best_solution = [list(r) for r in R.sol]
            self.trace.append((round(time.time() - self.t_start, 3), R.cost))

    def calibrate_t0(self, R, samples=300):
        ups = []
        for _ in range(20 * samples):
            res = R.random_move(self.rng, *self.moves)
            if res is not None and res[0] > 0:
                ups.append(res[0])
                if len(ups) == samples:
                    break
        avg = sum(ups) / len(ups) if ups else 1.0
        return -avg / math.log(self.accept0)

    def anneal(self, R):
        rng, moves = self.rng, self.moves
        T0 = self.calibrate_t0(R)
        t0 = time.time()
        total = max(1e-6, self.t_end - t0)
        T = T0
        exp, rand = math.exp, rng.random
        it = 0
        while True:
            if it & 255 == 0:
                now = time.time()
                if now >= self.t_end:
                    break
                T = T0 * self.tf ** ((now - t0) / total)
            it += 1
            res = R.random_move(rng, *moves)
            if res is None:
                continue
            delta, move = res
            if delta <= 0 or rand() < exp(-delta / T):
                R.apply(move, delta)
                if R.cost < self.best_cost:
                    self.update_best(R)
        self.iterations += it