"""
metaheuristic.py - simulated annealing for the nurse rostering project (OPT 2026).

Representation: nurse x day matrix, always feasible. Start: randomised greedy roster.
Moves: CHANGE / SWAP / BLOCK with windowed delta evaluation. Search: simulated annealing with a
calibrated initial temperature and clock-driven geometric cooling. Standard library only.
Generated from tools/final_src.py (same code as 04_Metaheuristica_Completa.ipynb);
every design decision is explained in 04_Metaheuristica_Explicada.pdf.
"""
import json
import math
import random
import time

OFF = -1          # value of a day off inside the roster matrix (shifts are 0, 1, 2, ...)

class Problem:
    """All the data of one instance, stored in plain lists indexed by integers (fast to read)."""

    def __init__(self, path):
        with open(path) as f:
            data = json.load(f)
        self.D = data["number_of_days"]                                # days in the roster (28)
        self.shift_ids = [s["shift_id"] for s in data["shifts"]]        # e.g. ['E', 'L', 'D', 'N', 'DH']
        self.S = len(self.shift_ids)
        self.shift_index = {s: i for i, s in enumerate(self.shift_ids)}
        self.demand = [list(s["demand"]) for s in data["shifts"]]       # demand[s][d]
        skill = [s["needed_skill"] for s in data["shifts"]]
        nurses = data["nurses"]
        self.N = len(nurses)
        # can[n][s]: nurse n has the skill of shift s.   allowed[n]: the shifts nurse n can work
        self.can = [[skill[s] in nu["skills"] for s in range(self.S)] for nu in nurses]
        self.allowed = [[s for s in range(self.S) if self.can[n][s]] for n in range(self.N)]
        # contract of every nurse (one list per rule, index = nurse)
        self.min_a = [nu["min_assignments"] for nu in nurses]
        self.max_a = [nu["max_assignments"] for nu in nurses]
        self.min_cw = [nu["min_consecutive_days"] for nu in nurses]
        self.max_cw = [nu["max_consecutive_days"] for nu in nurses]
        self.min_cf = [nu["min_consecutive_free_days"] for nu in nurses]
        self.max_cf = [nu["max_consecutive_free_days"] for nu in nurses]
        self.complete_we = [bool(nu.get("complete_weekends", False)) for nu in nurses]
        self.same_shift_we = [bool(nu.get("same_shift_weekend", False)) for nu in nurses]
        # unwanted patterns as tuples of values, e.g. 'L-D' -> (1, 2), 'N-OFF-E' -> (3, -1, 0)
        self.patterns = [[tuple(OFF if t.strip().upper() == "OFF" else self.shift_index.get(t.strip(), -99)
                                for t in p.split("-"))
                          for p in nu.get("unwanted_patterns", [])] for nu in nurses]
        self.days_off = [sorted(set(nu.get("days_off_requests", []))) for nu in nurses]
        self.shift_off = [sorted({(r["day"], self.shift_index[r["shift_type"]])
                                  for r in nu.get("shift_off_requests", [])
                                  if r["shift_type"] in self.shift_index}) for nu in nurses]
        # weekends = (Saturday, Sunday) pairs, day 0 is a Monday
        self.weekends = [(d, d + 1) for d in range(5, self.D - 1, 7)]

    def prepare(self):
        """Small tables that let the fast evaluation answer 'what is on day d?' in one step.
        Called from run() (when the first Roster is built), not when reading the instance:
        the template does not allow precomputations in read_problem_instance."""
        if hasattr(self, "weekend_of"):
            return
        D, N = self.D, self.N
        self.weekend_of = [None] * D                     # day -> its (Saturday, Sunday) pair or None
        for sat, sun in self.weekends:
            self.weekend_of[sat] = self.weekend_of[sun] = (sat, sun)
        self.doff = [[0] * D for _ in range(N)]          # doff[n][d] = 1 if nurse n asked day d off
        self.soff = [[() for _ in range(D)] for _ in range(N)]   # soff[n][d] = shifts n asked not to work on d
        self.pfirst, self.plen = [], []                  # patterns grouped by first value, longest pattern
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
        """Integer roster -> tournament format (N lists of D strings 'E', 'L', ..., 'OFF')."""
        return [["OFF" if v == OFF else self.shift_ids[v] for v in row] for row in sol]

    def from_output(self, out):
        return [[OFF if v == "OFF" else self.shift_index[v] for v in row] for row in out]

def dev(x, lo, hi):
    """How far x is outside the interval [lo, hi] (0 if inside)."""
    return lo - x if x < lo else (x - hi if x > hi else 0)


def nurse_cost(P, n, row):
    """All the penalties of ONE nurse (one row of the roster). Used to build the first roster."""
    cost = 0
    worked = 0
    prev, run = None, 0                      # current streak: working? and its length
    for v in row:
        w = v != OFF
        worked += w
        if w == prev:
            run += 1
        else:
            if run:                          # a streak just ended
                cost += dev(run, P.min_cw[n], P.max_cw[n]) if prev else dev(run, P.min_cf[n], P.max_cf[n])
            prev, run = w, 1
    cost += dev(run, P.min_cw[n], P.max_cw[n]) if prev else dev(run, P.min_cf[n], P.max_cf[n])
    cost += dev(worked, P.min_a[n], P.max_a[n])                       # number of working days
    for sat, sun in P.weekends:
        a, b = row[sat], row[sun]
        cost += P.complete_we[n] and (a == OFF) != (b == OFF)          # half weekend
        cost += P.same_shift_we[n] and a != OFF and b != OFF and a != b  # two different weekend shifts
    for p in P.patterns[n]:                                           # unwanted sequences
        cost += sum(tuple(row[d:d + len(p)]) == p for d in range(P.D - len(p) + 1))
    cost += sum(row[d] != OFF for d in P.days_off[n])                 # requested day off not given
    cost += sum(row[d] == s for d, s in P.shift_off[n])               # requested shift off not given
    return int(cost)


def coverage(P, sol):
    """cov[s][d] = how many nurses work shift s on day d."""
    cov = [[0] * P.D for _ in range(P.S)]
    for row in sol:
        for d, v in enumerate(row):
            if v != OFF:
                cov[v][d] += 1
    return cov


def demand_cost(P, cov):
    """Sum over every day and shift of |nurses working - nurses wanted|."""
    return sum(abs(cov[s][d] - P.demand[s][d]) for s in range(P.S) for d in range(P.D))


def is_feasible(P, sol):
    """Hard rules: one value per (nurse, day), only shifts the nurse is qualified for,
    and at least one nurse in every shift of every day."""
    if len(sol) != P.N or any(len(r) != P.D for r in sol):
        return False
    if any(v != OFF and not (0 <= v < P.S and P.can[n][v]) for n, row in enumerate(sol) for v in row):
        return False
    cov = coverage(P, sol)
    return all(cov[s][d] >= 1 for s in range(P.S) for d in range(P.D))


def evaluate(P, sol):
    """Official cost of a full roster, computed from scratch (infinite if infeasible)."""
    if sol is None:
        return math.inf
    if isinstance(sol[0][0], str):
        sol = P.from_output(sol)
    if not is_feasible(P, sol):
        return math.inf
    return demand_cost(P, coverage(P, sol)) + sum(nurse_cost(P, n, sol[n]) for n in range(P.N))

def greedy_roster(P, rng, noise=0.3):
    """Randomised greedy start (GRASP-like). Day by day, every slot goes to the free qualified
    nurse with the lowest score = how full their contract is + penalties for requested days or
    shifts off + a little noise. First every shift gets one nurse (hard rule), then the
    shifts are filled up to the demand, but never by pushing a nurse above max_assignments."""
    order = sorted(range(P.S), key=lambda s: sum(P.can[n][s] for n in range(P.N)))  # rare skills first
    sol = [[OFF] * P.D for _ in range(P.N)]
    load = [0] * P.N
    days_off = [set(x) for x in P.days_off]
    shift_off = [set(x) for x in P.shift_off]
    for d in range(P.D):
        free = set(range(P.N))
        for phase in (0, 1):                     # phase 0: one nurse per shift, phase 1: up to demand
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

def local_cost(P, n, row, a, b, streaks=True):
    """The part of nurse n's cost that can change when only the days a..b of its row change.
    It is always used as a difference (after the move - before the move), so it only needs to
    look at a small window. streaks=False skips the streak check when no day switches between
    working and resting. (The 'number of working days' rule is handled with a counter.)"""
    D = P.D
    c = 0
    if streaks:                              # streaks that touch the days a-1 .. b+1
        lo = a - 1 if a > 0 else 0
        hi = b + 1 if b < D - 1 else D - 1
        w0 = row[lo] != OFF
        s = lo
        while s > 0 and (row[s - 1] != OFF) == w0:      # go back to where that streak starts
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
    if cw or ssw:                            # weekends that contain a changed day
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
    if first:                                # unwanted patterns that could overlap the days a..b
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
    for d in range(a, b + 1):                # requests on the changed days
        v = row[d]
        if v != OFF:
            c += doff[d]
            if v in soff[d]:
                c += 1
    return c

class Roster:
    """The current roster plus a few running totals, so that a move is scored in microseconds.
       sol[n][d] : value of nurse n on day d (shift index or OFF)
       cov[s][d] : nurses working shift s on day d
       ncost[n]  : penalty of nurse n         worked[n] : working days of nurse n
       cost      : total cost = demand part + sum(ncost)"""

    def __init__(self, P, sol):
        P.prepare()
        self.P = P
        self.sol = [list(r) for r in sol]
        self.cov = coverage(P, self.sol)
        self.ncost = [nurse_cost(P, n, self.sol[n]) for n in range(P.N)]
        self.worked = [sum(v != OFF for v in r) for r in self.sol]
        self.cost = demand_cost(P, self.cov) + sum(self.ncost)

    def _asg(self, n, w):
        return dev(w, self.P.min_a[n], self.P.max_a[n])

    # ---- CHANGE: nurse n gets value v on day d -------------------------------------------------
    def try_change(self, n, d, v):
        """Returns (delta, new cost of nurse n), or None if the move changes nothing or leaves
        a shift without any nurse (hard rule)."""
        row = self.sol[n]
        old = row[d]
        if old == v:
            return None
        cov, dem = self.cov, self.P.demand
        delta = 0
        if old != OFF:
            c = cov[old][d]
            if c <= 1:
                return None                              # nobody else covers that shift
            delta += abs(c - 1 - dem[old][d]) - abs(c - dem[old][d])
        if v != OFF:
            c = cov[v][d]
            delta += abs(c + 1 - dem[v][d]) - abs(c - dem[v][d])
        st = (old == OFF) != (v == OFF)                  # does the day switch work <-> rest?
        before = local_cost(self.P, n, row, d, d, st)
        row[d] = v
        after = local_cost(self.P, n, row, d, d, st)
        row[d] = old
        w = self.worked[n]
        dn = after - before + self._asg(n, w + (v != OFF) - (old != OFF)) - self._asg(n, w)
        return delta + dn, self.ncost[n] + dn

    def do_change(self, n, d, v, new_cost, delta):
        old = self.sol[n][d]
        if old != OFF:
            self.cov[old][d] -= 1
        if v != OFF:
            self.cov[v][d] += 1
        self.worked[n] += (v != OFF) - (old != OFF)
        self.sol[n][d] = v
        self.ncost[n] = new_cost
        self.cost += delta

    # ---- SWAP (one day) and BLOCK (several days): nurses n1 and n2 exchange days d1..d2 -------
    def try_swap(self, n1, n2, d1, d2):
        """Coverage does not change (the same shifts are still worked), only the two rows."""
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
                    return None                          # a nurse would get a shift without the skill
        if not changed:
            return None
        b1 = local_cost(P, n1, r1, d1, d2, st)
        b2 = local_cost(P, n2, r2, d1, d2, st)
        r1[d1:d2 + 1], r2[d1:d2 + 1] = r2[d1:d2 + 1], r1[d1:d2 + 1]
        a1 = local_cost(P, n1, r1, d1, d2, st)
        a2 = local_cost(P, n2, r2, d1, d2, st)
        r1[d1:d2 + 1], r2[d1:d2 + 1] = r2[d1:d2 + 1], r1[d1:d2 + 1]
        W1, W2 = self.worked[n1], self.worked[n2]
        dn1 = a1 - b1 + self._asg(n1, W1 - w1 + w2) - self._asg(n1, W1)
        dn2 = a2 - b2 + self._asg(n2, W2 - w2 + w1) - self._asg(n2, W2)
        return dn1 + dn2, self.ncost[n1] + dn1, self.ncost[n2] + dn2

    def do_swap(self, n1, n2, d1, d2, c1, c2, delta):
        r1, r2 = self.sol[n1], self.sol[n2]
        w1 = sum(v != OFF for v in r1[d1:d2 + 1])
        w2 = sum(v != OFF for v in r2[d1:d2 + 1])
        self.worked[n1] += w2 - w1
        self.worked[n2] += w1 - w2
        r1[d1:d2 + 1], r2[d1:d2 + 1] = r2[d1:d2 + 1], r1[d1:d2 + 1]
        self.ncost[n1], self.ncost[n2] = c1, c2
        self.cost += delta

    # ---- one random neighbour -------------------------------------------------------------------
    def random_move(self, rng, p_change, p_swap, max_block):
        """CHANGE with probability p_change, SWAP with probability p_swap, otherwise BLOCK of
        2..max_block days. Returns (delta, move) or None if the drawn move is not valid."""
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
        n2 += n2 >= n1                                   # two different nurses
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

FINAL_PARAMS = {"accept0": 0.05,      # probability of accepting an average worse move at the start
                "tf": 0.001,          # final temperature = tf * initial temperature
                "p_change": 0.7,      # share of CHANGE moves
                "p_swap": 0.15,       # share of one-day SWAP moves (the rest, 0.15, are BLOCK moves)
                "max_block": 7}       # longest BLOCK, in days


class Metaheuristic:
    """Simulated annealing over feasible rosters (tournament class: the headers of the four
    mandatory methods are the ones of the template)."""

    def read_problem_instance(self, problem_path):
        """Only reads the data; no searching here."""
        self.P = Problem(problem_path)

    def get_best_solution(self):
        """Best roster so far in the tournament format: N lists of D strings ('E', ..., 'OFF')."""
        if self.best_solution is None:
            return None
        return self.P.to_output(self.best_solution)

    def run(self):
        self.t_start = time.time()
        self.read_problem_instance(self.problem_path)  # You should keep this line. Otherwise, disqualified from the tournament
        self.t_end = self.t_start + self.time_deadline - self.safety_margin
        self.rng = random.Random(self.seed + 1000)              # randomness of the search
        R = Roster(self.P, greedy_roster(self.P, random.Random(self.seed)))
        self.update_best(R)
        self.anneal(R)

    def __init__(self, time_deadline, problem_path, seed=None, **kwargs):
        self.problem_path = problem_path
        self.best_solution = None
        self.time_deadline = time_deadline
        self.seed = random.randrange(10 ** 6) if seed is None else seed    # new seed every run
        p = dict(FINAL_PARAMS)
        p.update(kwargs)                                  # e.g. Metaheuristic(120, path, tf=0.01)
        self.safety_margin = p.get("safety_margin", 1.0)  # stop 1 s before the deadline
        self.accept0, self.tf = p["accept0"], p["tf"]
        self.moves = (p["p_change"], p["p_swap"], p["max_block"])
        self.best_cost = math.inf
        self.iterations = 0
        self.trace = []                                   # (seconds, best cost) at every improvement

    # ---- search ---------------------------------------------------------------------------------
    def update_best(self, R):
        if R.cost < self.best_cost:
            self.best_cost = R.cost
            self.best_solution = [list(r) for r in R.sol]
            self.trace.append((round(time.time() - self.t_start, 3), R.cost))

    def calibrate_t0(self, R, samples=300):
        """Initial temperature such that an average worse move is accepted with probability accept0:
        exp(-avg / T0) = accept0  ->  T0 = -avg / ln(accept0)."""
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
        """Simulated annealing. A move that does not worsen the cost is always accepted, a worse one
        with probability exp(-delta / T). The temperature falls with the time used:
        T(t) = T0 * tf ** (t / total), so the whole cooling fits in the time limit on any computer."""
        rng, moves = self.rng, self.moves
        T0 = self.calibrate_t0(R)
        t0 = time.time()
        total = max(1e-6, self.t_end - t0)
        T = T0
        exp, rand = math.exp, rng.random
        it = 0
        while True:
            if it & 255 == 0:                             # look at the clock every 256 moves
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
