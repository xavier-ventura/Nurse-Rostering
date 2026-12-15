"""
Prueba el margen de seguridad del MILP simulando el torneo: cada ejecución corre en un
proceso aparte que se mata al llegar al límite. Si el proceso no termina a tiempo,
no hay solución (en el torneo contaría como infinito).

Uso (desde la carpeta que contiene milp.py):
    python test_margin.py --instances-dir ./data/instances --instances 06 07 \
        --solver CBC --limit 120 --margins default 10 20 30

Requisito: milp.py debe aceptar el argumento opcional safety_margin (ver respuesta).
"""
import argparse
import json
import subprocess
import sys
import time

CHILD = """
import json, sys
from milp import MILP
path, solver, limit, margin = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
kw = {} if margin == "default" else {"safety_margin": float(margin)}
m = MILP(limit, path, solver_type=solver, **kw)
m.run()
print("RESULT " + json.dumps({"status": m.status, "obj": m.best_objective,
                              "has_solution": m.get_best_solution() is not None}))
"""


def run_once(path, solver, limit, margin):
    t0 = time.time()
    try:
        out = subprocess.run([sys.executable, "-c", CHILD, path, solver, str(limit), str(margin)],
                             capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"elapsed": time.time() - t0, "killed": True}
    elapsed = time.time() - t0
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
            res.update({"elapsed": elapsed, "killed": False})
            return res
    return {"elapsed": elapsed, "killed": False, "error": out.stderr[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances-dir", default="./data/instances")
    ap.add_argument("--instances", nargs="+", default=["06", "07"])
    ap.add_argument("--solver", default="CBC")
    ap.add_argument("--limit", type=float, default=120)
    ap.add_argument("--margins", nargs="+", default=["default"])
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()

    print(f"{'inst':<6}{'margin':<10}{'elapsed(s)':<12}{'status':<12}{'obj':<10}resultado")
    for inst in a.instances:
        path = f"{a.instances_dir}/{inst}.json"
        for margin in a.margins:
            for _ in range(a.repeats):
                r = run_once(path, a.solver, a.limit, margin)
                if r.get("killed"):
                    verdict = "FALLO: matado, sin solucion"
                elif r.get("error"):
                    verdict = "ERROR: " + r["error"]
                elif r["elapsed"] > a.limit:
                    verdict = "FALLO: pasa del limite"
                elif r["elapsed"] > a.limit - 5:
                    verdict = "AJUSTADO (<5 s de holgura)"
                else:
                    verdict = "OK"
                print(f"{inst:<6}{margin:<10}{r['elapsed']:<12.1f}{str(r.get('status')):<12}"
                      f"{str(r.get('obj')):<10}{verdict}")


if __name__ == "__main__":
    main()
