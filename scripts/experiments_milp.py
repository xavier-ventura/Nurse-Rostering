"""
Uso:
    python scripts/experiments_milp.py
    python scripts/experiments_milp.py --instances-dir ./data/instances --time-limit 120 --solvers CBC SCIP HIGHS
    python scripts/experiments_milp.py --solo-analisis results_milp.csv     # solo estadísticas, sin ejecutar solvers
"""
import argparse
import csv
import glob
import math
import os
import sys
import time

# Permite importar milp.py tanto si está en la raíz como en scripts/
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from milp import MILP


def analizar(csv_path, ref="CBC"):
    """Estadísticas del benchmark MILP (Derrac et al., 2011): rangos medios, Friedman y Wilcoxon pareado."""
    import pandas as pd
    from scipy import stats

    df = pd.read_csv(csv_path)
    # "-" (sin solución) -> NaN -> infinito, igual que en el torneo
    df["obj"] = pd.to_numeric(df["Objetivo"], errors="coerce").fillna(math.inf)
    obj = df.pivot(index="Instancia", columns="Solver", values="obj")
    tim = df.pivot(index="Instancia", columns="Solver", values="Tiempo (s)")
    solvers = list(obj.columns)

    print("\n### Estadísticas del benchmark MILP\n")
    print("Objetivo medio, tiempo medio y rango medio (1 = mejor; empates = rango medio):")
    ranks = obj.rank(axis=1, method="average")
    resumen = pd.DataFrame({"obj_medio": obj.mean().replace(math.inf, float("nan")),
                            "tiempo_medio": tim.mean(),
                            "rango_medio": ranks.mean()}).round(2)
    print(resumen.to_string())

    if len(solvers) >= 3:
        chi2, p = stats.friedmanchisquare(*[obj[s] for s in solvers])   # con corrección de empates
        print(f"\nFriedman: chi2 = {chi2:.2f}, p = {p:.3f}")

    if ref not in solvers:
        return
    BIG = 1e6    # sustituye a inf solo para poder rangear las diferencias en el Wilcoxon
    a = obj[ref].replace(math.inf, BIG)
    print(f"\nComparaciones pareadas contra {ref} (victorias/empates/derrotas en objetivo):")
    for s in solvers:
        if s == ref:
            continue
        b = obj[s].replace(math.inf, BIG)
        d = b - a                                              # > 0 : ref es mejor
        gana, empata, pierde = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        gana_tiempo = int(((d == 0) & (tim[ref] < tim[s])).sum())
        p = 1.0 if (d == 0).all() else stats.wilcoxon(a, b, zero_method="wilcox").pvalue
        print(f"  {ref} vs {s}: {gana}/{empata}/{pierde} | de los {empata} empates, {ref} es más rápido en {gana_tiempo}"
              f" | Wilcoxon bilateral p = {p:.4f} (n = {gana + pierde} pares con diferencia)")


def run_experiments(instances_dir, solvers, time_limit, output_csv):
    instance_paths = sorted(glob.glob(os.path.join(instances_dir, "*.json")))
    if not instance_paths:
        print(f"No se encontraron archivos .json en: {instances_dir}")
        return

    rows = []

    for solver_type in solvers:
        for path in instance_paths:
            inst_name = os.path.basename(path)
            print(f"Ejecutando {solver_type} en {inst_name}...", end=" ", flush=True)

            modelo = MILP(time_limit, path, solver_type=solver_type)
            t0 = time.time()
            modelo.run()
            elapsed = time.time() - t0

            status = getattr(modelo, "status", "UNKNOWN")
            sol = modelo.get_best_solution()
            obj = round(modelo.best_objective, 2) if (sol is not None and hasattr(modelo, "best_objective")) else None

            print(f"Estado={status} | Obj={obj} | Tiempo={elapsed:.2f}s")

            rows.append({
                "Solver": solver_type,
                "Instancia": inst_name,
                "Estado": status,
                "Objetivo": obj if obj is not None else "-",
                "Tiempo (s)": round(elapsed, 2),
            })

    # Guardar en CSV
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Solver", "Instancia", "Estado", "Objetivo", "Tiempo (s)"])
        writer.writeheader()
        writer.writerows(rows)

    # Imprimir tabla en Markdown
    print("\n### Resultados por instancia y solver\n")
    print("| Solver | Instancia | Estado | Objetivo | Tiempo (s) |")
    print("| ------ | --------- | ------ | -------- | ---------- |")
    for r in rows:
        print(f"| {r['Solver']} | {r['Instancia']} | {r['Estado']} | {r['Objetivo']} | {r['Tiempo (s)']:.2f} |")

    # Resumen por solver
    print("\n### Resumen medio por solver\n")
    print("| Solver | Óptimas | Factibles | Sin solución | Obj. medio | Tiempo medio (s) |")
    print("| ------ | ------- | --------- | ------------ | ---------- | ---------------- |")
    for solver_type in solvers:
        s_rows = [r for r in rows if r["Solver"] == solver_type]
        opt_cnt = sum(1 for r in s_rows if r["Estado"] == "OPTIMAL")
        feas_cnt = sum(1 for r in s_rows if r["Estado"] == "FEASIBLE")
        none_cnt = sum(1 for r in s_rows if r["Estado"] not in ("OPTIMAL", "FEASIBLE"))
        objs = [r["Objetivo"] for r in s_rows if isinstance(r["Objetivo"], (int, float))]
        # Si algún caso no tiene solución, el objetivo medio no es comparable (cuenta como infinito)
        avg_obj = f"{sum(objs) / len(objs):.2f}" if objs and none_cnt == 0 else "-"
        avg_time = sum(r["Tiempo (s)"] for r in s_rows) / len(s_rows)
        print(f"| {solver_type} | {opt_cnt} | {feas_cnt} | {none_cnt} | {avg_obj} | {avg_time:.2f} |")

    print(f"\nResultados guardados en: {output_csv}")

    analizar(output_csv)


def main():
    parser = argparse.ArgumentParser(description="Benchmark del modelo MILP en las 7 instancias.")
    parser.add_argument("--instances-dir", default="./data/instances", help="Carpeta con los .json")
    parser.add_argument("--time-limit", type=int, default=120, help="Límite de tiempo en segundos")
    parser.add_argument("--solvers", nargs="+", default=["CBC", "SCIP", "HIGHS"], help="Lista de solvers a probar")
    parser.add_argument("--output-csv", default="results_milp.csv", help="Ruta del CSV de salida")
    parser.add_argument("--solo-analisis", metavar="CSV", help="Solo analiza un CSV ya generado, sin ejecutar solvers")
    args = parser.parse_args()

    if args.solo_analisis:
        analizar(args.solo_analisis)
        return

    run_experiments(args.instances_dir, args.solvers, args.time_limit, args.output_csv)


if __name__ == "__main__":
    main()