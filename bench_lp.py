"""
bench_lp.py : Min-Lorenz v1 et v2, résolution de chaque seuil par linear_sum_assignment (scipy)
ou par PL Gurobi (avec / sans warm start).

    v1  coûts max(c, t), tous les seuils (comme min_lorenz.py)
    v2  coûts max(c - t, 0), arrêt dès que l'affectation trouvée coûte 0

Usage :
    python bench_lp.py 200                      # n = 200, v1 et v2, familles uniform et 2_aff
    python bench_lp.py 200 --variants v2 --families uniform heterogene --nb-instances 5
    python bench_lp.py 200 --out-csv ../results/bench_lp/bench_lp_n200.csv

Avec --out-csv, chaque instance ajoute une ligne par méthode de résolution (scipy, warm,
sans warm) au fichier CSV, dès qu'elle est terminée. bench_lp_to_excel.py rassemble ensuite
ces fichiers dans un classeur Excel.
"""
import argparse
import csv
import os
import time

import gurobipy as gp
import numpy as np
from scipy.optimize import linear_sum_assignment

from instance_generator import generate_instances_by_type


def owa(C, a, W):
    return float(np.sort(C[np.arange(len(a)), a])[::-1] @ W)


def threshold_costs(C, t, variant):
    return np.maximum(C, t) if variant == "v1" else np.maximum(C - t, 0)


def stop(temp, a, variant):
    """Arrêt anticipé de v2 : l'affectation trouvée a un coût nul. v1 parcourt tous les seuils."""
    return variant == "v2" and temp[np.arange(len(a)), a].sum() <= 1e-9


def thresholds(C, variant):
    # comme min_lorenz.py : v1 et v2 démarrent après la plus petite valeur
    return np.unique(C)[1:]


def ml_lsa(C, W, variant):
    best, k = owa(C, linear_sum_assignment(C)[1], W), 1
    for t in thresholds(C, variant):
        temp = threshold_costs(C, t, variant)
        _, a = linear_sum_assignment(temp)
        k += 1
        best = min(best, owa(C, a, W))
        if stop(temp, a, variant):
            break
    return best, k


def ml_gurobi(C, W, variant, warm=True, method=0):
    n = len(C)
    env = gp.Env(params={"OutputFlag": 0})
    m = gp.Model(env=env)
    m.Params.Threads = 1
    #m.Params.Method = method                      # 0 : simplexe primal, 1 : simplexe dual
    x = m.addMVar((n, n), lb=0.0, ub=1.0)
    m.addConstr(x.sum(axis=1) == 1)
    m.addConstr(x.sum(axis=0) == 1)
    best, k, pivots, nonint = np.inf, 0, 0, 0
    for t in np.r_[np.nan, thresholds(C, variant)]:   # nan : min-somme sur les coûts bruts
        temp = C if np.isnan(t) else threshold_costs(C, t, variant)
        x.Obj = temp                                   # seule modification : les coûts
        if not warm:
            m.reset()                                  # oublie la base précédente
        m.optimize()
        k += 1
        pivots += m.IterCount
        X = x.X
        a = X.argmax(axis=1)
        nonint += not np.allclose(X, np.rint(X), atol=1e-6)
        best = min(best, owa(C, a, W))
        if not np.isnan(t) and stop(temp, a, variant):
            break
    m.dispose()
    env.dispose()
    return best, k, pivots, nonint


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="?", default=40)
    p.add_argument("--variants", nargs="+", choices=["v1", "v2"], default=["v1", "v2"])
    p.add_argument("--families", nargs="+", default=["uniform", "2_aff"])
    p.add_argument("--w-type", default="linear_weights")
    p.add_argument("--nb-instances", type=int, default=3)
    p.add_argument("--out-csv", default=None,
                   help="fichier CSV où ajouter les résultats (une ligne par instance et par solveur)")
    args = p.parse_args()

    def write_rows(rows):
        if not args.out_csv:
            return
        folder = os.path.dirname(args.out_csv)
        if folder:
            os.makedirs(folder, exist_ok=True)
        new = not os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)

    solvers = [(True, 0, "warm"),
               (False, 0, "sans warm")]
    for variant in args.variants:
        for fam in args.families:
            for d in generate_instances_by_type(fam, args.n, args.nb_instances, args.w_type, 0):
                C, W = d["cost_matrix"], d["W"]
                t0 = time.perf_counter()
                v0, k0 = ml_lsa(C, W, variant)
                t_lsa = time.perf_counter() - t0
                line = (f"{variant} {fam:8s} n={args.n} inst {d['instance']}: {k0:5d} seuils | "
                        f"scipy {t_lsa:7.3f} s")
                base = {"variant": variant, "family": fam, "w_type": args.w_type, "n": args.n,
                        "instance": d["instance"]}
                rows = [{**base, "solver": "scipy", "time_s": t_lsa, "thresholds": k0,
                         "pivots_per_threshold": "", "owa": v0, "same_owa_as_scipy": True,
                         "non_integer_solves": 0}]
                for warm, method, name in solvers:
                    t0 = time.perf_counter()
                    v, k, piv, ni = ml_gurobi(C, W, variant, warm, method)
                    tg = time.perf_counter() - t0
                    line += (f" | {name}: {tg:7.3f} s ({piv / k:5.1f} pivots/seuil"
                             f"{', OWA différente' if not np.isclose(v, v0) else ''}"
                             f"{f', {ni} non entières' if ni else ''})")
                    rows.append({**base, "solver": f"gurobi {name}", "time_s": tg, "thresholds": k,
                                 "pivots_per_threshold": piv / k, "owa": v,
                                 "same_owa_as_scipy": bool(np.isclose(v, v0)),
                                 "non_integer_solves": ni})
                print(line, flush=True)
                write_rows(rows)
