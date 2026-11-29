"""
export_times_latex.py : tableaux LaTeX des temps d'exécution de chaque méthode, avec et sans
warm start.

Un tableau par (génération des coûts, type de poids) ; une ligne par n ; une colonne par
méthode (et par jeu de paramètres pour Chen et al.). Pour chaque méthode qui a une version
avec warm start (exact -> exact_warm_start, ou X -> X_warm_start), une colonne
"accélération" donne le rapport temps sans warm start / temps avec warm start, calculé
sur les instances terminées par les deux.

Usage :
    python export_times_latex.py --results-dir ../results/assignment_ordi \
        --out ../results/assignment_ordi/times.tex
    options : --stat median, --methods exact exact_warm_start min_lorenz,
              --gen-inst uniform 2_aff, --w-types linear_weights, --n 10 20 50,
              --nb-instances 30, --decimals 2, --resize

Nécessite export_results.py et export_latex.py dans le même dossier.
"""

import argparse

import numpy as np
import pandas as pd

from export_latex import (_escape, _fmt_time, _method_order, instances_label, method_label,
                          weights_label)
from export_results import (EXACT_METHOD, WARM_START_METHOD, family_order, load_results,
                            parse_instance_tag)

WARM_SUFFIX = "_warm_start"
KEYS = ["instance_tag", "w_type", "seed", "instance"]


def warm_counterpart(method):
    """Nom de la version avec warm start d'une méthode."""
    return WARM_START_METHOD if method == EXACT_METHOD else method + WARM_SUFFIX


def _variant_key(row):
    return (row["method"],
            None if pd.isna(row.get("delta")) else float(row["delta"]),
            None if pd.isna(row.get("eps")) else float(row["eps"]))


def time_table(df, stat="mean", nb_instances=None):
    """
    Une ligne par (famille, poids, n, variante de méthode) :
        time       temps moyen ou médian (s) sur toutes les instances, terminées ou non
        n_done     nombre d'instances terminées ('completed')
        n_total    nombre d'instances (ou nb_instances s'il est donné)
        timeouts   True si au moins une instance n'est pas terminée
    """
    agg = np.median if stat == "median" else np.mean
    rows = []
    group_keys = ["instance_tag", "w_type", "n", "method", "delta", "eps"]
    for key, g in df.groupby(group_keys, dropna=False, sort=False):
        tag, w_type, n, method, delta, eps = key
        t = pd.to_numeric(g["time_s"], errors="coerce").dropna()
        done = int((g["status"] == "completed").sum())
        rows.append({"instance_tag": tag, "w_type": w_type, "n": int(n), "method": method,
                     "delta": delta, "eps": eps,
                     "time": float(agg(t)) if len(t) else np.nan,
                     "n_done": done, "n_total": nb_instances or len(g),
                     "timeouts": done < len(g)})
    return pd.DataFrame(rows)


def speedups(df):
    """
    Rapport (somme des temps sans warm start) / (somme des temps avec warm start), sur les
    instances terminées par les deux versions. Une ligne par (famille, poids, n, méthode).
    """
    rows = []
    done = df[df["status"] == "completed"]
    for method in sorted(set(df["method"])):
        warm = warm_counterpart(method)
        if warm not in set(df["method"]) or method.endswith(WARM_SUFFIX):
            continue
        a = done[done["method"] == method]
        b = done[done["method"] == warm]
        m = a.merge(b, on=KEYS + ["n"], suffixes=("", "_w"))
        for (tag, w_type, n), g in m.groupby(["instance_tag", "w_type", "n"]):
            tw = g["time_s_w"].sum()
            rows.append({"instance_tag": tag, "w_type": w_type, "n": int(n), "method": method,
                         "speedup": g["time_s"].sum() / tw if tw > 0 else np.nan,
                         "n_common": len(g)})
    return pd.DataFrame(rows, columns=["instance_tag", "w_type", "n", "method", "speedup", "n_common"])


def _cell_time(r, decimals, best):
    if r is None or pd.isna(r["time"]):
        return "--"
    txt = _fmt_time(r["time"], decimals)
    if best is not None and np.isclose(r["time"], best):
        txt = rf"\textbf{{{txt}}}"
    if r["timeouts"]:
        txt += rf"$^{{\dagger}}$"
    return txt


def latex_times(results, out_path=None, stat="mean", methods=None, gen_insts=None,
                instance_tags=None, w_types=None, n_values=None, nb_instances=None,
                decimals=2, resize=False, bold_fastest=True,
                caption="Running times (s) on {weights}, {instances}.",
                label="tab:times_{instances}_{w_type}"):
    df = load_results(results) if isinstance(results, (str, list, tuple)) else results
    if methods is not None:
        df = df[df["method"].isin(methods)]
    if gen_insts is not None:
        df = df[df["instance_tag"].map(lambda t: parse_instance_tag(t)["gen_inst"]).isin(gen_insts)]
    if instance_tags is not None:
        df = df[df["instance_tag"].isin(instance_tags)]
    if w_types is not None:
        df = df[df["w_type"].isin(w_types)]
    if n_values is not None:
        df = df[df["n"].isin(n_values)]
    if df.empty:
        raise ValueError("Aucun résultat ne correspond à la sélection")

    times = time_table(df, stat, nb_instances)
    sp = speedups(df)
    stat_word = "Median" if stat == "median" else "Average"

    blocks = ["% Requires \\usepackage{booktabs}" + (" and graphicx" if resize else "")]
    groups = sorted(times.groupby(["instance_tag", "w_type"], sort=False),
                    key=lambda kv: (family_order(kv[0][0]), str(kv[0][1])))
    for (tag, w_type), t in groups:
        variants = sorted({_variant_key(r) for _, r in t.iterrows()},
                          key=lambda v: (_method_order(v[0]), v[1] or 0, v[2] or 0))
        sp_methods = sorted(set(sp.loc[(sp["instance_tag"] == tag) & (sp["w_type"] == w_type),
                                       "method"]), key=_method_order)
        cols = [method_label(m, d if d is not None else np.nan, e if e is not None else np.nan)
                for m, d, e in variants]
        cols += ["Warm-start speed-up" if m == EXACT_METHOD else f"Warm-start speed-up ({method_label(m)})"
                 for m in sp_methods]

        lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
                 rf"\caption{{{caption.format(weights=weights_label(w_type), instances=instances_label(tag), w_type=_escape(str(w_type)))}}}",
                 rf"\label{{{label.format(instances=str(tag).replace('.', '-'), w_type=str(w_type).replace('.', '-'))}}}"]
        if resize:
            lines.append(r"\resizebox{\linewidth}{!}{%")
        lines += [r"\begin{tabular}{r" + "r" * len(cols) + "}", r"\toprule",
                  "$n$ & " + " & ".join(cols) + r" \\", r"\midrule"]
        for n, tn in t.groupby("n", sort=True):
            by_v = {_variant_key(r): r for _, r in tn.iterrows()}
            best = tn["time"].min() if bold_fastest else None
            cells = [_cell_time(by_v.get(v), decimals, best) for v in variants]
            for m in sp_methods:
                s = sp[(sp["instance_tag"] == tag) & (sp["w_type"] == w_type)
                       & (sp["n"] == n) & (sp["method"] == m)]
                cells.append("--" if s.empty or pd.isna(s["speedup"].iloc[0])
                             else rf"$\times${s['speedup'].iloc[0]:.2f}")
            lines.append(f"{int(n)} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}" + ("}" if resize else "")]
        notes = [f"{stat_word} running time over all instances, in seconds"
                 + (" (fastest in bold)" if bold_fastest else "") + "."]
        if t["timeouts"].any():
            notes.append(r"$^{\dagger}$: some instances reached the time limit; their time is "
                         r"counted as recorded.")
        if sp_methods:
            notes.append("Speed-up: total time without warm start divided by total time with "
                         "warm start, on the instances solved by both.")
        lines += [r"\par\smallskip", r"{\footnotesize\raggedright", r"\\".join(notes) + r"\par}",
                  r"\end{table}", ""]
        blocks.append("\n".join(lines))

    text = "\n".join(blocks)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tableaux LaTeX des temps d'exécution")
    p.add_argument("--results-dir", nargs="+", default=["../results/assignment"])
    p.add_argument("--out", default="../results/times.tex")
    p.add_argument("--stat", choices=["mean", "median"], default="mean")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--gen-inst", nargs="+", default=None)
    p.add_argument("--instance-tags", nargs="+", default=None)
    p.add_argument("--w-types", nargs="+", default=None)
    p.add_argument("--n", type=int, nargs="+", default=None)
    p.add_argument("--nb-instances", type=int, default=None)
    p.add_argument("--decimals", type=int, default=2)
    p.add_argument("--resize", action="store_true", help="adapter la largeur du tableau à la page")
    p.add_argument("--no-bold", action="store_true")
    a = p.parse_args()
    latex_times(a.results_dir, a.out, stat=a.stat, methods=a.methods, gen_insts=a.gen_inst,
                instance_tags=a.instance_tags, w_types=a.w_types, n_values=a.n,
                nb_instances=a.nb_instances, decimals=a.decimals, resize=a.resize,
                bold_fastest=not a.no_bold)
    print(f"Tableaux écrits dans {a.out}")
