"""
export_latex.py

LaTeX tables (in English) comparing the methods on running times and approximation ratios,
built from the same CSV files as export_results.py.

Ratio of a method on an instance = OWA value / optimum.
    - If the exact solver proved optimality on that instance, the true ratio is used.
    - Otherwise, if Gurobi hit its time limit, the guaranteed upper bound
      value / (Gurobi lower bound) is used and the cell is marked with a dagger.

Required LaTeX package: booktabs (and graphicx if resize=True).

Usage:
    from export_latex import latex_comparison_table
    tex = latex_comparison_table("../results/assignment", out_path="../results/tables.tex")

    python export_latex.py --results-dir ../results/assignment --out ../results/tables.tex
    python export_latex.py --layout long --metrics time ratio_mean solved
"""

import argparse
import os

import numpy as np
import pandas as pd

from export_results import (SIMPLE_GEN_INSTS, is_dirs, EXACT_METHODS, WARM_START_METHOD, add_exact_reference, family_order,
                            load_exact_results, load_results, parse_instance_tag, split_method)

MIN_SUM_METHOD = "min_sum"
MIN_LORENZ_METHODS = ("min_lorenz", "min_lorenz_v2")

METRICS = {
    "time": "Avg. time (s)",
    "time_median": "Med. time (s)",
    "time_max": "Max. time (s)",
    "ratio_mean": "Avg. ratio",
    "ratio_max": "Max. ratio",
    "ratio": "Avg. (max) ratio",      # one column "1.0004 (1.0017)" instead of two
    "solved": "Solved",
}
SHORT_HEADERS = {
    "time": "Time", "time_median": "Med.", "time_max": "Max", "ratio_mean": "Ratio",
    "ratio_max": "Max", "ratio": "Ratio", "solved": "Sol.",
}
LOWER_IS_BETTER = {"time", "time_median", "time_max", "ratio_mean", "ratio_max", "ratio"}
RATIO_METRICS = {"ratio_mean", "ratio_max", "ratio"}

DAGGER, DDAGGER = r"$^\dagger$", r"$^\ddagger$"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def _fmt_param(x):
    return f"{x:g}"


def method_label(method, delta=np.nan, eps=np.nan):
    """Readable (LaTeX) name of a method and its parameters."""
    if method == "exact":
        return "Exact (Gurobi)"
    if method == WARM_START_METHOD:
        return "Exact, warm start (Gurobi)"
    if method == MIN_SUM_METHOD:
        return "Min-sum (Hungarian)"
    base, alpha = split_method(method)
    if base in ("chen_appendixC", "chen_appendixC_loop"):
        # Une seule parenthèse " (" dans le libellé : _two_lines coupe dessus
        name = "Chen et al." + (", iterative" if base.endswith("_loop") else "")
        params = [rf"$\delta={_fmt_param(delta)}$", rf"$\varepsilon={_fmt_param(eps)}$"]
        if pd.notna(alpha) and alpha > 0:
            params.append(rf"$\alpha={_fmt_param(alpha)}$")
        return f"{name} ({', '.join(params)})"
    if method in ("min_lorenz", "min_lorenz_v2"):
        name = "Min-Lorenz" + (" v2" if method == "min_lorenz_v2" else "")
        if pd.notna(eps) and eps > 0:
            name += rf" ($\varepsilon={_fmt_param(eps)}$)"
        return name
    return _escape(str(method))


def weights_label(w_type):
    base = str(w_type).replace("_weights", "")
    if base.startswith("s_gini"):
        return f"S-Gini weights (parameter {base.split('_')[2]})"
    return {"linear": "linear weights", "sqrt": "square-root weights",
            "random": "random weights"}.get(base, _escape(base) + " weights")


def instances_label(tag):
    """Readable (LaTeX) name of a cost generation method and its parameters."""
    p = parse_instance_tag(tag)
    if p["gen_inst"] == "uniform":
        return "uniform costs"
    if p["gen_inst"] == "same":
        return "same costs"
    if p["gen_inst"] == "double_uniform":
        if pd.isna(p["coef"]):
            return "double-uniform costs"
        prob = "1/n" if p["coef"] == 1 else f"{p['coef']:g}/n"
        return rf"double-uniform costs (cheap cost with probability ${prob}$)"
    if p["gen_inst"] == "heterogene":
        return (rf"heterogeneous costs (factors ${p['factors'].replace('-', ', ')}$, "
                rf"proportions ${p['prop'].replace('-', ', ')}$)")
    if p["gen_inst"] == "norta":
        if pd.isna(p["norta_rho"]):
            return "correlated costs (NORTA)"
        marg = ("uniform marginals" if p["norta_alpha"] == 1
                else rf"Beta$({p['norta_alpha']:g}, {p['norta_alpha']:g})$ marginals")
        return (rf"correlated costs (NORTA, $\rho_{{\mathrm{{rows}}}} = {p['norta_rho']:g}$, "
                rf"$\rho_{{\mathrm{{cols}}}} = {p['norta_rho_col']:g}$, {marg})")
    if p["gen_inst"] == "2_aff":
        if pd.isna(p["k_heavy"]):
            return "two planted assignments"
        k = int(p["k_heavy"])
        return rf"two planted assignments (${k}$ heavy agent{'s' if k > 1 else ''})"
    return _escape(str(tag))


def _escape(text):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def _method_order(method):
    """Exact, puis Chen et al. (récursif, itératif, puis par alpha croissant), puis Min-Lorenz."""
    base, alpha = split_method(method)
    rank = {"exact": 0, WARM_START_METHOD: 0.25, MIN_SUM_METHOD: 0.5, "chen_appendixC": 1, "chen_appendixC_loop": 2,
            "min_lorenz": 3, "min_lorenz_v2": 4}.get(base, 9)
    return rank + (alpha / 1000 if pd.notna(alpha) else 0.0)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _stats(g, nb_instances=None):
    """Statistics of one method on one (weights, n) cell."""
    exact_ratio = g["ratio_to_exact"]
    bound = g["ratio_bound_high"]
    ratio = exact_ratio.where(exact_ratio.notna(), bound)
    return {
        "time": g["time_s"].mean(),
        "time_median": g["time_s"].median(),
        "time_max": g["time_s"].max(),
        "ratio_mean": ratio.mean() if ratio.notna().any() else np.nan,
        "ratio_max": ratio.max() if ratio.notna().any() else np.nan,
        "n_solved": int((g["status"] == "completed").sum()),
        "n_started": len(g),
        # Denominator: number of instances of the experiment (not only those started)
        "n_total": max(nb_instances, len(g)) if nb_instances else len(g),
        "ratio_from_bound": bool((exact_ratio.isna() & bound.notna()).any()),
        "ratio_partial": 0 < ratio.notna().sum() < len(g),
        "is_exact": g["method"].iloc[0] in EXACT_METHODS,
    }


def compute_comparison(df, methods=None, nb_instances=None):
    """
    One row per (w_type, n, method variant) with the statistics used in the tables.
    methods: optional list of method names to keep (e.g. ["exact", "min_lorenz"]).
    nb_instances: number of instances of the experiment (denominator of "Solved").
    """
    if methods is not None:
        df = df[df["method"].isin(methods)]
    rows = []
    for (tag, w_type, n, method, delta, eps), g in df.groupby(
            ["instance_tag", "w_type", "n", "method", "delta", "eps"], dropna=False, sort=True):
        row = {"instance_tag": tag, "w_type": w_type, "n": int(n), "method": method,
               "delta": delta, "eps": eps,
               "label": method_label(method, delta, eps)}
        row.update(_stats(g, nb_instances))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_order"] = out["method"].map(_method_order)
    return out.sort_values(["instance_tag", "w_type", "n", "_order", "delta", "eps"]).drop(columns="_order")


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _fmt_time(x, decimals):
    if pd.isna(x):
        return "--"
    if x >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    if x > 0 and x < 10 ** (-decimals):
        return f"$<{10 ** (-decimals):g}$"
    return f"{x:.{decimals}f}"


def _cell(stats, metric, time_decimals, ratio_decimals):
    """Returns (text, value used for 'best' comparison or None)."""
    if metric == "solved":
        return f"{stats['n_solved']}/{stats['n_total']}", None
    if metric in RATIO_METRICS:
        value = stats["ratio_mean" if metric == "ratio" else metric]
        if stats["is_exact"] or pd.isna(value):
            return "--", None
        text = f"{value:.{ratio_decimals}f}"
        if metric == "ratio":
            text += f" ({stats['ratio_max']:.{ratio_decimals}f})"
        if stats["ratio_from_bound"]:
            text += DAGGER
        if stats["ratio_partial"]:
            text += DDAGGER
        return text, value
    value = stats[metric]
    return _fmt_time(value, time_decimals), value


def _best_values(cells_by_variant, metric):
    values = [v for _, v in cells_by_variant if v is not None and pd.notna(v)]
    return min(values) if values and metric in LOWER_IS_BETTER else None


def _is_best(value, best, metric, time_decimals, ratio_decimals):
    """Compared on the values as displayed, so that ties after rounding are all in bold."""
    if best is None or value is None or pd.isna(value):
        return False
    d = ratio_decimals if metric in RATIO_METRICS else time_decimals
    return round(value, d) <= round(best, d)


def _bold(text):
    # The dagger marks stay outside \textbf
    for mark in (DAGGER + DDAGGER, DAGGER, DDAGGER):
        if text.endswith(mark):
            return rf"\textbf{{\boldmath {text[:-len(mark)]}}}{mark}"
    return rf"\textbf{{\boldmath {text}}}"   # \boldmath: also bolds the math parts (e.g. $<0.01$)


def _notes(comp, metrics, short_headers=False):
    notes = []
    if short_headers and any(m.startswith("time") for m in metrics):
        notes.append("Times in seconds" + (" (Med.: median)." if "time_median" in metrics else "."))
    if any(m in RATIO_METRICS for m in metrics):
        notes.append("Ratio: OWA value of the method divided by the optimal value (exact solver)"
                     + ("; average (maximum) over the instances." if "ratio" in metrics else "."))
        if comp["ratio_from_bound"].any():
            notes.append(DAGGER + " Upper bound on the ratio, computed with the lower bound "
                         "returned by Gurobi when it hit its time limit.")
        if comp["ratio_partial"].any():
            notes.append(DDAGGER + " Computed on the instances for which a reference value is available.")
    if any(m.startswith("time") for m in metrics) and (comp["n_solved"] < comp["n_started"]).any():
        notes.append("Times include the instances stopped at the time limit.")
    if (comp["n_started"] < comp["n_total"]).any():
        notes.append("Averages are computed over the instances that were started; instances "
                     "not started within the time budget are counted as unsolved.")
    if "solved" in metrics:
        notes.append(("Sol." if short_headers else "Solved") + ": instances completed within the time limit "
                     "(optimality proved for the exact solver).")
    return notes


def _header(metric, short):
    return SHORT_HEADERS[metric] if short else METRICS[metric]


def _two_lines(label):
    """'Chen et al. ($\\delta=0.1$, ...)' -> name and parameters on two lines (no extra package)."""
    if " (" not in label:
        return label
    name, params = label.split(" (", 1)
    return rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}{name}\\({params}\end{{tabular}}"


def _format_row_cells(cells, best, metrics, j, time_decimals, ratio_decimals, bold_best):
    out = []
    for m in metrics:
        text, value = cells[m][j]
        if bold_best and _is_best(value, best.get(m), m, time_decimals, ratio_decimals):
            if m == "ratio" and " (" in text:   # only the average in bold: narrower
                head, tail = text.split(" (", 1)
                text = _bold(head) + " (" + tail
            else:
                text = _bold(text)
        out.append(text)
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _table_wide(comp, metrics, time_decimals, ratio_decimals, bold_best,
                short_headers=False, two_line_names=True):
    """
    Rows: n. Column groups: methods, each with one column per metric.
    The exact method gets no ratio columns (its ratio is 1 by definition).
    """
    first = comp.drop_duplicates("label")
    variants = first["label"].tolist()
    exact_labels = set(first.loc[first["is_exact"], "label"])
    vmetrics = {v: [m for m in metrics if not (v in exact_labels and m in RATIO_METRICS)]
                for v in variants}
    variants = [v for v in variants if vmetrics[v]]

    spec = "r" + "".join("r" * len(vmetrics[v]) for v in variants)
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    header, rules, sub, col = [""], [], ["$n$"], 2
    for v in variants:
        k = len(vmetrics[v])
        name = _two_lines(v) if two_line_names else v
        header.append(rf"\multicolumn{{{k}}}{{c}}{{{name}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + k - 1}}}")
        sub += [_header(m, short_headers) for m in vmetrics[v]]
        col += k
    lines += [" & ".join(header) + r" \\", " ".join(rules), " & ".join(sub) + r" \\", r"\midrule"]

    for n, g in comp.groupby("n", sort=True):
        by_label = {r["label"]: r for _, r in g.iterrows()}
        cells = {m: [(_cell(by_label[v], m, time_decimals, ratio_decimals) if v in by_label
                      else ("--", None)) for v in variants] for m in metrics}
        best = {m: _best_values(cells[m], m) for m in metrics} if bold_best else {}
        row = [str(n)]
        for j, v in enumerate(variants):
            row += _format_row_cells(cells, best, vmetrics[v], j, time_decimals, ratio_decimals, bold_best)
        lines.append(" & ".join(row) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines, _notes(comp, metrics, short_headers)


def _table_long(comp, metrics, time_decimals, ratio_decimals, bold_best,
                short_headers=False, two_line_names=False):
    """Rows: (n, method). Columns: metrics. Better when there are many methods."""
    lines = [rf"\begin{{tabular}}{{rl{'r' * len(metrics)}}}", r"\toprule",
             " & ".join(["$n$", "Method"] + [_header(m, short_headers) for m in metrics]) + r" \\", r"\midrule"]

    groups = list(comp.groupby("n", sort=True))
    for idx, (n, g) in enumerate(groups):
        cells = {m: [_cell(r, m, time_decimals, ratio_decimals) for _, r in g.iterrows()] for m in metrics}
        best = {m: _best_values(cells[m], m) for m in metrics} if bold_best else {}
        for j, (_, r) in enumerate(g.iterrows()):
            row = [str(n) if j == 0 else "", r["label"]]
            row += _format_row_cells(cells, best, metrics, j, time_decimals, ratio_decimals, bold_best)
            lines.append(" & ".join(row) + r" \\")
        if idx < len(groups) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines, _notes(comp, metrics, short_headers)


def latex_comparison_table(results, out_path=None, layout="wide",
                           metrics=("time", "ratio_mean", "ratio_max", "solved"),
                           methods=None, w_types=None, n_values=None, instance_tags=None,
                           gen_insts=None, exact=None,
                           nb_instances=30,
                           time_decimals=2, ratio_decimals=4, bold_best=True, resize=False,
                           font_size="small", tabcolsep=None, short_headers=False,
                           two_line_names=True, landscape=False,
                           caption="Comparison of the methods on {weights}.",
                           label="tab:comparison_{instances}_{w_type}"):
    """
    Build one LaTeX table per weight type comparing the methods.

    results     results directory (str) or DataFrame returned by export_results.load_results
    out_path    if given, the LaTeX code is also written to this file
    layout      "wide": one row per n, one column group per method
                "long": one row per (n, method), one column per metric
    metrics     among: time, time_median, time_max, ratio_mean, ratio_max, solved
    nb_instances    number of instances per configuration, used as denominator of "Solved"
                (None: number of instances found in the results)
    methods     method names to keep, e.g. ["exact", "chen_appendixC", "chen_appendixC_alpha0.5",
                "chen_appendixC_loop", "min_lorenz"] (default: all)
    w_types     weight types to keep (default: all); n_values: values of n to keep (default: all)
    instance_tags   instance families to keep, e.g. ["uniform", "double_uniform_coef1"] (default: all)
    exact       exact reference (load_exact_results(...) or a results directory) used for the
                ratios; default: the exact results found in `results`
    gen_insts   cost generation methods to keep, whatever their parameters, e.g.
                ["uniform", "heterogene"] (default: all)
    bold_best   bold the best (smallest) time and ratio of each n
    resize      wrap the tabular in \\resizebox{\\textwidth}{!}{...} (needs graphicx)
    font_size   LaTeX size command without backslash: "small", "footnotesize", "scriptsize"...
    tabcolsep   space between columns, e.g. "3pt" (LaTeX default: 6pt)
    short_headers   short column headers (Time, Ratio, Max, Sol.), units given in a note
    two_line_names  (wide layout) method name and parameters on two lines in the header
    landscape   use sidewaystable (needs \\usepackage{rotating}): table rotated on its page
    caption, label  may use {weights} (readable weight name), {w_type}, {instances} (instance
                family) and {instances_label} (readable family name). One table per
                (cost generation method with its parameters, weight type), in the order
                uniform, double-uniform, heterogeneous; when the caption does not use
                {instances...}, the generation method is appended to it.

    Returns the LaTeX code (str).
    """
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; available: {list(METRICS)}")
    if layout not in ("wide", "long"):
        raise ValueError("layout must be 'wide' or 'long'")

    if is_dirs(results):
        df = load_results(results, exact=exact)
    else:
        df = results if exact is None else add_exact_reference(results, exact)
    if w_types is not None:
        df = df[df["w_type"].isin(w_types)]
    if n_values is not None:
        df = df[df["n"].isin(n_values)]
    if instance_tags is not None:
        df = df[df["instance_tag"].isin(instance_tags)]
    if gen_insts is not None:
        df = df[df["instance_tag"].map(lambda t: parse_instance_tag(t)["gen_inst"]).isin(gen_insts)]
    comp = compute_comparison(df, methods, nb_instances)
    if comp.empty:
        raise ValueError("No results match the selection")

    build = _table_wide if layout == "wide" else _table_long
    blocks = []
    groups = sorted(comp.groupby(["instance_tag", "w_type"], sort=False),
                    key=lambda kv: (family_order(kv[0][0]), str(kv[0][1])))
    for (tag, w_type), c in groups:
        safe_w = str(w_type).replace(".", "-")
        safe_tag = str(tag).replace(".", "-").replace("/", "-")
        tabular, notes = build(c, list(metrics), time_decimals, ratio_decimals, bold_best,
                               short_headers=short_headers, two_line_names=two_line_names)
        if resize:
            tabular = [r"\resizebox{\textwidth}{!}{%"] + tabular + ["}"]
        if notes:  # below the table, over the full text width
            tabular += [r"\par\smallskip", r"{\footnotesize\raggedright"] \
                + [note + r"\\" for note in notes[:-1]] + [notes[-1] + r"\par}"]
        fmt = dict(weights=weights_label(w_type), w_type=_escape(str(w_type)),
                   instances=_escape(str(tag)), instances_label=instances_label(tag))
        caption_text = caption.format(**fmt)
        if "{instances" not in caption:
            caption_text = caption_text.rstrip(".") + f", {instances_label(tag)}."
        blocks.append("\n".join(
            [r"\begin{sidewaystable}" if landscape else r"\begin{table}[htbp]", r"\centering",
             "\\" + font_size]
            + ([rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else [])
            + [
             rf"\caption{{{caption_text}}}",   # above the table, as usual for tables
             rf"\label{{{label.format(weights=w_type, w_type=safe_w, instances=safe_tag, instances_label=safe_tag)}}}"]
            + tabular
            + [r"\end{sidewaystable}" if landscape else r"\end{table}"]))

    packages = ["booktabs"] + (["graphicx"] if resize else []) + (["rotating"] if landscape else [])
    tex = "% Requires " + ", ".join(rf"\usepackage{{{p}}}" for p in packages) + "\n\n" + "\n\n".join(blocks) + "\n"
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(tex)
    return tex


# ---------------------------------------------------------------------------
# Min-sum baseline vs Min-Lorenz vs exact
# ---------------------------------------------------------------------------

def _parse_tag(tag):
    """Instance family -> keyword arguments of instance_generator.generate_instances_by_type."""
    tag = str(tag)
    if tag == "uniform":
        return {"gen_inst": "uniform"}
    if tag.startswith("double_uniform_coef"):
        return {"gen_inst": "double_uniform", "coef": float(tag[len("double_uniform_coef"):])}
    if tag.startswith("heterogene_f"):
        f, _, p = tag[len("heterogene_f"):].partition("_p")
        return {"gen_inst": "heterogene", "factors": [float(x) for x in f.split("-")],
                "prop": [float(x) for x in p.split("-")]}
    if tag.startswith("2_aff_k"):
        return {"gen_inst": "2_aff", "k": int(tag[len("2_aff_k"):])}
    p = parse_instance_tag(tag)
    if p["gen_inst"] == "norta" and pd.notna(p["norta_rho"]):
        return {"gen_inst": "norta", "rho": p["norta_rho"], "rho_col": p["norta_rho_col"],
                "norta_alpha": p["norta_alpha"]}
    if tag in SIMPLE_GEN_INSTS:
        return {"gen_inst": tag}
    raise ValueError(f"unknown instance family: {tag}")


def min_sum_rows(df):
    """
    One "min_sum" row per instance that has a result in df: Hungarian algorithm on the raw
    costs, OWA value of that assignment, and its running time.

    Values written by ordered_opt.py (columns min_sum_owa, min_sum_time_s) are used when
    present; the other instances are regenerated with instance_generator (same seed, same
    family) and solved here.
    """
    import time
    from scipy.optimize import linear_sum_assignment

    keys = ["instance_tag", "w_type", "n", "seed", "instance"]
    wanted = df.dropna(subset=["n", "instance"]).drop_duplicates(subset=keys)[keys].copy()
    wanted["seed"] = wanted["seed"].fillna(0)
    rows = []

    # 1. Values already written by ordered_opt.py
    if {"min_sum_owa", "min_sum_time_s"} <= set(df.columns):
        written = df[df["min_sum_owa"].notna()].drop_duplicates(subset=keys, keep="last")
        for _, r in written.iterrows():
            rows.append({**{k: r[k] for k in keys}, "best_value": r["min_sum_owa"],
                         "time_s": r["min_sum_time_s"]})
    done = {tuple(r[k] for k in keys) for r in rows}

    # 2. The others: regenerate the instances and solve them
    todo = wanted[[tuple(r) not in done for r in wanted[keys].itertuples(index=False)]]
    if not todo.empty:
        from instance_generator import generate_instances_by_type
        print(f"min-sum: {len(todo)} instance(s) without a min_sum file, solved here "
              f"(run min_lorenz.py --method min_sum to avoid this)", flush=True)
        for (tag, w_type, n, seed), g in todo.groupby(["instance_tag", "w_type", "n", "seed"]):
            ids = sorted(int(i) for i in g["instance"])
            print(f"  {tag} {w_type} n={int(n)}: {len(ids)} instance(s)...", end=" ", flush=True)
            t_group = time.perf_counter()
            try:
                instances = generate_instances_by_type(n=int(n), nb_instances=max(ids) + 1,
                                                       w_type=w_type, seed=int(seed), **_parse_tag(tag))
            except ValueError as err:   # famille que cet instance_generator.py ne sait pas générer
                print(f"skipped ({err}); run min_lorenz.py --method min_sum for this family", flush=True)
                continue
            for i in ids:
                C, W = instances[i]["cost_matrix"], instances[i]["W"]
                t0 = time.perf_counter()
                r_ind, c_ind = linear_sum_assignment(C)
                elapsed = time.perf_counter() - t0
                value = float(np.dot(np.sort(C[r_ind, c_ind])[::-1], W))
                rows.append({"instance_tag": tag, "w_type": w_type, "n": n, "seed": seed,
                             "instance": i, "best_value": value, "time_s": elapsed})
            print(f"{time.perf_counter() - t_group:.1f}s", flush=True)

    out = pd.DataFrame(rows, columns=keys + ["best_value", "time_s"])
    out["method"] = MIN_SUM_METHOD
    out["status"] = "completed"
    out["delta"] = np.nan
    out["eps"] = np.nan
    return out


def latex_min_lorenz_table(results, out_path=None, min_lorenz_methods=MIN_LORENZ_METHODS,
                           min_lorenz_eps=None, include_exact=True, exact=None, **kwargs):
    """
    One LaTeX table per instance family (and weight type) comparing only
    the exact solver, the min-sum baseline (Hungarian on the raw costs) and Min-Lorenz.

    results             results directory (str) or DataFrame returned by load_results
    min_lorenz_methods  Min-Lorenz variants to keep (default: min_lorenz and min_lorenz_v2)
    min_lorenz_eps      values of eps to keep for Min-Lorenz (default: all)
    include_exact       keep the exact solver column(s)
    exact               exact reference (load_exact_results(...) or a results directory) used
                        for the ratios; default: the exact results found in `results`
    kwargs              passed to latex_comparison_table (layout, metrics, w_types, n_values,
                        instance_tags, gen_insts, nb_instances, caption, label...)
    """
    if is_dirs(results):
        print(f"Reading results in {results}...", flush=True)
        if is_dirs(exact):
            exact = load_exact_results(exact)
        df = load_results(results, exact=exact)
        print(f"{len(df)} row(s) read", flush=True)
    else:
        df = results
    keep = df["method"].isin(list(min_lorenz_methods))
    if min_lorenz_eps is not None:
        keep &= np.isclose(df["eps"].astype(float).values[:, None],
                           np.asarray(min_lorenz_eps, dtype=float)[None, :]).any(axis=1)
    lorenz = df[keep]
    if lorenz.empty:
        raise ValueError("No Min-Lorenz results match the selection")
    exact_rows = df[df["method"].isin(EXACT_METHODS)] if include_exact else df.iloc[0:0]

    # Min-sum: rows written by min_lorenz.py --method min_sum, and for the instances
    # solved by Min-Lorenz or the exact solver that have none, computed here
    keys = ["instance_tag", "w_type", "n", "seed", "instance"]
    ms_file = df[df["method"] == MIN_SUM_METHOD]
    base = pd.concat([lorenz, exact_rows], ignore_index=True)
    if not ms_file.empty:
        have = set(ms_file[keys].fillna({"seed": 0}).itertuples(index=False, name=None))
        missing = [t not in have for t in base[keys].fillna({"seed": 0}).itertuples(index=False, name=None)]
        base = base[missing]
    ms = min_sum_rows(base) if not base.empty else ms_file.iloc[0:0]
    sel = pd.concat([part for part in (exact_rows, lorenz, ms_file, ms) if not part.empty],
                    ignore_index=True)
    if exact is None:   # reference built from the exact rows of the results
        exact = load_exact_results(df, verbose=False)
    sel = add_exact_reference(sel, exact)   # ratio of min_sum to the exact optimum

    kwargs.setdefault("caption", "Exact solver, min-sum and Min-Lorenz on {weights}.")
    kwargs.setdefault("label", "tab:minlorenz_{instances}_{w_type}")
    return latex_comparison_table(sel, out_path=out_path, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LaTeX tables comparing the methods")
    parser.add_argument("--results-dir", nargs="+", default=["../results/assignment"],
                        help="one or several results directories, read recursively")
    parser.add_argument("--out", default="../results/latex/comparison.tex")
    parser.add_argument("--layout", choices=["wide", "long"], default="wide")
    parser.add_argument("--metrics", nargs="+", default=["time", "ratio_mean", "ratio_max", "solved"],
                        choices=list(METRICS))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--w-types", nargs="+", default=None)
    parser.add_argument("--instance-tags", nargs="+", default=None,
                        help="instance families to keep (sub-folder names, e.g. uniform heterogene_f1-2-4_p0.8-0.15-0.05)")
    parser.add_argument("--gen-inst", nargs="+", default=None,
                        choices=["uniform", "norta", "heterogene", "2_aff", "same", "double_uniform"],
                        help="cost generation methods to keep, whatever their parameters")
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--nb-instances", type=int, default=30,
                        help="instances per configuration (denominator of 'Solved'); 0: those found")
    parser.add_argument("--time-decimals", type=int, default=2)
    parser.add_argument("--ratio-decimals", type=int, default=4)
    parser.add_argument("--no-bold", action="store_true")
    parser.add_argument("--resize", action="store_true")
    parser.add_argument("--font-size", default="small",
                        help="small, footnotesize, scriptsize, tiny...")
    parser.add_argument("--tabcolsep", default=None, help="space between columns, e.g. 3pt")
    parser.add_argument("--short-headers", action="store_true")
    parser.add_argument("--one-line-names", action="store_true",
                        help="method names on one line in the wide layout")
    parser.add_argument("--landscape", action="store_true", help="sidewaystable (package rotating)")
    parser.add_argument("--exact-dir", nargs="+", default=None,
                        help="directory of the exact results, if they are not in --results-dir")
    parser.add_argument("--min-lorenz-table", action="store_true",
                        help="one table per instance family with exact, min-sum and Min-Lorenz only")
    parser.add_argument("--min-lorenz-eps", type=float, nargs="+", default=None,
                        help="with --min-lorenz-table: values of eps to keep for Min-Lorenz")
    args = parser.parse_args()
    exact_ref = load_exact_results(args.exact_dir) if args.exact_dir else None

    if args.min_lorenz_table:
        latex_min_lorenz_table(args.results_dir, out_path=args.out,
                               min_lorenz_methods=args.methods or MIN_LORENZ_METHODS,
                               min_lorenz_eps=args.min_lorenz_eps, exact=exact_ref,
                               layout=args.layout, metrics=args.metrics, w_types=args.w_types,
                               instance_tags=args.instance_tags, gen_insts=args.gen_inst,
                               n_values=args.n,
                               nb_instances=args.nb_instances or None,
                               time_decimals=args.time_decimals, ratio_decimals=args.ratio_decimals,
                               bold_best=not args.no_bold, resize=args.resize,
                               font_size=args.font_size, tabcolsep=args.tabcolsep,
                               short_headers=args.short_headers,
                               two_line_names=not args.one_line_names, landscape=args.landscape)
        print(f"LaTeX tables written to {args.out}")
        raise SystemExit

    latex_comparison_table(args.results_dir, out_path=args.out, layout=args.layout,
                           metrics=args.metrics, methods=args.methods, w_types=args.w_types, instance_tags=args.instance_tags,
                           gen_insts=args.gen_inst, exact=exact_ref,
                           n_values=args.n, nb_instances=args.nb_instances or None,
                           time_decimals=args.time_decimals,
                           ratio_decimals=args.ratio_decimals, bold_best=not args.no_bold,
                           resize=args.resize, font_size=args.font_size, tabcolsep=args.tabcolsep,
                           short_headers=args.short_headers,
                           two_line_names=not args.one_line_names, landscape=args.landscape)
    print(f"LaTeX tables written to {args.out}")
