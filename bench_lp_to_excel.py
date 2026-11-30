"""
bench_lp_to_excel.py : rassemble les résultats de bench_lp.py dans un classeur Excel.

Lit tous les fichiers bench_lp*.csv du dossier (écrits avec --out-csv) et, pour les anciens
jobs, les journaux bench_lp*.txt (lignes "v2 uniform  n=200 inst 0: ... | scipy ... s | ...").
Une même instance présente dans plusieurs fichiers n'est comptée qu'une fois.

Onglets :
    Résumé   une ligne par (variante, famille, n) : temps moyen de chaque solveur,
             rapport au temps de scipy, nombre moyen de seuils et de pivots par seuil,
             instances où l'OWA diffère de scipy ou une solution n'est pas entière
    Détail   une ligne par instance : temps de chaque solveur côte à côte
    Brut     une ligne par (instance, solveur), telle que lue

Usage :
    python bench_lp_to_excel.py ../results/bench_lp
    python bench_lp_to_excel.py ../results/bench_lp --out ../results/bench_lp/bench_lp.xlsx
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

KEYS = ["variant", "family", "w_type", "n", "instance"]

LINE_RE = re.compile(r"^(?P<variant>v[12])\s+(?P<family>\S+)\s+n=(?P<n>\d+)\s+inst\s+(?P<instance>\d+):"
                     r"\s+(?P<thresholds>\d+)\s+seuils\s+\|\s+scipy\s+(?P<scipy>[\d.]+)\s+s(?P<rest>.*)$")
SOLVER_RE = re.compile(r"\|\s*(?P<name>[^:|]+?):\s+(?P<time>[\d.]+)\s+s\s+\(\s*(?P<piv>[\d.]+)\s+pivots/seuil"
                       r"(?P<flags>[^)]*)\)")


def read_txt(path):
    """Relit un journal texte de bench_lp.py (anciens jobs, sans --out-csv)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            base = {"variant": m["variant"], "family": m["family"], "w_type": "linear_weights",
                    "n": int(m["n"]), "instance": int(m["instance"])}
            rows.append({**base, "solver": "scipy", "time_s": float(m["scipy"]),
                         "thresholds": int(m["thresholds"]), "pivots_per_threshold": np.nan,
                         "same_owa_as_scipy": True, "non_integer_solves": 0})
            for s in SOLVER_RE.finditer(m["rest"]):
                name = s["name"].strip()
                ni = re.search(r"(\d+) non entières", s["flags"])
                rows.append({**base,
                             "solver": name if name.startswith("Gurobi") else f"gurobi {name}",
                             "time_s": float(s["time"]), "thresholds": np.nan,
                             "pivots_per_threshold": float(s["piv"]),
                             "same_owa_as_scipy": "OWA différente" not in s["flags"],
                             "non_integer_solves": int(ni[1]) if ni else 0})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["source"] = os.path.basename(path)
    return df


def load(folder):
    csvs = sorted(glob.glob(os.path.join(folder, "**", "bench_lp*.csv"), recursive=True))
    txts = sorted(glob.glob(os.path.join(folder, "**", "bench_lp*.txt"), recursive=True))
    frames = []
    for f in csvs:
        d = pd.read_csv(f)
        d["source"] = os.path.basename(f)
        frames.append(d)
    for f in txts:
        frames.append(read_txt(f))
    frames = [d for d in frames if not d.empty]
    if not frames:
        raise FileNotFoundError(f"Aucun résultat bench_lp*.csv ou bench_lp*.txt dans {folder}")
    df = pd.concat(frames, ignore_index=True)
    df["solver"] = df["solver"].str.replace(r"^Gurobi\b", "gurobi", regex=True)
    # Une instance lue à la fois dans un CSV et dans son journal .txt : on garde le CSV
    df["_csv"] = df["source"].str.endswith(".csv")
    df = (df.sort_values("_csv")
            .drop_duplicates(subset=KEYS + ["solver"], keep="last")
            .drop(columns="_csv"))
    print(f"{len(csvs)} fichier(s) CSV et {len(txts)} journal(aux) .txt lus : "
          f"{df[KEYS].drop_duplicates().shape[0]} instance(s)")
    return df.sort_values(KEYS + ["solver"]).reset_index(drop=True)


def solver_order(name):
    return {"scipy": 0, "gurobi warm": 1, "gurobi sans warm": 2}.get(name, 3), name


def summarize(df):
    solvers = sorted(df["solver"].unique(), key=solver_order)
    rows = []
    for (variant, family, w_type, n), g in df.groupby(["variant", "family", "w_type", "n"], sort=True):
        row = {"Variante": variant, "Famille": family, "Poids": w_type, "n": n,
               "Nb instances": g["instance"].nunique()}
        sc = g[g["solver"] == "scipy"]
        row["Seuils moy."] = sc["thresholds"].mean() if len(sc) else np.nan
        t_scipy = sc["time_s"].mean() if len(sc) else np.nan
        for s in solvers:
            gs = g[g["solver"] == s]
            t = gs["time_s"].mean() if len(gs) else np.nan
            row[f"Temps moy. (s) {s}"] = t
            if s != "scipy":
                row[f"{s} / scipy"] = t / t_scipy if t_scipy and t_scipy > 0 else np.nan
                row[f"Pivots/seuil {s}"] = gs["pivots_per_threshold"].mean() if len(gs) else np.nan
        row["Instances avec OWA différente"] = int((~g["same_owa_as_scipy"].astype(bool)).sum())
        row["Résolutions non entières"] = int(g["non_integer_solves"].fillna(0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def detail(df):
    wide = df.pivot_table(index=KEYS, columns="solver", values="time_s", aggfunc="first")
    wide = wide[sorted(wide.columns, key=solver_order)]
    wide.columns = [f"Temps (s) {c}" for c in wide.columns]
    thr = df[df["solver"] == "scipy"].set_index(KEYS)["thresholds"].rename("Seuils")
    return wide.join(thr).reset_index()


def write_excel(sheets, path):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="DDE6F0")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for j, col in enumerate(d.columns, start=1):
                width = max(len(str(col)) * 0.6, d[col].astype(str).str.len().max() if len(d) else 0, 8)
                ws.column_dimensions[get_column_letter(j)].width = min(width + 2, 28)
                fmt = None
                if col.startswith("Temps"):
                    fmt = "0.000"
                elif "/ scipy" in col or col.startswith(("Pivots", "Seuils moy")):
                    fmt = "0.0"
                if fmt:
                    for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        row[0].number_format = fmt
            ws.row_dimensions[1].height = 45


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Classeur Excel des résultats de bench_lp.py")
    p.add_argument("folder", nargs="?", default="../results/bench_lp")
    p.add_argument("--out", default=None, help="défaut : <folder>/bench_lp.xlsx")
    a = p.parse_args()
    df = load(a.folder)
    out = a.out or os.path.join(a.folder, "bench_lp.xlsx")
    write_excel({"Résumé": summarize(df), "Détail": detail(df), "Brut": df}, out)
    print(f"Classeur écrit : {out}")
