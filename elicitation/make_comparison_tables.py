"""
make_comparison_tables.py

Builds LaTeX comparison tables -- execution time, ratio to exact, number
of solutions |X|, number of elicitation questions -- for the three variants
(no_filter, k_sum_no_del, k_sum_del), one row per n.

VERSION : adaptée aux trois variantes et structure simplifiée.

IMPORTANT : Les temps des variantes k_sum incluent DÉJÀ le temps de filtrage k-sum.
  - t_no_filter = temps d'élicitation seul
  - t_k_sum_no_del = temps d'élicitation + temps de filtrage k-sum
  - t_k_sum_del = temps d'élicitation + temps de filtrage k-sum

SOURCE: one of two, mutually exclusive:
  - positional `input`: an ALREADY-MERGED parquet (e.g.
    elicitation_merged.parquet, produced by merge_results_elicitation.py).
  - --raw-dir: a directory of INDIVIDUAL raw per-run parquet files (one
    per (n, w_type)), before any merge step.

OUTPUT: 4 LaTeX tables per w_type:
  1. Execution times (exact vs. the three variants; k-sum times include filtering)
  2. Ratios to exact (one column per variant, only rows with n_exact >= nb_instances)
  3. Number of solutions (raw -> final for each variant)
  4. Number of elicitation questions (one column per variant)

Usage:
    python3 make_comparison_tables.py elicitation_merged.parquet \
        --output tables_elicitation.tex --nb-instances 30
    
    python3 make_comparison_tables.py --raw-dir ../../results/elicitation/raw/ \
        --output tables_elicitation.tex --nb-instances 30
"""

import argparse
import glob
import os
import sys
import argparse

import numpy as np
import pandas as pd

KEY_COLS = ["w_type", "n", "seed", "instance"]


def load_raw_dir(raw_dir: str) -> pd.DataFrame:
    """Charge et concatene TOUS les parquets bruts d'un dossier."""
    paths = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))
    if not paths:
        print(f"[ERROR] aucun .parquet trouve dans {raw_dir}", file=sys.stderr)
        sys.exit(1)

    dfs = []
    for p in paths:
        try:
            d = pd.read_parquet(p)
        except Exception as e:
            print(f"[ignore] impossible de lire {p} : {e}", file=sys.stderr)
            continue
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)
    key_cols = [c for c in KEY_COLS if c in df.columns]
    n_before = len(df)
    df = df.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    if len(df) < n_before:
        print(f"[info] {n_before - len(df)} doublon(s) ({', '.join(key_cols)}) "
              f"retires sur {len(paths)} fichier(s) charges depuis {raw_dir}")
    else:
        print(f"[info] {len(df)} lignes chargees depuis {len(paths)} fichier(s) dans {raw_dir}")
    return df


def aggregate_for_w_type(df, w_type, variant_limit=None, setup_limit=None):
    """
    Agrège les résultats pour une w_type : moyenne par n.
    Nouvelle structure avec les trois variantes comme colonnes.
    """
    sub = df[df['w_type'] == w_type].copy()
    for c in ('setup_time', 'minsum_time', 'ksum_filter_time'):
        if c not in sub.columns:
            sub[c] = np.nan

    # Temps d'elicitation PUR par variante : les temps k_sum stockes incluent le filtrage k-sums,
    # on le retire avec ksum_filter_time (NaN pour les anciennes lignes -> indisponible).
    sub['elic_no_filter'] = sub['min_sum_no_filter_time']
    sub['elic_k_sum_no_del'] = sub['min_sum_k_sum_no_del_time'] - sub['ksum_filter_time']
    sub['elic_k_sum_del'] = sub['min_sum_k_sum_del_time'] - sub['ksum_filter_time']
    
    # Créer les agrégations
    agg = sub.groupby(['n']).agg({
        'instance': 'count',
        # Exact
        'exact_time': 'mean',
        'exact_value': lambda s: s.notna().sum(),
        # no_filter variant
        'min_sum_no_filter_time': 'mean',
        'min_sum_no_filter_nb_q': 'mean',
        'min_sum_no_filter_value': 'mean',
        'min_sum_no_filter_ratio': 'mean',
        'min_sum_no_filter_nb_sols_final': 'mean',
        # k_sum_no_del variant
        'min_sum_k_sum_no_del_time': 'mean',
        'min_sum_k_sum_no_del_nb_q': 'mean',
        'min_sum_k_sum_no_del_value': 'mean',
        'min_sum_k_sum_no_del_ratio': 'mean',
        'min_sum_k_sum_no_del_nb_sols_final': 'mean',
        # k_sum_del variant
        'min_sum_k_sum_del_time': 'mean',
        'min_sum_k_sum_del_nb_q': 'mean',
        'min_sum_k_sum_del_value': 'mean',
        'min_sum_k_sum_del_ratio': 'mean',
        'min_sum_k_sum_del_nb_sols_final': 'mean',
        # Communes
        'nb_sols_raw': 'mean',
        'setup_time': 'mean',
        'minsum_time': 'mean',
        'ksum_filter_time': 'mean',
        'elic_no_filter': 'mean',
        'elic_k_sum_no_del': 'mean',
        'elic_k_sum_del': 'mean',
    }).reset_index()
    
    agg = agg.rename(columns={
        'instance': 'instances',
        'exact_value': 'n_exact'
    })

    # Nombre d'instances reellement calculees par variante (les autres sont NaN : budget atteint)
    for v in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
        counts = sub.groupby('n')[f'min_sum_{v}_time'].count()
        agg[f'n_{v}'] = agg['n'].map(counts).fillna(0).astype(int)

        # Limite depassee : temps MOYEN de la variante pour ce n (sur les instances calculees) > limite
        if variant_limit is None:
            agg[f'exceeded_{v}'] = False
        else:
            agg[f'exceeded_{v}'] = (agg[f'min_sum_{v}_time'] > variant_limit)

    # Setup (calcul des solutions min-sum) : instances calculees + limite depassee
    counts = sub.groupby('n')['setup_time'].count()
    agg['n_setup'] = agg['n'].map(counts).fillna(0).astype(int)
    agg['exceeded_setup'] = False if setup_limit is None else (agg['setup_time'] > setup_limit)

    # Colonnes "split" (solutions min-sum / filtrage k-sums / elicitation pure)
    for key, col in (('minsum', 'minsum_time'), ('ksumfilter', 'ksum_filter_time')):
        counts = sub.groupby('n')[col].count()
        agg[f'n_{key}'] = agg['n'].map(counts).fillna(0).astype(int)
        agg[f'exceeded_{key}'] = False if setup_limit is None else (agg[col] > setup_limit)
    for v in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
        counts = sub.groupby('n')[f'elic_{v}'].count()
        agg[f'n_elic_{v}'] = agg['n'].map(counts).fillna(0).astype(int)

    return agg



def fmt_int(v):
    """Entier arrondi, ou '--' si NaN."""
    if v is None or pd.isna(v):
        return "--"
    return str(int(round(v)))


PARTIAL_MARK = r"$^{\dagger}$"


def fmt(v, precision=4):
    """Formate une valeur pour LaTeX."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if precision == 0:
        return f"{int(v)}"
    return f"{v:.{precision}f}"


def tex_escape(text: str) -> str:
    """Echappe les underscores etc. pour le texte LaTeX (ex: linear_weights)."""
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def wrap_table(tabular: str, caption: str, label: str, nb_instances: int) -> str:
    """Enveloppe un tabular dans un environnement table avec titre (caption) et label."""
    lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", tabular]
    notes = []
    if PARTIAL_MARK in tabular:
        notes.append(PARTIAL_MARK + rf" moyenne calcul\'ee sur moins de {nb_instances} instances.")
    if "--" in tabular:
        notes.append(r"-- : temps moyen sup\'erieur \`a la limite (ou r\'esultat non disponible).")
    if notes:
        lines.append(r"\par\smallskip{\footnotesize " + " ".join(notes) + "}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def build_latex_tables_for_w_type(agg_w: pd.DataFrame, w_type: str, nb_instances: int) -> dict:
    """
    Construit 4 tableaux LaTeX pour une w_type donnée.
    
    Returns:
    --------
    dict with keys 'time', 'ratio', 'solutions', 'questions', each containing
    a LaTeX table as a multi-line string.
    """
    
    variants = ['no_filter', 'k_sum_no_del', 'k_sum_del']
    variant_labels = {
        'no_filter': 'sans filtre',
        'k_sum_no_del': 'k-sums (brut)',
        'k_sum_del': 'k-sums (suppr.)',
    }
    
    INCOMPLETE_MARK = r"$^{\ddagger}$"
    
    # ===== TABLE 1 : TIMES =====
    # Layout "split" (nouvelles donnees) : min-sum | filtre k-sums | elicitation pure x3.
    # Layout classique (anciennes donnees, pas de minsum_time) : Solutions (= setup_time) | elicitation x3
    # dont les variantes k-sums incluent le filtrage.
    split = bool(agg_w['n_minsum'].sum() > 0)
    lines_time = []
    if split:
        lines_time.append(r"\begin{tabular}{l|rr|" + "r" * len(variants) + "}")
        lines_time.append(r"$n$ & \multicolumn{2}{c|}{Solutions} & \multicolumn{" + str(len(variants)) + r"}{c}{\'Elicitation} \\")
        lines_time.append(r"\cline{2-" + str(3 + len(variants)) + "}")
        lines_time.append(r" & min-sum & filtre $k$-sums & " + " & ".join(variant_labels[v] for v in variants) + r" \\")
    else:
        lines_time.append(r"\begin{tabular}{l|r|" + "r" * len(variants) + "}")
        lines_time.append(r"$n$ & Solutions & \multicolumn{" + str(len(variants)) + r"}{c}{\'Elicitation} \\")
        lines_time.append(r"\cline{3-" + str(2 + len(variants)) + "}")
        lines_time.append(r" & min-sum & " + " & ".join(variant_labels[v] for v in variants) + r" \\")
    lines_time.append(r"\hline")

    def cell(value, count, exceeded=False):
        """'--' si limite depassee ou indisponible ; dagger si calcule sur moins de nb_instances instances."""
        if exceeded or count == 0:
            return "--"
        part = PARTIAL_MARK if count < nb_instances else ""
        return fmt(value) + part

    for _, row in agg_w.iterrows():
        n = int(row['n'])
        cells = [f"${n}$"]
        if split:
            cells.append(cell(row['minsum_time'], row['n_minsum'], row['exceeded_minsum']))
            cells.append(cell(row['ksum_filter_time'], row['n_ksumfilter'], row['exceeded_ksumfilter']))
            for v in variants:
                # "--" si la limite est depassee (temps stocke, filtrage inclus) ou si l'elicitation pure est indisponible
                cells.append(cell(row[f'elic_{v}'], row[f'n_elic_{v}'], row[f'exceeded_{v}']))
        else:
            cells.append(cell(row['setup_time'], row['n_setup'], row['exceeded_setup']))
            for v in variants:
                cells.append(cell(row[f'min_sum_{v}_time'], row[f'n_{v}'], row[f'exceeded_{v}']))
        lines_time.append(" & ".join(cells) + r" \\")

    lines_time.append(r"\end{tabular}")

    # ===== TABLE 2 : RATIOS =====
    # Only include rows where n_exact >= nb_instances
    lines_ratio = []
    lines_ratio.append(r"\begin{tabular}{l" + "|r" * len(variants) + "}")
    header = r"$n$"
    header += "".join([f" & {variant_labels[v]}" for v in variants])
    lines_ratio.append(header + r" \\")
    lines_ratio.append(r"\hline")
    
    for _, row in agg_w.iterrows():
        n = int(row['n'])
        n_exact = int(row['n_exact'])
        
        if n_exact < nb_instances:
            continue  # Skip incomplete rows
        
        cells = [f"${n}$"]
        for v in variants:
            if row[f'exceeded_{v}']:
                cells.append("--")
                continue
            part = PARTIAL_MARK if 0 < row[f'n_{v}'] < nb_instances else ""
            cells.append(fmt(row[f'min_sum_{v}_ratio'], precision=3) + part)
        
        lines_ratio.append(" & ".join(cells) + r" \\")
    
    lines_ratio.append(r"\end{tabular}")
    
    # ===== TABLE 3 : Number of Solutions =====
    lines_sols = []
    lines_sols.append(r"\begin{tabular}{l" + "|c" * len(variants) + "}")
    header = r"$n$"
    header += "".join([f" & {variant_labels[v]}" for v in variants])
    lines_sols.append(header + r" \\")
    lines_sols.append(r"\hline")
    
    for _, row in agg_w.iterrows():
        n = int(row['n'])
        cells = [f"${n}$"]
        
        nb_raw = row['nb_sols_raw']
        for v in variants:
            nb_final = row[f'min_sum_{v}_nb_sols_final']
            if row[f'exceeded_{v}'] or pd.isna(nb_final):
                cells.append("--")
            else:
                part = PARTIAL_MARK if 0 < row[f'n_{v}'] < nb_instances else ""
                if pd.isna(nb_raw) or int(round(nb_raw)) == int(round(nb_final)):
                    cells.append(fmt_int(nb_final) + part)
                else:
                    cells.append(f"{fmt_int(nb_raw)}$\\to${fmt_int(nb_final)}" + part)
        
        lines_sols.append(" & ".join(cells) + r" \\")
    
    lines_sols.append(r"\end{tabular}")
    
    # ===== TABLE 4 : Number of Questions =====
    lines_q = []
    lines_q.append(r"\begin{tabular}{l" + "|r" * len(variants) + "}")
    header = r"$n$"
    header += "".join([f" & {variant_labels[v]}" for v in variants])
    lines_q.append(header + r" \\")
    lines_q.append(r"\hline")
    
    for _, row in agg_w.iterrows():
        n = int(row['n'])
        cells = [f"${n}$"]
        for v in variants:
            if row[f'exceeded_{v}']:
                cells.append("--")
                continue
            part = PARTIAL_MARK if 0 < row[f'n_{v}'] < nb_instances else ""
            cells.append(fmt(row[f'min_sum_{v}_nb_q'], precision=1) + part)
        
        lines_q.append(" & ".join(cells) + r" \\")
    
    lines_q.append(r"\end{tabular}")
    
    w = tex_escape(w_type)
    return {
        'time': wrap_table(
            "\n".join(lines_time),
            (rf"Temps moyen (en secondes) pour les poids \texttt{{{w}}}. "
             r"Les colonnes ``Solutions'' donnent le temps de calcul des solutions min-sum, puis celui du filtrage $k$-sums "
             r"(une fois par instance, communs aux trois variantes). "
             r"Les colonnes d'\'elicitation donnent le temps d'\'elicitation seul."
             if split else
             rf"Temps moyen (en secondes) pour les poids \texttt{{{w}}}. "
             r"La colonne ``Solutions'' donne le temps de calcul de l'ensemble des solutions "
             r"(min-sum puis filtrage $k$-sums), effectu\'e une fois par instance et commun aux trois variantes. "
             r"Les colonnes d'\'elicitation donnent le temps d'\'elicitation ; "
             r"les variantes $k$-sums y incluent le temps de filtrage $k$-sums."),
            f"tab:time-{w_type}", nb_instances),
        'ratio': wrap_table(
            "\n".join(lines_ratio),
            rf"Ratio moyen entre la valeur de la solution trouv\'ee et la valeur optimale (exacte) pour les poids \texttt{{{w}}}.",
            f"tab:ratio-{w_type}", nb_instances),
        'solutions': wrap_table(
            "\n".join(lines_sols),
            rf"Nombre moyen de solutions candidates (taille initiale $\to$ taille finale) pour les poids \texttt{{{w}}}.",
            f"tab:solutions-{w_type}", nb_instances),
        'questions': wrap_table(
            "\n".join(lines_q),
            rf"Nombre moyen de questions pos\'ees au d\'ecideur pour les poids \texttt{{{w}}}.",
            f"tab:questions-{w_type}", nb_instances),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb-instances", type=int, default=30, help="Minimum number of instances for ratio table. Default: 30")
    parser.add_argument("--setup-limit", type=float, default=1800.0,
                        help="Time limit (s) per instance for the solutions computation (setup). "
                             "Shown as -- when the mean setup time exceeds it. Default: 1800")
    parser.add_argument("--variant-limit", type=float, default=1800.0,
                        help="Time limit (s) per instance. A cell is shown as -- when the MEAN time "
                             "of a variant at a given n exceeds this limit. Default: 1800")
    parser.add_argument("input_pos", nargs="?", help="Already-merged parquet file (positional form)")
    parser.add_argument("--input", help="Path to an already-merged parquet file (e.g. elicitation_merged.parquet)")
    parser.add_argument("--raw-dir", help="Path to a directory containing individual raw parquet files (one per (n, w_type))")
    parser.add_argument("--w-types", nargs="+", help="Types of weights to include")
    parser.add_argument("--output", help="Path to the output LaTeX file")
    args = parser.parse_args()
    
    # Load the data from the specified source
    if args.input or args.input_pos:
        df = pd.read_parquet(args.input or args.input_pos)
    elif args.raw_dir:
        df = load_raw_dir(args.raw_dir)
    else:
        parser.error("You must pass --input, --raw-dir or --raw-xlsx")
    
    output_file = args.output if args.output else "tables_elicitation.tex"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for w_type in sorted(df['w_type'].unique()):
            agg_w = aggregate_for_w_type(df, w_type, variant_limit=args.variant_limit, setup_limit=args.setup_limit)
            
            tables = build_latex_tables_for_w_type(agg_w, w_type, args.nb_instances)
            
            f.write(f"\n% ========== {w_type} ==========\n\n")
            f.write("% $\\dagger$ : moyenne sur moins de nb_instances instances (calcul partiel) ; -- : temps moyen superieur a la limite (variante x n)\n")
            f.write("\n")
            
            f.write(f"% --- Times table for {w_type} ---\n")
            f.write(tables['time'])
            f.write(f"\n\n")
            
            f.write(f"% --- Ratios table for {w_type} ---\n")
            f.write(tables['ratio'])
            f.write(f"\n\n")
            
            f.write(f"% --- Solutions table for {w_type} ---\n")
            f.write(tables['solutions'])
            f.write(f"\n\n")
            
            f.write(f"% --- Questions table for {w_type} ---\n")
            f.write(tables['questions'])
            f.write(f"\n\n")
    
    print(f"Tables written to {output_file}")


if __name__ == "__main__":
    main()
