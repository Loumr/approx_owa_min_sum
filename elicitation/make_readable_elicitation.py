"""
make_readable_elicitation.py

Exporte les résultats d'élicitation en format lisible (Excel et LaTeX).

VERSION : adaptée aux trois variantes (no_filter, k_sum_no_del, k_sum_del).

IMPORTANT : Les temps des variantes k_sum incluent DÉJÀ le temps de filtrage k-sum.
  - min_sum_no_filter_time = temps d'élicitation seul
  - min_sum_k_sum_no_del_time = temps d'élicitation + filtrage k-sum
  - min_sum_k_sum_del_time = temps d'élicitation + filtrage k-sum

Colonnes produites (par variante) :
  - min_sum_{variant}_time : temps TOTAL (élicitation + filtrage si applicable)
  - min_sum_{variant}_nb_q : nombre de questions
  - min_sum_{variant}_value : valeur OWA de la meilleure solution
  - min_sum_{variant}_ratio : ratio par rapport à exact
  - min_sum_{variant}_nb_sols_final : nombre final de solutions

Colonnes communes :
  - minsum_time : temps de calcul des solutions min-sum (NaN pour les anciennes lignes)
  - ksum_filter_time : temps du filtrage k-sums (NaN pour les anciennes lignes)
  - setup_time : temps de calcul des solutions (min-sum puis filtrage k-sums),
                 une fois par instance, commun aux trois variantes
                 (ne pas l'ajouter aux temps k_sum, qui incluent deja le filtrage)
  - nb_sols_raw : taille brute de l'ensemble X
  - exact_time, exact_value : résultats exact

Usage:
    python3 make_readable_elicitation.py elicitation_merged.parquet \
        --xlsx-agg elicitation_agrege.xlsx \
        --xlsx-raw elicitation_brut.xlsx
"""

import argparse
import sys

import numpy as np
import pandas as pd


def write_xlsx_aggregated(df: pd.DataFrame, output_path: str):
    """
    Écrit un Excel agrégé (une ligne par (w_type, n)) avec moyennes.
    
    Structure : une feuille par w_type, avec moyennes par n.
    """
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for w_type in sorted(df['w_type'].unique()):
            sub = df[df['w_type'] == w_type].copy()
            for c in ('setup_time', 'minsum_time', 'ksum_filter_time'):
                if c not in sub.columns:
                    sub[c] = np.nan
            
            # Agrège par n
            agg = sub.groupby('n').agg({
                'instance': 'count',
                # Temps de calcul des solutions (min-sum + filtrage k-sums), commun aux 3 variantes
                'setup_time': 'mean',
                'minsum_time': 'mean',
                'ksum_filter_time': 'mean',
                # Exact
                'exact_time': 'mean',
                'exact_value': lambda s: s.notna().sum(),
                # Variante no_filter (temps d'élicitation seul)
                'min_sum_no_filter_time': 'mean',
                'min_sum_no_filter_nb_q': 'mean',
                'min_sum_no_filter_value': 'mean',
                'min_sum_no_filter_ratio': 'mean',
                'min_sum_no_filter_nb_sols_final': 'mean',
                # Variante k_sum_no_del (temps d'élicitation + filtrage k-sum)
                'min_sum_k_sum_no_del_time': 'mean',
                'min_sum_k_sum_no_del_nb_q': 'mean',
                'min_sum_k_sum_no_del_value': 'mean',
                'min_sum_k_sum_no_del_ratio': 'mean',
                'min_sum_k_sum_no_del_nb_sols_final': 'mean',
                # Variante k_sum_del (temps d'élicitation + filtrage k-sum)
                'min_sum_k_sum_del_time': 'mean',
                'min_sum_k_sum_del_nb_q': 'mean',
                'min_sum_k_sum_del_value': 'mean',
                'min_sum_k_sum_del_ratio': 'mean',
                'min_sum_k_sum_del_nb_sols_final': 'mean',
                # Communes
                'nb_sols_raw': 'mean',
            }).reset_index()
            
            agg = agg.rename(columns={'instance': 'nb_instances', 'exact_value': 'n_exact'})
            
            # Limiter le nom de la feuille à 31 caractères (limite Excel)
            sheet_name = w_type[:31]
            agg.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"  Feuille '{sheet_name}' écrite avec {len(agg)} lignes")
    
    print(f"Excel agrégé écrit dans {output_path}")


def write_xlsx_raw(df: pd.DataFrame, output_path: str):
    """
    Écrit un Excel brut (une feuille par w_type) avec toutes les instances.
    
    Structure : une feuille par w_type, une ligne par (n, seed, instance).
    """
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for w_type in sorted(df['w_type'].unique()):
            sub = df[df['w_type'] == w_type].copy()
            
            # Réordonner et sélectionner les colonnes pertinentes
            # Nota: les temps des variantes incluent déjà le filtrage k-sum
            col_order = [
                'n', 'seed', 'instance', 'threshold',
                'nb_sols_raw',
                'setup_time', 'minsum_time', 'ksum_filter_time',
                # Variante no_filter (temps d'élicitation seul)
                'min_sum_no_filter_time', 'min_sum_no_filter_nb_q',
                'min_sum_no_filter_value', 'min_sum_no_filter_ratio',
                'min_sum_no_filter_nb_sols_final',
                # Variante k_sum_no_del (temps = élicitation + filtrage k-sum)
                'min_sum_k_sum_no_del_time', 'min_sum_k_sum_no_del_nb_q',
                'min_sum_k_sum_no_del_value', 'min_sum_k_sum_no_del_ratio',
                'min_sum_k_sum_no_del_nb_sols_final',
                # Variante k_sum_del (temps = élicitation + filtrage k-sum)
                'min_sum_k_sum_del_time', 'min_sum_k_sum_del_nb_q',
                'min_sum_k_sum_del_value', 'min_sum_k_sum_del_ratio',
                'min_sum_k_sum_del_nb_sols_final',
                # Exact
                'exact_time', 'exact_value',
            ]
            
            # Garder seulement les colonnes qui existent
            col_order = [c for c in col_order if c in sub.columns]
            sub = sub[col_order]
            
            sheet_name = w_type[:31]
            sub.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"  Feuille '{sheet_name}' écrite avec {len(sub)} lignes")
    
    print(f"Excel brut écrit dans {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Parquet file (e.g. elicitation_merged.parquet)")
    parser.add_argument("--xlsx-agg", default=None,
                         help="Output aggregated Excel file (one line per n). Default: not written.")
    parser.add_argument("--xlsx-raw", default=None,
                         help="Output raw Excel file (one line per instance). Default: not written.")
    
    args = parser.parse_args()
    
    print(f"Loading {args.input}...")
    df = pd.read_parquet(args.input)
    print(f"Loaded {len(df)} rows")
    
    if args.xlsx_agg:
        print(f"Writing aggregated Excel...")
        write_xlsx_aggregated(df, args.xlsx_agg)
    
    if args.xlsx_raw:
        print(f"Writing raw Excel...")
        write_xlsx_raw(df, args.xlsx_raw)
    
    if not args.xlsx_agg and not args.xlsx_raw:
        print("Aucune sortie demandée (utilisez --xlsx-agg et/ou --xlsx-raw)")


if __name__ == "__main__":
    main()
