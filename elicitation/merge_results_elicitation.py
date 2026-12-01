"""
merge_results_elicitation.py

Fusionne tous les fichiers parquet produits par les jobs parallèles
d'élicitation (elicitation.py, un fichier par (n, w_type)) en un seul
fichier de résultats.

VERSION : adaptée aux trois variantes (no_filter, k_sum_no_del, k_sum_del).

KEY_COLS : (w_type, n, seed, instance)
  - Plus de x_method ni prune en clés (ceux-ci sont dans les colonnes de données)
  - Les trois variantes sont maintenant des colonnes distinctes :
    min_sum_no_filter_time, min_sum_k_sum_no_del_time, min_sum_k_sum_del_time, etc.

Usage :
    python merge_results_elicitation.py '../../results/elicitation/raw/elicitation_*.parquet' --output ../../results/elicitation/elicitation_merged.parquet
"""

import argparse
import glob
import os

import pandas as pd

KEY_COLS = ["w_type", "n", "seed", "instance"]


def merge(paths, output_path):
    """
    Merge all parquet files in `paths` into a single parquet file at `output_path`.
    Removes duplicates based on KEY_COLS, keeping the last occurrence.
    """
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(p)
        except Exception as e:
            print(f"[ignored] impossible to read {p}: {e}")
            continue

        dfs.append(df)

    if not dfs:
        print("No readable files found.")
        return None

    combined = pd.concat(dfs, ignore_index=True)

    dedup_cols = [c for c in KEY_COLS if c in combined.columns]

    n_before = len(combined)
    combined = (
        combined
        .drop_duplicates(subset=dedup_cols, keep="last")
        .sort_values(by=dedup_cols)
        .reset_index(drop=True)
    )
    n_after = len(combined)
    if n_after < n_before:
        print(f"{n_before - n_after} duplicates ({', '.join(dedup_cols)}) removed (last occurrence kept).")

    combined.to_parquet(output_path, index=False)
    print(f"{n_after} lines written to {output_path}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+",
                         help="paths or glob patterns for the parquet files to merge "
                              "(e.g., 'results/elicitation_*.parquet')")
    parser.add_argument("--output", default="elicitation_merged.parquet")
    args = parser.parse_args()

    paths = []
    for pattern in args.patterns:
        matched = glob.glob(pattern)
        paths.extend(matched if matched else [pattern])

    print(f"{len(paths)} file(s) found:")
    for p in paths:
        print(" ", p)

    merge(paths, args.output)
