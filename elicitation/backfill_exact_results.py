"""
backfill_exact_results.py

elicitation.py computes "exact" once per (w_type, n, seed, instance), but
only WRITES it into a run's own output row if "exact" was part of THAT
run's --methods. If only the min_lorenz jobs were launched with
--methods "min_sum,exact" (to avoid recomputing the same exact result for
every x_method variant, since it does not depend on x_method), every
OTHER x_method's raw parquet ends up with exact_value/exact_sol/
min_sum_ratio = NaN for rows whose exact value is nonetheless already
sitting somewhere -- either in the shared exact_cache_<w_type>_n<n>.parquet
cache, OR, more directly, already written out as a real column in whatever
OTHER raw file DID request "exact" (e.g. the min_lorenz ones).

This script backfills those missing columns by building a single lookup
index of every (w_type, n, seed, instance) -> exact_value/exact_sol it can
find, from TWO sources (both optional, used together):
  1. --exact-cache-dir : exact_cache_<w_type>_n<n>.parquet files, if any.
  2. --raw-dir itself : any row, in ANY of the raw parquet files being
     processed, that already has a non-null exact_value. This is the
     primary source when the cache directory is empty/wrong/was never
     populated, and needs no --exact-cache-dir at all: if the min_lorenz
     file already computed "exact" for an instance, that's a perfectly
     valid answer to reuse for the min_sum file asking about the SAME
     (w_type, n, seed, instance), cache or no cache.

No Gurobi is re-run either way -- this is purely a data-repair pass over
already-computed results, now summarized across the whole --raw-dir
rather than requiring a separate cache. Where the SAME key has a value in
both the cache and a raw file, the cache value is kept (it was already
deduplicated/validated as the canonical result); raw-file hits only fill
whatever the cache doesn't have.

Usage:
    python3 backfill_exact_results.py --raw-dir ../../results/elicitation/raw
    python3 backfill_exact_results.py --raw-dir ... --exact-cache-dir ../../results/
    python3 backfill_exact_results.py --raw-dir ... --dry-run
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def build_exact_index(paths, exact_cache_dir):
    """Returns {(w_type, n, seed, instance): (exact_value, exact_sol)},
    combining the exact_cache_*.parquet files (if a directory is given
    and any exist there) with every already-filled exact_value row found
    across `paths` themselves. Cache entries take priority on a
    collision; raw-file hits only fill gaps the cache doesn't cover."""
    index = {}
    n_from_cache = 0

    if exact_cache_dir:
        cache_paths = glob.glob(os.path.join(exact_cache_dir, "exact_cache_*.parquet"))
        for cp in cache_paths:
            try:
                cdf = pd.read_parquet(cp)
            except Exception as e:
                print(f"[WARNING] cache illisible {cp} : {e}", file=sys.stderr)
                continue
            for row in cdf.itertuples(index=False):
                key = (row.w_type, row.n, row.seed, row.instance)
                index[key] = (row.exact_obj, getattr(row, "exact_sol", None))
        n_from_cache = len(index)
        print(f"[info] {n_from_cache} cle(s) chargee(s) depuis {len(cache_paths)} "
              f"fichier(s) de cache dans {exact_cache_dir}")

    n_from_raw = 0
    for p in paths:
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if not {"w_type", "n", "seed", "instance", "exact_value"}.issubset(df.columns):
            continue
        have = df[df["exact_value"].notna()]
        for row in have.itertuples(index=False):
            key = (row.w_type, row.n, row.seed, row.instance)
            if key not in index:
                index[key] = (row.exact_value, getattr(row, "exact_sol", None))
                n_from_raw += 1

    print(f"[info] {n_from_raw} cle(s) supplementaire(s) trouvee(s) directement dans "
          f"les fichiers bruts (deja calculees par un autre x_method/prune).")
    print(f"[info] index complet : {len(index)} (w_type, n, seed, instance) connus "
          f"({n_from_cache} via cache + {n_from_raw} via les fichiers bruts).")
    return index


def backfill_file(path, index, dry_run):
    df = pd.read_parquet(path)
    required = {"w_type", "n", "seed", "instance", "exact_value", "min_sum_value"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        print(f"[ignore] {path} : colonnes manquantes {sorted(missing_cols)}")
        return 0, 0

    # Si exact_sol n'a jamais contenu d'array dans ce fichier (toutes les
    # lignes manquantes a la fois), la colonne est stockee en float64 (tout
    # a np.nan) plutot qu'en object -- pandas refuse alors d'y assigner un
    # tableau (ValueError: setting an array element with a sequence). La
    # forcer en object AVANT toute assignation evite le probleme, et c'est
    # sans danger : object peut toujours contenir des floats/NaN normalement.
    if "exact_sol" in df.columns and df["exact_sol"].dtype != object:
        df["exact_sol"] = df["exact_sol"].astype(object)

    n_filled = 0
    n_still_missing = 0

    missing_mask = df["exact_value"].isna()
    for idx in df.index[missing_mask]:
        key = (df.at[idx, "w_type"], df.at[idx, "n"], df.at[idx, "seed"], df.at[idx, "instance"])
        if key in index:
            exact_value, exact_sol = index[key]
            df.at[idx, "exact_value"] = exact_value
            if "exact_sol" in df.columns and exact_sol is not None:
                df.at[idx, "exact_sol"] = exact_sol
            if "exact_time" in df.columns:
                df.at[idx, "exact_time"] = 0.0  # repris d'un resultat deja calcule : cout nul
            n_filled += 1
        else:
            n_still_missing += 1

    if "min_sum_ratio" in df.columns:
        can_compute = df["exact_value"].notna() & (df["exact_value"] != 0) & df["min_sum_value"].notna()
        df.loc[can_compute, "min_sum_ratio"] = (
            df.loc[can_compute, "min_sum_value"] / df.loc[can_compute, "exact_value"]
        )

    if n_filled and not dry_run:
        tmp_path = f"{path}.tmp{os.getpid()}"
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)

    return n_filled, n_still_missing


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True,
                         help="dossier des parquets bruts individuels a reparer "
                              "(ex. ../../results/elicitation/raw/). Sert AUSSI de source "
                              "pour les valeurs exact deja calculees par d'autres fichiers.")
    parser.add_argument("--exact-cache-dir", default=None,
                         help="optionnel : dossier contenant exact_cache_<w_type>_n<n>.parquet. "
                              "Sans cet argument (ou si le dossier est vide), le script se base "
                              "uniquement sur les valeurs exact deja presentes dans --raw-dir.")
    parser.add_argument("--dry-run", action="store_true",
                         help="n'ecrit rien, affiche seulement ce qui serait rempli.")
    parser.add_argument("--backup", action="store_true",
                         help="avant d'ecraser un fichier modifie, garde une copie <fichier>.bak.")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.raw_dir, "*.parquet")))
    if not paths:
        print(f"[ERROR] aucun .parquet trouve dans {args.raw_dir}", file=sys.stderr)
        sys.exit(1)

    index = build_exact_index(paths, args.exact_cache_dir)

    total_filled = total_missing = 0
    for path in paths:
        if args.backup and not args.dry_run:
            df_before = pd.read_parquet(path)
            n_missing_before = df_before["exact_value"].isna().sum() if "exact_value" in df_before.columns else 0
            if n_missing_before:
                df_before.to_parquet(f"{path}.bak", index=False)

        n_filled, n_missing = backfill_file(path, index, args.dry_run)
        total_filled += n_filled
        total_missing += n_missing
        if n_filled or n_missing:
            status = "DRY-RUN" if args.dry_run else "ecrit"
            print(f"[{status}] {os.path.basename(path)} : {n_filled} ligne(s) completee(s), "
                  f"{n_missing} toujours manquante(s).")

    print(f"\nTotal : {total_filled} ligne(s) completees, "
          f"{total_missing} toujours manquantes sur {len(paths)} fichier(s).")
    if total_missing:
        print("Les lignes toujours manquantes n'ont 'exact' ni dans le cache ni dans AUCUN "
              "fichier brut fourni -- il faudra relancer elicitation.py avec 'exact' dans "
              "--methods pour CES (w_type, n, seed, instance) precis (ou verifier que --raw-dir "
              "pointe bien vers TOUS les fichiers, pas seulement un sous-ensemble).")
    if args.dry_run:
        print("(dry-run : aucun fichier n'a ete modifie)")


if __name__ == "__main__":
    main()
