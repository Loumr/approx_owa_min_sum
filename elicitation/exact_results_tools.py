"""
exact_results_tools.py

1) extract_exact(...)  : lit les anciens fichiers
       elicitation_n{n}_min_lorenz_{w_type}.parquet
   et cree un fichier dedie par (w_type, n) :
       exact_results_{w_type}_n{n}.parquet
   (cles + exact_time, exact_value, exact_sol ; seulement les instances
   ou l'exact a effectivement ete calcule).

2) merge_exact_into_new(...) : integre ces resultats dans
       elicitation_n{n}_{w_type}.parquet
   (remplit exact_*, recalcule min_sum_<variante>_ratio = value / exact_value).

Usage CLI :
    python3 exact_results_tools.py extract \
        --old-glob "../../results/elicitation/elicitation_n*_min_lorenz_*.parquet" \
        --out-dir ../../results/exact_results/

    python3 exact_results_tools.py merge \
        --new-glob "../../results/elicitation/elicitation_n*_linear_weights.parquet" \
        --exact-dir ../../results/exact_results/
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

KEY_COLS = ["w_type", "n", "seed", "instance"]
EXACT_COLS = ["exact_time", "exact_value", "exact_sol"]
VARIANTS = ["no_filter", "k_sum_no_del", "k_sum_del"]
OLD_NAME_RE = re.compile(r"elicitation_n(\d+)_min_lorenz_(.+)\.parquet$")


def exact_file_path(exact_dir, w_type, n):
    return os.path.join(exact_dir, f"exact_results_{w_type}_n{int(n)}.parquet")


def _atomic_to_parquet(df, path):
    """Ecriture atomique (fichier temporaire puis os.replace)."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1) Extraction
# ---------------------------------------------------------------------------
def extract_exact(old_glob, out_dir):
    """Extrait les resultats exact des anciens parquets et ecrit un fichier
    dedie par (w_type, n). Retourne la liste des fichiers ecrits."""
    paths = sorted(glob.glob(old_glob))
    if not paths:
        raise FileNotFoundError(f"Aucun fichier ne correspond a : {old_glob}")

    chunks = {}  # (w_type, n) -> [DataFrame]
    for p in paths:
        df = pd.read_parquet(p)
        m = OLD_NAME_RE.search(os.path.basename(p))

        # w_type et n : colonnes si presentes, sinon deduits du nom de fichier
        if "w_type" not in df.columns:
            if not m:
                print(f"[skip] {p} : pas de colonne w_type et nom non reconnu")
                continue
            df["w_type"] = m.group(2)
        if "n" not in df.columns:
            if not m:
                print(f"[skip] {p} : pas de colonne n et nom non reconnu")
                continue
            df["n"] = int(m.group(1))
        if "seed" not in df.columns:
            print(f"[warn] {p} : pas de colonne seed -> seed=0 suppose")
            df["seed"] = 0
        if "exact_value" not in df.columns:
            print(f"[skip] {p} : pas de colonne exact_value")
            continue
        for c in ("exact_time", "exact_sol"):
            if c not in df.columns:
                df[c] = np.nan

        sub = df.loc[df["exact_value"].notna(), KEY_COLS + EXACT_COLS].copy()
        print(f"[read] {os.path.basename(p)} : {len(sub)}/{len(df)} instances avec exact")
        for (w, n), g in sub.groupby(["w_type", "n"]):
            chunks.setdefault((w, int(n)), []).append(g)

    written = []
    for (w, n), parts in sorted(chunks.items()):
        out = pd.concat(parts, ignore_index=True)
        for c in ("n", "seed", "instance"):
            out[c] = out[c].astype(int)
        out = (out.drop_duplicates(subset=KEY_COLS, keep="last")
                  .sort_values(KEY_COLS).reset_index(drop=True))
        path = exact_file_path(out_dir, w, n)
        _atomic_to_parquet(out, path)
        print(f"[write] {path} ({len(out)} instances)")
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# 2) Integration
# ---------------------------------------------------------------------------
def merge_exact_into_new(new_path, exact_dir, output_path=None, tol=1e-6):
    """Integre les resultats exact dans un parquet elicitation_n{n}_{w_type}.parquet.
    Idempotent : peut etre relance apres chaque reprise de job.
    Par defaut ecrase new_path (ecriture atomique)."""
    df = pd.read_parquet(new_path)
    if df.empty:
        print(f"[skip] {new_path} est vide")
        return df
    for c in ("n", "seed", "instance"):
        df[c] = df[c].astype(int)

    # on repart de zero pour exact_* et ratios (evite les doublons _x/_y)
    drop = [c for c in df.columns if c in EXACT_COLS or c.endswith("_ratio")]
    df = df.drop(columns=drop)

    exact_parts = []
    for (w, n) in df[["w_type", "n"]].drop_duplicates().itertuples(index=False):
        ep = exact_file_path(exact_dir, w, n)
        if os.path.exists(ep):
            exact_parts.append(pd.read_parquet(ep))
        else:
            print(f"[warn] pas de fichier exact pour (w_type={w}, n={n}) : {ep}")

    if exact_parts:
        ex = pd.concat(exact_parts, ignore_index=True)
        for c in ("n", "seed", "instance"):
            ex[c] = ex[c].astype(int)
        ex = ex.drop_duplicates(subset=KEY_COLS, keep="last")
        df = df.merge(ex[KEY_COLS + EXACT_COLS], on=KEY_COLS, how="left")
    else:
        for c in EXACT_COLS:
            df[c] = np.nan

    # ratios = value / exact_value (meme definition que elicitation.py)
    for v in VARIANTS:
        vcol, rcol = f"min_sum_{v}_value", f"min_sum_{v}_ratio"
        if vcol in df.columns:
            ok = df[vcol].notna() & df["exact_value"].notna() & (df["exact_value"] != 0)
            df[rcol] = np.where(ok, df[vcol] / df["exact_value"].where(df["exact_value"] != 0), np.nan)
        else:
            df[rcol] = np.nan

    # controles
    n_ex = int(df["exact_value"].notna().sum())
    print(f"[merge] {os.path.basename(new_path)} : exact present pour {n_ex}/{len(df)} instances")
    for v in VARIANTS:
        r = df[f"min_sum_{v}_ratio"].dropna()
        if len(r):
            msg = f"        {v:13s} ratio moy={r.mean():.6f} min={r.min():.6f} max={r.max():.6f}"
            if (r < 1 - tol).any():
                msg += f"  [ATTENTION] {int((r < 1 - tol).sum())} ratios < 1 : verifier que les instances correspondent"
            print(msg)

    _atomic_to_parquet(df, output_path or new_path)
    return df


def merge_all(new_glob, exact_dir, output_dir=None):
    paths = sorted(glob.glob(new_glob))
    if not paths:
        raise FileNotFoundError(f"Aucun fichier ne correspond a : {new_glob}")
    for p in paths:
        out = os.path.join(output_dir, os.path.basename(p)) if output_dir else None
        merge_exact_into_new(p, exact_dir, output_path=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("extract")
    a.add_argument("--old-glob", required=True)
    a.add_argument("--out-dir", required=True)

    b = sub.add_parser("merge")
    b.add_argument("--new-glob", required=True)
    b.add_argument("--exact-dir", required=True)
    b.add_argument("--output-dir", default=None,
                   help="si absent : les fichiers sont modifies sur place")

    args = ap.parse_args()
    if args.cmd == "extract":
        extract_exact(args.old_glob, args.out_dir)
    else:
        merge_all(args.new_glob, args.exact_dir, args.output_dir)
