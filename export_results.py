"""
Export des résultats vers Excel : ordered_opt.py (approximation de Chen et al.)
et min_lorenz.py (exact Gurobi, min_lorenz, min_lorenz_v2).

- Résultats bruts : un fichier par configuration (méthode, poids, n, delta, eps),
  une ligne par instance.
- Résumés : un fichier avec une ligne par configuration, et optionnellement
  un fichier de résumé par configuration.
- Si des résultats exacts existent pour les mêmes (poids, n, graine, instance),
  chaque méthode reçoit la valeur exacte et le ratio valeur / exact. Quand l'exact
  n'a pas fini, les bornes de Gurobi donnent un encadrement garanti du ratio.
  Quand les deux lignes ont une empreinte d'instance, rien n'est calculé si elles diffèrent.

Fichiers lus (CSV écrits instance par instance) :
    approx_n{n}_delta{delta}_eps{eps}_{w_type}.csv       (ordered_opt.py, version récursive)
    approx_n{n}_delta{delta}_eps{eps}_{w_type}_loop.csv  (ordered_opt.py --loop, méthode chen_appendixC_loop)
    exact_n{n}_{w_type}.csv                              (min_lorenz.py --method exact)
    min_lorenz[_v2]_n{n}_eps{eps}_{w_type}.csv           (min_lorenz.py)

Usage :
    python export_results.py --results-dir ../results/assignment --out-dir ../results/assignment/excel
    python export_results.py --summary-per-config
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Le motif approx_* couvre aussi les fichiers *_loop.csv (version itérative)
EXACT_PATTERNS = ("exact_n*_*.csv", "exact_warm_start_n*_*.csv")
PATTERNS = ("approx_n*_delta*_eps*_*.csv", *EXACT_PATTERNS, "min_lorenz*_n*_eps*_*.csv",
            "min_sum_n*_*.csv")
# instance_tag : famille d'instances (sous-dossier : uniform, double_uniform_coef1, heterogene_...)
CONFIG_KEYS = ["method", "instance_tag", "w_type", "n", "delta", "eps"]
INSTANCE_KEYS = CONFIG_KEYS + ["seed", "instance"]
MATCH_KEYS = ["instance_tag", "w_type", "n", "seed", "instance"]   # pour retrouver l'exact d'une instance
EXACT_METHOD = "exact"
WARM_START_METHOD = "exact_warm_start"          # exact (Gurobi) démarré depuis une solution
EXACT_METHODS = (EXACT_METHOD, WARM_START_METHOD)  # servent tous deux de référence
DEFAULT_TAG = "uniform"   # fichiers écrits avant les sous-dossiers par famille
# Méthodes de génération des coûts, dans l'ordre des sorties. Celles sans paramètre (uniform,
# same) ont pour nom de famille leur propre nom ; les autres ajoutent leurs paramètres.
GEN_INST_ORDER = ("uniform", "norta", "heterogene", "2_aff", "same", "double_uniform")
SIMPLE_GEN_INSTS = ("uniform", "same")
GEN_COLS = ["gen_inst", "factors", "prop", "coef", "k_heavy", "norta_rho", "norta_rho_col", "norta_alpha"]
_NORTA_RE = re.compile(r"^norta_r([0-9.eE+-]+)_rc([0-9.eE+-]+)_a([0-9.eE+-]+)$")


def parse_instance_tag(tag):
    """
    Nom de famille d'instances (sous-dossier écrit par ordered_opt.py / min_lorenz.py)
    -> paramètres de génération des coûts :
        "uniform"                           -> gen_inst="uniform"
        "double_uniform_coef1"              -> gen_inst="double_uniform", coef=1.0
        "heterogene_f1-2-4_p0.8-0.15-0.05"  -> gen_inst="heterogene", factors="1-2-4",
                                               prop="0.8-0.15-0.05"
        "2_aff_k1"                          -> gen_inst="2_aff", k_heavy=1
        "norta_r0.6_rc0.6_a1"               -> gen_inst="norta", norta_rho=0.6,
                                               norta_rho_col=0.6, norta_alpha=1
    Une famille inconnue garde son nom comme gen_inst.
    """
    tag = str(tag)
    out = {"gen_inst": tag, "factors": "", "prop": "", "coef": np.nan, "k_heavy": np.nan,
           "norta_rho": np.nan, "norta_rho_col": np.nan, "norta_alpha": np.nan}
    if tag in SIMPLE_GEN_INSTS:
        out["gen_inst"] = tag
    elif tag.startswith("double_uniform_coef"):
        out["gen_inst"] = "double_uniform"
        try:
            out["coef"] = float(tag[len("double_uniform_coef"):])
        except ValueError:
            pass
    elif tag.startswith("heterogene_f"):
        f, _, p = tag[len("heterogene_f"):].partition("_p")
        out.update(gen_inst="heterogene", factors=f, prop=p)
    elif _NORTA_RE.match(tag):
        r, rc, a = (float(v) for v in _NORTA_RE.match(tag).groups())
        out.update(gen_inst="norta", norta_rho=r, norta_rho_col=rc, norta_alpha=a)
    elif tag.startswith("2_aff_k"):
        out["gen_inst"] = "2_aff"
        try:
            out["k_heavy"] = int(tag[len("2_aff_k"):])
        except ValueError:
            pass
    return out


def is_warm_start(method):
    """True pour une méthode lancée avec warm start (exact_warm_start, ou X_warm_start)."""
    return str(method).endswith("_warm_start")


def base_method(method):
    """Méthode sans le warm start : exact_warm_start -> exact, X_warm_start -> X."""
    m = str(method)
    return m[:-len("_warm_start")] if is_warm_start(m) else m


def is_family(tag):
    """True si tag est un nom de famille d'instances reconnu (uniform, double_uniform_coef..., heterogene_f...)."""
    tag = str(tag)
    return (tag in SIMPLE_GEN_INSTS or bool(_NORTA_RE.match(tag))
            or tag.startswith(("double_uniform_coef", "heterogene_f", "2_aff_k")))


def family_order(tag):
    """Clé de tri des familles : uniform, double_uniform, heterogene, puis les autres."""
    gen = parse_instance_tag(tag)["gen_inst"]
    rank = GEN_INST_ORDER.index(gen) if gen in GEN_INST_ORDER else len(GEN_INST_ORDER)
    return (rank, str(tag))
LOOP_SUFFIX = "_loop"   # version itérative de ordered_opt.py (--loop)
CHEN_PREFIX = "chen_appendixC"
# Suffixe(s) _alpha... en fin de nom ("chen_appendixC_alpha", "chen_appendixC_alpha_alpha0.5", ...)
_ALPHA_SUFFIX_RE = re.compile(r"(_alpha[0-9.eE+\-]*)+$")
_ALPHA_VALUE_RE = re.compile(r"_alpha([0-9.]*[0-9](?:[eE][+\-]?[0-9]+)?)")


def split_method(method):
    """
    Sépare un nom de méthode en (base, alpha) :
        "chen_appendixC"               -> ("chen_appendixC", 0.0)
        "chen_appendixC_loop"          -> ("chen_appendixC_loop", 0.0)
        "chen_appendixC_alpha0.5"      -> ("chen_appendixC", 0.5)
        "chen_appendixC_alpha_alpha1"  -> ("chen_appendixC", 1.0)
    alpha vaut NaN pour les méthodes qui n'ont pas ce paramètre (exact, min_lorenz...).
    """
    method = str(method)
    if not method.startswith(CHEN_PREFIX):
        return method, np.nan
    values = _ALPHA_VALUE_RE.findall(method)
    alpha = float(values[-1]) if values else 0.0
    return _ALPHA_SUFFIX_RE.sub("", method), alpha


def method_name(base, alpha):
    """Nom canonique : la base, suivie de _alpha{alpha} si alpha > 0."""
    if pd.notna(alpha) and alpha > 0:
        return f"{base}_alpha{alpha:g}"
    return base

# Libellés lisibles (colonnes absentes ou entièrement vides ignorées)
RAW_LABELS = {
    "method": "Méthode",
    "instance_tag": "Famille d'instances",
    "gen_inst": "Génération des coûts",
    "factors": "Facteurs (hétérogène)",
    "prop": "Proportions (hétérogène)",
    "coef": "Coef (double uniforme)",
    "k_heavy": "k agents lourds (2 affectations)",
    "norta_rho": "rho lignes (norta)",
    "norta_rho_col": "rho colonnes (norta)",
    "norta_alpha": "alpha Beta (norta)",
    "w_type": "Poids",
    "n": "n",
    "delta": "delta",
    "eps": "eps",
    "alpha": "alpha",
    "seed": "Graine",
    "instance": "Instance",
    "instance_hash": "Empreinte instance",
    "status": "Statut",
    "best_value": "Valeur OWA",
    "exact_value": "Valeur exacte",
    "ratio_to_exact": "Ratio / exact",
    "exact_lower_bound": "Borne inf. optimum (Gurobi)",
    "exact_upper_bound": "Borne sup. optimum (Gurobi)",
    "ratio_bound_low": "Ratio ≥",
    "ratio_bound_high": "Ratio ≤ (garanti)",
    "same_instance": "Même instance que l'exact",
    "min_sum_value": "Somme des coûts (min-somme)",
    "num_t": "Nb vecteurs t",
    "p": "p (|POS|)",
    "nb_sols": "Nb solutions distinctes",
    "mip_gap": "Gap MIP",
    "time_s": "Temps (s)",
    "time_limit_total_s": "Budget total (s)",
    "n_workers": "Nb workers",
    "guarantee": "Garantie (1+δ)(1+2ε)",
    "source_dir": "Dossier de résultats",
    "assignment": "Affectation",
}

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="D9E1F2")
TIMEOUT_FILL = PatternFill("solid", start_color="FCE4D6")


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------

def _as_dirs(results):
    """Un dossier (str) ou plusieurs (liste, tuple) -> liste de dossiers."""
    return [results] if isinstance(results, (str, os.PathLike)) else list(results)


def is_dirs(results):
    """True si results désigne un ou plusieurs dossiers (et non un DataFrame déjà chargé)."""
    return isinstance(results, (str, os.PathLike, list, tuple))


def load_results(results_dir="../results/assignment", patterns=PATTERNS, exact=None):
    """
    Charge et concatène tous les CSV de résultats d'un ou plusieurs dossiers.

    results_dir peut être une liste de dossiers, par exemple
    ["../results/assignment", "../results/assignment_ordi"] : chacun est lu récursivement,
    et la famille d'instances se déduit du sous-dossier relatif à chaque dossier. Si une
    même ligne (configuration, graine, instance) figure dans plusieurs dossiers, celle du
    dernier dossier de la liste est gardée.

    Les doublons (même configuration, graine et instance, par exemple après une
    reprise) sont supprimés en gardant la dernière ligne écrite. Dans les fichiers sans
    colonne 'status' (anciennes versions sans limite de temps), une ligne avec une valeur
    est considérée comme terminée.
    """
    # Recherche récursive : les résultats sont rangés par famille d'instances
    # (results_dir/uniform/, results_dir/heterogene_.../, ...), les anciens à la racine.
    roots = _as_dirs(results_dir)
    for root in roots:
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Dossier de résultats introuvable : {os.path.abspath(root)}")
    files = []   # (dossier racine, fichier), dans l'ordre des dossiers donnés
    for root in roots:
        files += [(root, f) for f in sorted({f for p in patterns
                  for f in glob.glob(os.path.join(root, "**", p), recursive=True)})]
    if not files:
        raise FileNotFoundError(f"Aucun fichier de résultats ({', '.join(patterns)}) dans "
                                f"{', '.join(map(str, roots))}")

    frames = []
    for root, f in files:
        df = pd.read_csv(f)
        df["source_file"] = os.path.basename(f)
        df["source_dir"] = os.path.basename(os.path.normpath(root))
        # Famille d'instances : colonne du CSV, sinon nom du sous-dossier, sinon "uniform"
        folder = os.path.relpath(os.path.dirname(f), root)
        tag = DEFAULT_TAG if folder in (".", "") else folder.replace(os.sep, "/")
        if "instance_tag" not in df.columns:
            df["instance_tag"] = tag
        else:
            # Valeur absente ou qui n'est pas un nom de famille ("same"...) : nom du sous-dossier
            bad = df["instance_tag"].notna() & ~df["instance_tag"].map(is_family)
            if bad.any():
                print(f"ATTENTION : {f} : instance_tag = "
                      f"{', '.join(map(str, df.loc[bad, 'instance_tag'].unique()))} n'est pas une "
                      f"famille d'instances ; famille déduite du dossier : {tag}", flush=True)
            df["instance_tag"] = df["instance_tag"].where(df["instance_tag"].notna() & ~bad, tag)
            # Famille valide mais différente du sous-dossier : on garde la colonne du CSV
            other = df.loc[df["instance_tag"] != tag, "instance_tag"].unique()
            if folder not in (".", "") and len(other):
                print(f"ATTENTION : {f} est rangé dans {tag}/ mais instance_tag = "
                      f"{', '.join(map(str, other))} ; famille du CSV conservée", flush=True)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    for col in CONFIG_KEYS:
        if col not in df.columns:
            df[col] = np.nan
    # Version itérative (--loop) : la méthode porte le suffixe _loop. Les fichiers *_loop.csv
    # écrits avant l'ajout de ce suffixe dans la colonne 'method' sont corrigés ici, sinon ils
    # seraient fusionnés avec la version récursive (et dédoublonnés avec elle).
    method = df["method"].astype(str)
    from_loop_file = df["source_file"].str.endswith(LOOP_SUFFIX + ".csv")
    fix = from_loop_file & df["method"].notna() & ~method.str.endswith(LOOP_SUFFIX)
    df.loc[fix, "method"] = method[fix] + LOOP_SUFFIX
    df = _normalize_alpha(df)
    df = _fill_generation(df)
    # Exact avec warm start : méthode à part (ses temps diffèrent), mais aussi référence exacte
    warm = df["source_file"].str.startswith("exact_warm_start")
    if "warm_start" in df.columns:
        warm |= df["warm_start"].astype(str).str.lower().isin(["true", "1", "1.0"])
    df.loc[warm & (df["method"] == EXACT_METHOD), "method"] = WARM_START_METHOD
    # Fichiers écrits par d'anciennes versions, sans colonne 'status' : ces versions n'avaient
    # pas de limite de temps et n'écrivaient une ligne qu'une fois l'instance terminée, donc
    # une ligne avec une valeur est une instance terminée.
    if "status" not in df.columns:
        df["status"] = np.nan
    no_status = df["status"].isna()
    df.loc[no_status & df["best_value"].notna(), "status"] = "completed"
    df["status"] = df["status"].fillna("unknown")
    if "assignment" in df.columns:
        df["assignment"] = df["assignment"].fillna("").astype(str)

    keys = [k for k in INSTANCE_KEYS if k in df.columns]
    df = df.drop_duplicates(subset=keys, keep="last")
    return sort_results(add_exact_reference(df, exact))


def _fill_generation(df):
    """
    Colonnes gen_inst / factors / prop / coef : celles du CSV quand elles sont remplies, sinon
    déduites du nom de la famille (instance_tag). Les valeurs vides des CSV (factors="" pour
    une famille uniforme...) sont mises à NaN pour ne pas créer de colonnes vides dans Excel.
    """
    parsed = pd.DataFrame([parse_instance_tag(t) for t in df["instance_tag"]], index=df.index)
    for col in GEN_COLS:
        if col not in df.columns:
            df[col] = np.nan
    # gen_inst inconnu dans le CSV ("same"...) : toutes les colonnes viennent de la famille
    unknown = df["gen_inst"].notna() & ~df["gen_inst"].isin(GEN_INST_ORDER)
    def blank_to_nan(col):   # "" -> NaN, sans le FutureWarning de pandas sur replace()
        return col.mask(col.astype(str) == "")
    for col in GEN_COLS:
        cur = blank_to_nan(df[col]).mask(unknown)
        df[col] = cur.where(cur.notna(), blank_to_nan(parsed[col]))
    return df


def _normalize_alpha(df):
    """
    Variantes avec alpha de ordered_opt.py : un nom canonique par valeur d'alpha.

    Selon la version de ordered_opt.py, la méthode s'appelle "chen_appendixC_alpha",
    "chen_appendixC_alpha0.5" ou "chen_appendixC_alpha_alpha0.5", et alpha figure dans la
    colonne 'alpha', dans le nom de la méthode ou seulement dans le nom du fichier
    (approx_..._alpha0.5_...csv). On retient, dans cet ordre : la colonne 'alpha', la valeur
    dans le nom de la méthode, la valeur dans le nom du fichier, sinon 0. La méthode devient
    "chen_appendixC_alpha0.5" (ou "chen_appendixC" si alpha = 0), et la colonne 'alpha' est
    remplie pour toutes les lignes de Chen et al.
    """
    if "alpha" not in df.columns:
        df["alpha"] = np.nan
    chen = df["method"].astype(str).str.startswith(CHEN_PREFIX)
    if not chen.any():
        return df
    parts = df.loc[chen, "method"].map(split_method)
    base = parts.str[0]
    from_method = df.loc[chen, "method"].astype(str).map(
        lambda m: float(v[-1]) if (v := _ALPHA_VALUE_RE.findall(m)) else np.nan)
    from_file = df.loc[chen, "source_file"].map(
        lambda f: float(v[-1]) if (v := _ALPHA_VALUE_RE.findall(str(f))) else np.nan)
    alpha = df.loc[chen, "alpha"].astype(float)
    alpha = alpha.fillna(from_method).fillna(from_file).fillna(0.0)
    df.loc[chen, "alpha"] = alpha
    df.loc[chen, "method"] = [method_name(b, a) for b, a in zip(base, alpha)]
    return df


def load_exact_results(results="../results/assignment", tol=1e-6, verbose=True):
    """
    Résultats exacts (Gurobi), une ligne par instance, pour calculer les ratios des autres méthodes.

    results     dossier de résultats (lu récursivement : exact_n*.csv et exact_warm_start_n*.csv)
                ou DataFrame déjà chargé par load_results
    Plusieurs exécutions exactes d'une même instance (avec et sans warm start, reprises...)
    sont combinées :
        exact_value         optimum prouvé (une exécution au statut 'completed'), sinon NaN
        exact_lower_bound   meilleure borne inférieure prouvée (= l'optimum s'il est connu)
        exact_upper_bound   meilleure solution trouvée (= l'optimum s'il est connu)
        exact_status        'completed' si l'optimum est prouvé, sinon le statut d'une exécution
        exact_runs          nombre d'exécutions exactes trouvées
    Colonnes de rapprochement : MATCH_KEYS (famille, poids, n, graine, instance) et instance_hash.
    Si deux exécutions terminées donnent des optimums différents (écart relatif > tol), ou des
    empreintes différentes, un avertissement est affiché.
    """
    if is_dirs(results):
        df = load_results(results, patterns=EXACT_PATTERNS, exact=pd.DataFrame())
    else:
        df = results
    cols = MATCH_KEYS + ["instance_hash", "exact_value", "exact_lower_bound",
                         "exact_upper_bound", "exact_status", "exact_runs"]
    ex = df[df["method"].isin(EXACT_METHODS)].copy()
    if ex.empty:
        return pd.DataFrame(columns=cols)
    for col in ("instance_hash", "lower_bound"):
        if col not in ex:
            ex[col] = np.nan
    ex["seed"] = ex["seed"].fillna(0)
    done = ex["status"] == "completed"
    ex["_opt"] = ex["best_value"].where(done)
    ex["_lb"] = ex["lower_bound"].where(ex["lower_bound"].notna(), ex["_opt"])

    g = ex.groupby(MATCH_KEYS, dropna=False, sort=False)
    ref = g.agg(instance_hash=("instance_hash", "first"),
                exact_value=("_opt", "min"),
                _opt_max=("_opt", "max"),
                exact_lower_bound=("_lb", "max"),
                exact_upper_bound=("best_value", "min"),
                exact_runs=("best_value", "size"),
                _n_hash=("instance_hash", "nunique"),
                _status=("status", "last")).reset_index()
    known = ref["exact_value"].notna()
    ref["exact_status"] = ref["_status"].where(~known, "completed")
    ref.loc[known, "exact_lower_bound"] = ref.loc[known, "exact_value"]
    ref.loc[known, "exact_upper_bound"] = ref.loc[known, "exact_value"]

    if verbose:
        gap = (ref["_opt_max"] - ref["exact_value"]) / ref["exact_value"].abs().clip(lower=1e-12)
        disagree = ref[gap > tol]
        if len(disagree):
            print(f"ATTENTION : {len(disagree)} instance(s) dont les exécutions exactes terminées "
                  f"donnent des optimums différents (le plus petit est retenu) :", flush=True)
            print(disagree[MATCH_KEYS + ["exact_value", "_opt_max"]].to_string(index=False), flush=True)
        conflict = ref[ref["_n_hash"] > 1]
        if len(conflict):
            print(f"ATTENTION : {len(conflict)} instance(s) avec des empreintes différentes selon "
                  f"l'exécution exacte (instances différentes sous le même numéro ?)", flush=True)
        print(f"Référence exacte : {len(ref)} instance(s), dont {int(known.sum())} avec optimum prouvé",
              flush=True)
    return ref[cols]


def add_exact_reference(df, exact=None):
    """
    Compare chaque ligne aux résultats exacts (Gurobi) de la même instance.

    Colonnes ajoutées :
        exact_value          optimum prouvé (exact au statut 'completed')
        ratio_to_exact       valeur / optimum
        exact_lower_bound    borne inférieure prouvée de l'optimum (ObjBound de Gurobi ;
                             l'optimum lui-même si l'exact est terminé)
        exact_upper_bound    meilleure solution trouvée par Gurobi (borne supérieure de l'optimum)
        ratio_bound_low      max(1, valeur / borne supérieure) : le vrai ratio est au moins égal à ceci
        ratio_bound_high     valeur / borne inférieure : le vrai ratio est au plus égal à ceci
        same_instance        concordance des empreintes d'instance

    Les bornes sont disponibles même quand l'exact a atteint la limite de temps. Si les
    empreintes des deux lignes diffèrent, rien n'est calculé.

    exact   référence renvoyée par load_exact_results (ou un dossier de résultats) ; par
            défaut, elle est construite à partir des lignes exactes de df. Chaque ligne est
            rapprochée de l'exact par son empreinte instance_hash quand elle en a une, sinon
            par (famille, poids, n, graine, instance).
    """
    df = df.copy()
    for col in ("exact_value", "ratio_to_exact", "exact_lower_bound", "exact_upper_bound",
                "ratio_bound_low", "ratio_bound_high"):
        df[col] = np.nan
    df["same_instance"] = ""

    df["best_value"] = pd.to_numeric(df["best_value"], errors="coerce")
    if exact is None:
        exact = load_exact_results(df, verbose=False)
    elif is_dirs(exact):
        exact = load_exact_results(exact)
    elif "method" in exact.columns:   # lignes de résultats brutes : une référence par instance
        exact = load_exact_results(exact, verbose=False)
    if exact.empty:
        return df

    ref = exact.rename(columns={"exact_value": "_exact_value", "exact_lower_bound": "_exact_lb",
                                "exact_upper_bound": "_exact_ub", "instance_hash": "_exact_hash"})
    ref = ref[MATCH_KEYS + ["_exact_value", "_exact_lb", "_exact_ub", "_exact_hash"]]
    if "seed" not in df:
        df["seed"] = np.nan
    df["_seed_key"] = df["seed"].fillna(0)
    keys = [k if k != "seed" else "_seed_key" for k in MATCH_KEYS]
    merged = df.merge(ref.rename(columns={"seed": "_seed_key"}), on=keys, how="left").drop(columns="_seed_key")

    # Rapprochement par empreinte, prioritaire : il ne dépend ni du dossier ni du numéro
    if "instance_hash" in merged:
        by_hash = ref.dropna(subset=["_exact_hash"]).drop_duplicates("_exact_hash").set_index("_exact_hash")
        h = merged["instance_hash"]
        use = h.notna() & h.isin(by_hash.index) & (merged["_exact_hash"] != h)
        for col in ("_exact_value", "_exact_lb", "_exact_ub"):
            merged.loc[use, col] = h[use].map(by_hash[col])
        merged.loc[use, "_exact_hash"] = h[use]

    has_ref = merged["_exact_lb"].notna() | merged["_exact_ub"].notna()
    both = merged["instance_hash"].notna() & merged["_exact_hash"].notna() \
        if "instance_hash" in merged else pd.Series(False, index=merged.index)
    same = ~both | (merged["instance_hash"] == merged["_exact_hash"]) \
        if "instance_hash" in merged else pd.Series(True, index=merged.index)
    merged.loc[has_ref & both, "same_instance"] = np.where(same[has_ref & both], "oui", "NON")
    merged.loc[has_ref & ~both, "same_instance"] = "non vérifiable"

    ok = has_ref & same
    v = merged["best_value"]
    merged.loc[ok, "exact_value"] = merged.loc[ok, "_exact_value"]
    merged.loc[ok, "ratio_to_exact"] = v[ok] / merged.loc[ok, "_exact_value"]
    merged.loc[ok, "exact_lower_bound"] = merged.loc[ok, "_exact_lb"]
    merged.loc[ok, "exact_upper_bound"] = merged.loc[ok, "_exact_ub"]
    pos_lb = ok & (merged["_exact_lb"] > 0)
    merged.loc[pos_lb, "ratio_bound_high"] = v[pos_lb] / merged.loc[pos_lb, "_exact_lb"]
    pos_ub = ok & (merged["_exact_ub"] > 0)
    # Le vrai ratio vaut au moins 1 : on ne garde la borne que si elle apporte une information
    merged.loc[pos_ub, "ratio_bound_low"] = np.maximum(v[pos_ub] / merged.loc[pos_ub, "_exact_ub"], 1.0)
    return merged.drop(columns=["_exact_value", "_exact_lb", "_exact_ub", "_exact_hash"])


def _natural_key(value):
    """Tri 'naturel' : instance 2 avant instance 10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(value))]


def sort_results(df):
    keys = [k for k in CONFIG_KEYS + ["seed"] if k in df.columns]
    df = df.copy()
    df["_inst_order"] = df["instance"].map(_natural_key).map(
        lambda parts: tuple((0, p, "") if isinstance(p, int) else (1, 0, p) for p in parts))
    sort_keys = keys + ["_inst_order"]
    if "instance_tag" in df.columns:   # familles dans l'ordre uniform, double_uniform, heterogene
        df["_fam_order"] = df["instance_tag"].map(family_order)
        sort_keys = ["_fam_order"] + [k for k in sort_keys if k != "instance_tag"]
    df = df.sort_values(sort_keys, na_position="first").drop(
        columns=[c for c in ("_inst_order", "_fam_order") if c in df.columns])
    return df.reset_index(drop=True)


def _groups(df):
    """Regroupement par configuration, en gardant les clés vides (delta/eps sans objet)."""
    return df.groupby(CONFIG_KEYS, sort=True, dropna=False)


# ---------------------------------------------------------------------------
# Résumés
# ---------------------------------------------------------------------------

def _first(g, col):
    return g[col].iloc[0] if col in g and g[col].notna().any() else np.nan


def summarize(df, nb_instances=None):
    """Une ligne par configuration avec les statistiques sur les instances."""
    rows = []
    for key, g in _groups(df):
        t, v = g["time_s"], g["best_value"]
        row = dict(zip(CONFIG_KEYS, key))
        row.update({
            "Nb instances prévues": max(nb_instances, len(g)) if nb_instances else np.nan,
            "Nb instances": len(g),
            "Nb non démarrées": max(nb_instances - len(g), 0) if nb_instances else np.nan,
            "Nb terminées": int((g["status"] == "completed").sum()),
            "Nb timeout": int((g["status"] == "timeout").sum()),
            "Autre statut": int((~g["status"].isin(["completed", "timeout"])).sum()),
            "Valeur OWA moy.": v.mean(),
            "Valeur OWA méd.": v.median(),
            "Valeur OWA min": v.min(),
            "Valeur OWA max": v.max(),
            "Temps moy. (s)": t.mean(),
            "Temps méd. (s)": t.median(),
            "Temps écart-type (s)": t.std(ddof=1) if len(g) > 1 else np.nan,
            "Temps min (s)": t.min(),
            "Temps max (s)": t.max(),
            "Temps cumulé (s)": t.sum(),
        })
        r = g["ratio_to_exact"]
        row.update({
            "Nb instances avec exact": int(r.notna().sum()),
            "Ratio / exact moy.": r.mean(),
            "Ratio / exact max": r.max(),
            "Nb ratio = 1": int(np.isclose(r.dropna(), 1.0).sum()),
            "Empreinte ≠ exact": int((g["same_instance"] == "NON").sum()),
        })
        # Bornes garanties sur le ratio, y compris quand l'exact n'a pas fini
        rh, rl = g["ratio_bound_high"], g["ratio_bound_low"]
        row.update({
            "Nb instances avec borne": int(rh.notna().sum()),
            "Ratio ≤ (garanti) moy.": rh.mean(),
            "Ratio ≤ (garanti) max": rh.max(),
            "Ratio ≥ moy.": rl.mean(),
        })
        for col, label in (("num_t", "Nb vecteurs t"), ("nb_sols", "Nb solutions distinctes"),
                           ("mip_gap", "Gap MIP")):
            if col in g and g[col].notna().any():
                row[f"{label} moy."] = g[col].mean()
                row[f"{label} max"] = g[col].max()
        for col in GEN_COLS:
            row[RAW_LABELS[col]] = _first(g, col)
        row["p (|POS|)"] = _first(g, "p")
        row["Garantie (1+δ)(1+2ε)"] = _first(g, "guarantee")
        row["Budget total (s)"] = _first(g, "time_limit_total_s")
        row["Nb workers"] = _first(g, "n_workers")
        rows.append(row)

    summary = pd.DataFrame(rows).dropna(axis=1, how="all")
    # Ordre : génération des coûts, poids, méthode de base (exact, min-somme, Chen, Min-Lorenz)
    # et ses paramètres, n, puis la version avec warm start juste avant celle sans :
    # pour chaque n, les deux versions d'une méthode sont sur deux lignes consécutives.
    method_rank = {"exact": 0, "min_sum": 1, "min_lorenz": 3, "min_lorenz_v2": 4}
    base = summary["method"].map(base_method)
    order = pd.DataFrame({
        "f": summary["instance_tag"].map(family_order),
        "w": summary["w_type"].astype(str),
        "n": summary["n"],
        "m": base.map(lambda m: method_rank.get(m, 2 if str(m).startswith(CHEN_PREFIX) else 9)),
        "name": base.astype(str),
        "d": summary["delta"].astype(float).fillna(-1) if "delta" in summary else -1,
        "e": summary["eps"].astype(float).fillna(-1) if "eps" in summary else -1,
        "cold": ~summary["method"].map(is_warm_start),
    })
    summary = summary.loc[order.sort_values(["f", "w", "m", "name", "d", "e", "n", "cold"]).index
                          ].reset_index(drop=True)
    return summary.rename(columns={k: RAW_LABELS[k] for k in CONFIG_KEYS})


# ---------------------------------------------------------------------------
# Écriture Excel
# ---------------------------------------------------------------------------

def _config_name(method, instance_tag, w_type, n, delta, eps):
    parts = [str(method), f"n{int(n)}"]
    if pd.notna(delta):
        parts.append(f"delta{delta}")
    if pd.notna(eps):
        parts.append(f"eps{eps}")
    parts.append(str(w_type))
    if pd.notna(instance_tag) and str(instance_tag) != DEFAULT_TAG:
        parts.append(str(instance_tag).replace("/", "-"))
    return "_".join(parts)


def _format_sheet(ws, highlight_col=None, highlight_value="timeout"):
    """Police Arial, en-tête en gras, volets figés, filtres, largeurs et formats numériques."""
    headers = [c.value for c in ws[1]]
    for cell in ws[1]:
        cell.font = Font(name=FONT, bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32

    hl_idx = headers.index(highlight_col) + 1 if highlight_col in headers else None

    for row in ws.iter_rows(min_row=2):
        fill = TIMEOUT_FILL if hl_idx and row[hl_idx - 1].value == highlight_value else None
        for cell, header in zip(row, headers):
            cell.font = Font(name=FONT)
            if fill:
                cell.fill = fill
            if isinstance(cell.value, float):
                h = str(header)
                if "Temps" in h or "Budget" in h:
                    cell.number_format = "0.00"
                elif "Garantie" in h or "Ratio" in h or "Gap" in h:
                    cell.number_format = "0.0000"
                else:
                    cell.number_format = "#,##0.00"

    for j, header in enumerate(headers, start=1):
        values = [str(header)] + [str(c.value) for c in ws[get_column_letter(j)][1:] if c.value is not None]
        width = min(max(len(s) for s in values) + 2, 45)
        ws.column_dimensions[get_column_letter(j)].width = max(width, 10)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


WARM_FILL = PatternFill("solid", fgColor="BDD7EE")     # lignes avec warm start (bleu clair)
SEP_N = Side(style="thin", color="808080")              # entre deux valeurs de n
SEP_METHOD = Side(style="medium", color="000000")       # entre deux méthodes
SEP_BLOCK = Side(style="thick", color="000000")         # entre deux (génération, poids)


def _style_summary(ws):
    """
    Résumé : lignes avec warm start sur fond bleu clair (juste au-dessus de la même méthode
    sans warm start), trait fin entre deux valeurs de n, trait moyen entre deux méthodes,
    trait épais quand la génération des coûts ou les poids changent.
    """
    headers = [c.value for c in ws[1]]
    col = {k: headers.index(RAW_LABELS[k]) for k in ("method", "instance_tag", "w_type", "delta", "eps")
           if RAW_LABELS[k] in headers}
    if "method" not in col:
        return

    def key(row, keys):
        return tuple(row[col[k]].value for k in keys if k in col)

    def base_key(row):
        return (base_method(row[col["method"]].value), *key(row, ("delta", "eps")))

    n_col = headers.index(RAW_LABELS["n"]) if RAW_LABELS["n"] in headers else None
    rows = list(ws.iter_rows(min_row=2))
    for i, row in enumerate(rows):
        if is_warm_start(row[col["method"]].value):
            for cell in row:
                cell.fill = WARM_FILL
        if i + 1 == len(rows):
            break
        nxt = rows[i + 1]
        if key(row, ("instance_tag", "w_type")) != key(nxt, ("instance_tag", "w_type")):
            side = SEP_BLOCK
        elif base_key(row) != base_key(nxt):
            side = SEP_METHOD
        elif n_col is not None and row[n_col].value != nxt[n_col].value:
            side = SEP_N
        else:
            continue
        for cell in row:
            cell.border = Border(bottom=side)


def _write_excel(sheets, path, highlight_col=None, style=None):
    """sheets : dict {nom_onglet: DataFrame} ; style : fonction appliquée à chaque onglet."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    wb = load_workbook(path)
    for ws in wb.worksheets:
        _format_sheet(ws, highlight_col=highlight_col)
        if style:
            style(ws)
    wb.save(path)
    return path


def export_raw(df, out_dir="../results/excel/raw", include_assignment=True):
    """Un fichier Excel par configuration, une ligne par instance."""
    paths = []
    for key, g in _groups(df):
        cols = [c for c in RAW_LABELS if c in g.columns
                and (g[c].notna() & (g[c].astype(str) != "")).any()]
        if not include_assignment and "assignment" in cols:
            cols.remove("assignment")
        frame = g[cols].rename(columns=RAW_LABELS)
        path = os.path.join(out_dir, f"raw_{_config_name(*key)}.xlsx")
        paths.append(_write_excel({"Instances": frame}, path, highlight_col=RAW_LABELS["status"]))
    return paths


def _sheet_name(tag, w_type, existing):
    """Nom d'onglet Excel (31 caractères max, sans []:*?/\\) unique pour (famille, poids)."""
    p = parse_instance_tag(tag)
    short = {"uniform": "unif", "double_uniform": "dunif", "heterogene": "hetero"}.get(
        p["gen_inst"], str(p["gen_inst"]))
    if p["gen_inst"] == "double_uniform" and pd.notna(p["coef"]):
        short += f" c{p['coef']:g}"
    elif p["gen_inst"] == "heterogene":
        short += f" f{p['factors']} p{p['prop']}"
    elif p["gen_inst"] == "2_aff" and pd.notna(p["k_heavy"]):
        short = f"2aff k{int(p['k_heavy'])}"
    elif p["gen_inst"] == "norta" and pd.notna(p["norta_rho"]):
        short = f"norta {p['norta_rho']:g}-{p['norta_rho_col']:g} a{p['norta_alpha']:g}"
    w = str(w_type).replace("_weights", "")
    name = f"{w} - {short}"        # le type de poids d'abord : c'est la partie courte
    for ch in '[]:*?/\\':
        name = name.replace(ch, "-")
    name = name[:31]
    base, k = name, 2
    while name in existing:
        suffix = f" ({k})"
        name = base[:31 - len(suffix)] + suffix
        k += 1
    return name


def export_summary(df, out_path="../results/excel/summary_all.xlsx", per_config_dir=None,
                   nb_instances=30):
    """
    Résumé global (une ligne par configuration), avec un onglet par type de poids
    s'il y en a plusieurs. Avec per_config_dir, écrit aussi un résumé par configuration.
    """
    summary = summarize(df, nb_instances)
    sheets = {"Toutes configurations": summary}
    fam, wl = RAW_LABELS["instance_tag"], RAW_LABELS["w_type"]
    combos = summary[[fam, wl]].drop_duplicates()
    if len(combos) > 1:   # un onglet par (génération des coûts, poids)
        combos = sorted(combos.itertuples(index=False, name=None),
                        key=lambda c: (family_order(c[0]), str(c[1])))
        for tag, w_type in combos:
            g = summary[(summary[fam] == tag) & (summary[wl] == w_type)]
            sheets[_sheet_name(tag, w_type, sheets)] = g
    paths = [_write_excel(sheets, out_path, style=_style_summary)]

    if per_config_dir:
        labels = [RAW_LABELS[k] for k in CONFIG_KEYS]
        for _, row in summary.iterrows():
            name = _config_name(*(row.get(l, np.nan) for l in labels))
            vertical = row.dropna().reset_index()
            vertical.columns = ["Indicateur", "Valeur"]
            path = os.path.join(per_config_dir, f"summary_{name}.xlsx")
            paths.append(_write_excel({"Résumé": vertical}, path))
    return paths


def export_all(results_dir="../results/assignment", out_dir="../results/excel", nb_instances=30,
               summary_per_config=False, include_assignment=True, exact_dir=None):
    exact = load_exact_results(exact_dir) if exact_dir else None
    df = load_results(results_dir, exact=exact)
    raw = export_raw(df, os.path.join(out_dir, "raw"), include_assignment=include_assignment)
    summ = export_summary(df, os.path.join(out_dir, "summary_all.xlsx"), nb_instances=nb_instances,
                          per_config_dir=os.path.join(out_dir, "summary") if summary_per_config else None)
    print(f"{len(df)} ligne(s) lue(s), {_groups(df).ngroups} configuration(s)")
    print(f"{len(raw)} fichier(s) brut(s) dans {os.path.join(out_dir, 'raw')}")
    print(f"Résumé(s) : {', '.join(summ)}")
    mismatch = int((df["same_instance"] == "NON").sum())
    if mismatch:
        print(f"ATTENTION : {mismatch} ligne(s) dont l'empreinte diffère de celle de l'exact "
              f"(ratio non calculé) — voir la colonne « Même instance que l'exact »")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export des résultats vers Excel")
    parser.add_argument("--results-dir", nargs="+", default=["../results/assignment"],
                        help="un ou plusieurs dossiers de résultats, lus récursivement")
    parser.add_argument("--out-dir", default="../results/excel")
    parser.add_argument("--summary-per-config", action="store_true",
                        help="écrit aussi un fichier de résumé par configuration")
    parser.add_argument("--nb-instances", type=int, default=30,
                        help="instances prévues par configuration ; 0 : celles trouvées")
    parser.add_argument("--no-assignment", action="store_true",
                        help="n'inclut pas la colonne d'affectation dans les fichiers bruts")
    parser.add_argument("--exact-dir", nargs="+", default=None,
                        help="dossier des résultats exacts, s'ils ne sont pas dans --results-dir")
    args = parser.parse_args()

    export_all(args.results_dir, args.out_dir, exact_dir=args.exact_dir, summary_per_config=args.summary_per_config,
               include_assignment=not args.no_assignment, nb_instances=args.nb_instances or None)
