import numpy as np
from tools import *
from tools import PMR_OWA_Solver
import random
from copy import deepcopy
import time
import pandas as pd
import argparse
import os


from tools import get_sols_min_sum_v2
from instance_generator import (COEF, FACTORS, GEN_INST, K_HEAVY, NORTA_ALPHA, NORTA_RHO,
                                NORTA_RHO_COL, PROP, generate_instances_by_type, instance_tag)
from instance_store import instance_fingerprint
from export_results import load_exact_results

# Source des solutions candidates X : seuils de Min-Lorenz v1 (max(c, t)) ou v2 (max(c - t, 0))
X_METHODS = {"v1": get_sols_min_sum, "v2": get_sols_min_sum_v2}
VARIANTS = ['no_filter', 'k_sum_no_del', 'k_sum_del']


def _upsert_parquet(row, parquet_path, key_cols):
    """Ajoute une ligne au fichier Parquet ; une ligne de meme cle (key_cols) est remplacee."""
    df_new = pd.DataFrame([row])
    if os.path.exists(parquet_path):
        df_old = pd.read_parquet(parquet_path)
        df_new = (pd.concat([df_old, df_new], ignore_index=True)
                    .drop_duplicates(subset=key_cols, keep="last")
                    .sort_values(by=key_cols)
                    .reset_index(drop=True))
    tmp_path = f"{parquet_path}.tmp{os.getpid()}"
    df_new.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, parquet_path)      # ecriture atomique : pas de fichier corrompu si le job est tue


def load_exact_reference(exact_dirs):
    """Optimums exacts des fichiers de resultats actuels (exact_n*.csv, exact_warm_start_n*.csv) :
    deux dictionnaires, par empreinte d'instance et par (famille, poids, n, graine, instance)."""
    if not exact_dirs:
        return {}, {}
    try:
        ref = load_exact_results(exact_dirs)
    except FileNotFoundError as e:
        print(f"ATTENTION : pas de resultats exacts ({e}) -- ratios non calcules")
        return {}, {}
    by_hash = (ref.dropna(subset=["instance_hash"]).drop_duplicates("instance_hash")
                  .set_index("instance_hash")["exact_value"].to_dict())
    by_key = ref.set_index(["instance_tag", "w_type", "n", "seed", "instance"])["exact_value"].to_dict()
    return by_hash, by_key


def exact_value_for(C, W, tag, w_type, n, seed, instance, by_hash, by_key):
    """Optimum exact de l'instance (par empreinte, sinon par numero), NaN s'il n'est pas connu."""
    v = by_hash.get(instance_fingerprint(C, W))
    if v is None:
        v = by_key.get((tag, w_type, n, seed, instance))
    return np.nan if v is None else float(v)



class TimeBudget:
    """
    Manages two independent time budgets:
    1. Setup time (compute_solution_sets_once)
    2. Per-variant elicitation time (tracked individually per variant and n)
    """
    
    def __init__(self, setup_limit_seconds=1800.0, variant_limit_seconds=1800.0, nb_instances=30):
        """
        Parameters:
        -----------
        setup_limit_seconds : float
            Max time allowed for setup (compute_solution_sets_once) per n.
            If exceeded, skip all variants for this n.
        
        variant_limit_seconds : float
            Max time allowed per instance for each variant.
            Total budget per variant = variant_limit_seconds × nb_instances.
        
        nb_instances : int
            Number of instances to run (used to compute total budget).
        """
        self.setup_limit = setup_limit_seconds
        self.variant_limit = variant_limit_seconds
        self.nb_instances = nb_instances
        
        # Setup tracking
        self.setup_time = {}  # (n) -> total setup time for this n
        self.setup_stopped = {}  # (n) -> bool (setup exceeded for this n)
        
        # Per-variant tracking
        self.variant_time = {}  # (variant, n) -> total elapsed time
        self.variant_count = {}  # (variant, n) -> number of instances completed
        self.variant_stopped = {}  # (variant, n) -> bool (budget exceeded)

    @property
    def setup_total_budget(self):
        """Budget cumule de setup sur les nb_instances d'un n"""
        return self.setup_limit * self.nb_instances
    
    @property
    def variant_total_budget(self):
        """Total time budget for a single variant = variant_limit × nb_instances"""
        return self.variant_limit * self.nb_instances
    
    # ============ SETUP ============
    
    def should_compute_setup(self, n):
        """Check if setup has already been computed and budget checked for this n."""
        return n not in self.setup_stopped
    
    def record_setup(self, n, elapsed_time):
        """Record setup time for n. Returns True if within budget, False if exceeded."""
        if n not in self.setup_time:
            self.setup_time[n] = 0.0
        
        self.setup_time[n] += elapsed_time
        
        if self.setup_time[n] > self.setup_total_budget:
            self.setup_stopped[n] = True
            return False  # Exceeded
        else:
            return True  # OK
        
    def preload(self, n, df_done):
        """Initialise les compteurs a partir de lignes deja sauvegardees (reprise apres kill)."""
        if df_done is None or len(df_done) == 0:
            return
        if "setup_time" in df_done.columns:
            t = df_done["setup_time"].dropna().sum()
            if t > 0:
                self.record_setup(n, float(t))
        for v in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
            lab = f"min_sum_{v}"
            col = f"{lab}_time"
            if col in df_done.columns:
                vals = df_done[col].dropna()
                if len(vals) > 0:
                    key = (lab, n)
                    self.variant_time[key] = float(vals.sum())
                    self.variant_count[key] = int(len(vals))
                    if self.variant_time[key] > self.variant_total_budget:
                        self.variant_stopped[key] = True
    
    def is_setup_stopped(self, n):
        """Check if setup budget exceeded for this n."""
        return self.setup_stopped.get(n, False)
    
    def get_setup_time(self, n):
        """Get total setup time for this n."""
        return self.setup_time.get(n, 0.0)
    
    # ============ PER-VARIANT ============
    
    def should_run_instance(self, variant, n, instance_idx):
        """
        Check if we should run this variant for this n and instance.
        Returns False if:
        - Variant budget exceeded for (variant, n)
        - Setup exceeded for n
        """
        if self.is_setup_stopped(n):
            return False
        
        return not self.variant_stopped.get((variant, n), False)
    
    def record_variant(self, variant, n, elapsed_time):
        """
        Record elapsed time for variant on instance.
        Returns True if within budget, False if exceeded.
        """
        key = (variant, n)
        
        if key not in self.variant_time:
            self.variant_time[key] = 0.0
            self.variant_count[key] = 0
        
        self.variant_time[key] += elapsed_time
        self.variant_count[key] += 1
        
        if self.variant_time[key] > self.variant_total_budget:
            self.variant_stopped[key] = True
            return False  # Exceeded
        else:
            return True  # OK
    
    def is_variant_stopped(self, variant, n):
        """Check if variant budget exceeded for this (variant, n)."""
        return self.variant_stopped.get((variant, n), False)
    
    def get_variant_total_time(self, variant, n):
        """Get total time spent on this variant for this n."""
        return self.variant_time.get((variant, n), 0.0)
    
    def get_variant_count(self, variant, n):
        """Get number of instances completed for this variant at this n."""
        return self.variant_count.get((variant, n), 0)
    
    def get_variant_avg_time(self, variant, n):
        """Get average time per instance for this variant at this n."""
        key = (variant, n)
        count = self.variant_count.get(key, 0)
        if count == 0:
            return None
        return self.variant_time.get(key, 0.0) / count
    
    # ============ SUMMARY ============
    
    def print_summary(self, n):
        """Print budget summary for this n."""
        print(f"\n[BUDGET SUMMARY] n={n}")
        
        # Setup
        setup_time = self.get_setup_time(n)
        setup_ok = "✓" if setup_time <= self.setup_limit else "✗"
        print(f"  Setup: {setup_time:.1f}s / {self.setup_limit:.1f}s {setup_ok}")
        
        # Per-variant
        for v in VARIANTS:
            variant = f"min_sum_{v}"
            key = (variant, n)
            if key in self.variant_time:
                total = self.get_variant_total_time(variant, n)
                count = self.get_variant_count(variant, n)
                avg = self.get_variant_avg_time(variant, n)
                budget = self.variant_total_budget
                ok = "✓" if total <= budget else "✗"
                print(f"  {variant}: {total:.1f}s / {budget:.1f}s "
                      f"({count} instances, avg={avg:.1f}s/inst) {ok}")
            else:
                print(f"  {variant}: (not run)")





def compute_agreg(x, VECT_AGREG, fct):
    '''
    Computes the aggregation of a cost vector x according to the DM's preferences represented by VECT_AGREG and the specified aggregation function fct.
    
    :param x: Cost vector
    :param VECT_AGREG: Weight vector representing the DM's preferences
    :param fct: Aggregation function to use ("WS" or "OWA")
    :return: Aggregated value
    '''
    if fct == "WS":
        return np.sum(x*VECT_AGREG)
    elif fct == "OWA":
        x_ = deepcopy(x)
        x_ = np.sort(x_)[::-1]  # Sort in descending order
        return np.sum(x_*VECT_AGREG)
    else:
        print(f"Aggregation function '{fct}' not available.")



def compare(x, y, VECT_AGREG, fct):
    '''
    Returns True if cost vector x is preferred to cost vector y according to the DM's preferences, False otherwise.
    
    :param x: Cost vector of alternative x
    :param y: Cost vector of alternative y
    :param VECT_AGREG: Weight vector representing the DM's preferences
    :param fct: Aggregation function to use ("WS" or "OWA")
    '''
    x = np.array(x)
    y = np.array(y)
    x_value = compute_agreg(x, VECT_AGREG, fct)
    y_value = compute_agreg(y, VECT_AGREG, fct)
    return float(x_value) <= float(y_value)



def compute_solution_sets_once(cost_matrix, x_method="v1"):
    """
    Calcule UNE SEULE FOIS tous les ensembles de solutions.
    
    Returns:
    --------
    dict with keys:
    - 'X_raw' : ensemble brut (get_sols_min_sum)
    - 'X_unique' : après unique_solutions()
    - 'X_no_filter' : identique à X_unique (pas de filtre)
    - 'X_k_sum' : solutions non-dominées par k-sums (filtre statique)
    - 'times' : dict avec les temps de calcul
    """
    start_total = time.time()
    
    # Étape 1 : Calculer les solutions min-sum
    start = time.time()
    X = X_METHODS[x_method](cost_matrix)
    time_minsum = time.time() - start
    X_raw = X
    
    # Étape 2 : Dédupliquer
    X = unique_solutions(X)
    X_unique = X
    
    # Étape 3 : Calculer le filtre k-sums
    start = time.time()
    X_k_sum = get_sols_min_lorenz(cost_matrix, X_unique)
    time_ksum_filter = time.time() - start
    
    time_total = time.time() - start_total
    
    times = {
        'minsum_computation': time_minsum,
        'ksum_filtering': time_ksum_filter,
        'total_setup': time_total,
    }
    
    return {
        'X_raw': X_raw,
        'X_unique': X_unique,
        'X_no_filter': X_unique,
        'X_k_sum': X_k_sum,
        'times': times,
    }



def run_elicitation_variant(cost_matrix, VECT_AGREG, X_dict, variant_name, 
                            threshold, fct=PMR_OWA_Solver, delete_sols=False, prune=True, rng_seed=None):
    """
    Runs the elicitation process for a specific variant of the min_sum method.
    
    variant_name : 'no_filter', 'k_sum_no_del', 'k_sum_del'
    Returns:
    --------
    dict with keys:
    - 'time_elicitation': float
    - 'nb_q': int
    - 'best_sol': Assignment
    - 'best_sol_value': float
    - 'nb_sols_raw': int
    - 'nb_sols_final': int
    """
    # Choisir l'ensemble
    if variant_name == 'no_filter':
        X = deepcopy(X_dict['X_no_filter'])
    elif variant_name == 'k_sum_no_del':
        X = deepcopy(X_dict['X_k_sum'])
    elif variant_name == 'k_sum_del':
        X = deepcopy(X_dict['X_k_sum'])
    else:
        raise ValueError(f"Unknown variant: {variant_name}")
    
    nb_sols_raw = len(X_dict['X_raw'])
    p = np.shape(X[0].assignment)[0]

    if rng_seed is not None:
        random.seed(rng_seed)   # memes questions d'une execution a l'autre
    
    # Lancer l'élicitation
    start_time = time.time()
    solver = PMR_OWA_Solver(p)
    nb_q, best_sol_value, best_sol = css_threshold(
        VECT_AGREG, X, solver, threshold, fct="OWA", 
        delete_sols=(variant_name == 'k_sum_del'), 
        prune=prune
    )
    elapsed_time = time.time() - start_time
    nb_sols_final = len(X)
    
    return {
        'time_elicitation': elapsed_time,
        'nb_q': nb_q,
        'best_sol': best_sol,
        'best_sol_value': best_sol_value,
        'nb_sols_raw': nb_sols_raw,
        'nb_sols_final': nb_sols_final,
    }



def css_threshold(VECT_AGREG, X, funct, threshold, fct="OWA", hypothesis=None, delete_sols=False, prune=True):
    '''
    Computes the number of questions needed to have the MMR below a certain 
    threshold with the CSS method.
    Input: - VECT_AGREG(array): weight vector to simulate the DM's answers
           - X(list(array)): list of alternatives (assignments)
           - funct: function to call to compute pairwise max regret
           - threshold(float): MMR threshold
    Output: nb_q(int): number of questions, sol_obj_value(float): value of best solution found, res_x(Assignment): alternative that minimizes the max regret'''
    nb_q = 0
    P = []
    nb_sol = len(X)

    mmr, res_x, res_x_y = MMR(X, funct, P, hypothesis, delete_sols, prune)
    EPS_NUM = 1e-9

    while mmr > threshold + EPS_NUM:
        nb_q += 1
        if nb_q > nb_sol:
            print("Warning: number of questions exceeds number of solutions.")
            break
        nb_x = len(res_x)
        id = random.randint(0, nb_x-1)
        x_star = res_x[id]
        y_star = random.choice(res_x_y[id])
        if compare(x_star.costs, y_star.costs, VECT_AGREG, fct):
            P.append((x_star, y_star))
        else:
            P.append((y_star, x_star))
        mmr, res_x, res_x_y = MMR(X, funct, P, hypothesis, delete_sols, prune)

    sol_obj_value = compute_agreg(res_x[0].costs, VECT_AGREG, fct)
    
    return int(nb_q), sol_obj_value, res_x[0]



def print_preferences(P):
    for p in P:
        x, y = p 
        print(f"({x.id}, {y.id})")



def css(VECT_AGREG, X, funct, nb_q, fct="OWA"):
    '''
    Computes the MMR after an nb_q number of questions with the CSS method.
    Input: - VECT_AGREG(array): weight vector to simulate the DM's answers
           - X(list(array)): list of alternatives
           - funct: function to call to compute pairwise max regret
           - nb_q(int): number of questions asked
           - fct(string): aggregation type ("OWA" ou "WS"), passe explicitement
    Output: mmr: minimax regret after nb_q questions'''
    i = 0
    P = []

    mmr, res_x, res_x_y = MMR(X, funct, P)

    while i < nb_q:
        i += 1
        nb_x = len(res_x)
        id = random.randint(0,nb_x-1)
        x_star = res_x[id]
        y_star = random.choice(res_x_y[id])
        if compare(x_star.costs, y_star.costs, VECT_AGREG, fct):
            P.append((x_star, y_star))
        else:
            P.append((y_star, x_star))
        mmr, res_x, res_x_y = MMR(X, funct, P)

    return mmr



def variant_suffix(filter_dominated=None, delete_sols=False):
    """Suffixe ajoute au label x_method (et au nom de fichier de sortie) pour que
    les variantes de reduction de X ne s'ecrasent pas entre elles."""
    s = ""
    if filter_dominated == "componentwise":
        s += "_domc"
    elif filter_dominated == "lorenz":
        s += "_doml"
    if delete_sols:
        s += "_del"
    return s


def run_min_sum_elicitation(cost_matrix, VECT_AGREG, threshold, fct=PMR_OWA, compute_X_method=get_sols_min_sum,
                            filter_dominated=None, delete_sols=False, prune=True):
    """
    Runs the elicitation process using the min_sum method.
    Returns the time taken, number of questions asked, and the best solution found.
    Inputs:
    - cost_matrix(array): The cost matrix for the assignment problem.
    - VECT_AGREG(array): The weight vector for the DM's preferences.
    - threshold(float): The MMR threshold.
    - fct(string): The aggregation function to use.
    Outputs:
    - elapsed_time(float): Time taken for the elicitation process.
    - nb_q(int): Number of questions asked to reach the threshold.
    - best_sol(Assignment): The best solution found.
    - best_sol_value(float): The OWA value of the best solution found.
    - nb_sols_raw(int): |X| as returned by compute_X_method.
    - nb_sols_filtered(int): |X| after the static dominance filter (= raw if none).
    - nb_sols_final(int): |X| at the end of the elicitation (after dynamic deletions).
    """
    start_time = time.time()

    # Get the set of solutions X using the min-sum method
    X = compute_X_method(cost_matrix)
    nb_sols_raw = len(X)
    X = unique_solutions(X)  # jamais deux fois la meme solution (ni deux solutions equivalentes)
    if filter_dominated is not None:
        X = remove_dominated(X, lorenz=(filter_dominated == "lorenz"))
    nb_sols_filtered = len(X)
    p = np.shape(X[0].assignment)[0]  # number of criteria
    #print(f"Number of solutions (min_sum): {len(X)}")

    # Compute the best solution using the min_sum method
    solver = PMR_OWA_Solver(p)
    nb_q, best_sol_value, best_sol = css_threshold(VECT_AGREG, X, solver, threshold, fct="OWA", delete_sols=delete_sols, prune=prune)
    nb_sols_final = len(X)  # X a pu etre reduit en place si delete_sols=True
    
    elapsed_time = time.time() - start_time
    
    return elapsed_time, nb_q, best_sol, best_sol_value, nb_sols_raw, nb_sols_filtered, nb_sols_final


# --------------------------------------
# Best solution
# --------------------------------------

def best_solution(X, VECT_AGREG, fct):
    best_agr = compute_agreg(X[0], VECT_AGREG, fct)
    best_sol = X[0]
    for x in X:
        cax = compute_agreg(x, VECT_AGREG, fct)
        if cax > best_agr:
            best_sol = x
            best_agr = cax
    return best_sol, best_agr



def run_one_elicitation(cost_matrix, VECT_AGREG, n, instance, seed, fct, threshold, budget, w_type, variant="no filter",
                        methods=None, exact_cache_path=None, prune=True,
                        X_dict_precomputed=None):
    """
    Run elicitation for ONE instance and ONE variant (no filter, k_sum_no_del, k_sum_del) and optionally the exact method.
    Returns a dictionary with the results for this instance and variant.
    
    Parameters:
    -----------
    X_dict_precomputed : dict or None
        Pre-computed solution sets (from compute_solution_sets_once).
        If provided, skip setup and use these solutions.
    """
    if methods is None:
        methods = ["min_sum", "exact"]
    
    row = {
        "n": n, 
        "instance": instance, 
        "seed": seed, 
        "threshold": threshold,
        "w_type": w_type,
    }

    # --- Setup (if not precomputed) ---
    if "min_sum" in methods:
        # If X_dict_precomputed is provided, use it (setup already done)
        # Otherwise compute it now
        if X_dict_precomputed is None:
            X_dict = compute_solution_sets_once(cost_matrix)
        else:
            X_dict = X_dict_precomputed
        
        time_ksum_filter = X_dict['times']['ksum_filtering']
        
        # Run ONLY the requested variant (not all 3)
        # The outer loop in run_comparison_elicitation() calls this once per variant
        elicit_results = run_elicitation_variant(
            cost_matrix, VECT_AGREG, X_dict, variant, threshold, fct, 
            delete_sols=(variant == 'k_sum_del'), rng_seed=seed * 100_000 + instance,
            prune=True
        )
        
        variant_label = f"min_sum_{variant}"
        
        # Elicitation time (without k-sum filtering)
        time_variant = elicit_results['time_elicitation']
        
        # Add k-sum filtering time for the variants that use it
        if variant in ['k_sum_no_del', 'k_sum_del']:
            time_variant += time_ksum_filter
        
        row[f"{variant_label}_time"] = time_variant
        row[f"{variant_label}_nb_q"] = elicit_results['nb_q']
        row[f"{variant_label}_sol"] = elicit_results['best_sol'].assignment
        row[f"{variant_label}_value"] = elicit_results['best_sol_value']
        row["nb_sols_raw"] = elicit_results['nb_sols_raw']
        row[f"{variant_label}_nb_sols_final"] = elicit_results['nb_sols_final']
        
        # Track time budget for this specific variant
        budget.record_variant(variant_label, n, time_variant)
        
        # Set other variants to NaN (not run in this call)
        for other_variant in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
            if other_variant != variant:
                other_label = f"min_sum_{other_variant}"
                row[f"{other_label}_time"] = np.nan
                row[f"{other_label}_nb_q"] = np.nan
                row[f"{other_label}_sol"] = np.nan
                row[f"{other_label}_value"] = np.nan
                row[f"{other_label}_nb_sols_final"] = np.nan
    else:
        for variant in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
            variant_label = f"min_sum_{variant}"
            row[f"{variant_label}_time"] = np.nan
            row[f"{variant_label}_nb_q"] = np.nan
            row[f"{variant_label}_sol"] = np.nan
            row[f"{variant_label}_value"] = np.nan
            row[f"{variant_label}_nb_sols_final"] = np.nan
        row["nb_sols_raw"] = np.nan
 
    return row




def run_comparison_elicitation(
    n_values,
    w_type,
    nb_instances=30,
    seed=0,
    threshold=0,
    instance_start=0,
    instance_end=None,
    methods=None,
    fct=PMR_OWA,
    output_path=None,
    exact_cache_dir="../../results/",
    setup_limit_seconds=1800.0,     
    variant_limit_seconds=1800.0, 
    resume=True,
    gen_inst="uniform",
    gen_params=None,
    x_method="v1",
    exact_dirs=None,
):
    """
    Runs the elicitation comparison (for the three variants) for a set of n values and instances, and saves the results to a parquet file.
    """
    instance_end = nb_instances if instance_end is None else instance_end
    methods_to_run = list(methods) if methods is not None else ["min_sum", "exact"]
    budget = TimeBudget(setup_limit_seconds=setup_limit_seconds, variant_limit_seconds=variant_limit_seconds, nb_instances=nb_instances)

    gen_params = gen_params or {}
    tag = instance_tag(gen_inst, **gen_params)
    exact_by_hash, exact_by_key = load_exact_reference(exact_dirs if "exact" in methods_to_run else None)

    rows = []
    for n in n_values:
        if output_path is None:
            output_path = f"../results/assignment/elicitation/{tag}/elicitation_{x_method}_{w_type}.parquet"
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Same instances as min_lorenz.py and ordered_opt.py (all weight families)
        instances = generate_instances_by_type(gen_inst, n, nb_instances, w_type, seed, **gen_params)
        cost_matrices = [d["cost_matrix"] for d in instances]

        # ============ RESTART : instances already saved ============
        done_instances = set()
        if resume and os.path.exists(output_path):
            df_old = pd.read_parquet(output_path)
            df_old = df_old[(df_old["w_type"] == w_type) & (df_old["n"] == n) & (df_old["seed"] == seed)]
            for col, val in (("instance_tag", tag), ("x_method", x_method)):
                if col in df_old.columns:
                    df_old = df_old[df_old[col] == val]
            done_instances = set(int(x) for x in df_old["instance"])
            budget.preload(n, df_old)
            if done_instances:
                print(f"[n={n}] run again: {len(done_instances)} instances alerady run {sorted(done_instances)}")

        for i in range(instance_start, instance_end):
            if i in done_instances:
                print(f"[n={n}] instance {i}: already done, skip")
                continue
            W = instances[i]["W"]
            cost_matrix = cost_matrices[i]

            # ============ SETUP (ONCE PER INSTANCE) ============
            X_dict_precomputed = None
            elapsed_setup = np.nan
            if "min_sum" in methods_to_run:
                if budget.is_setup_stopped(n):
                    print(f"[n={n}] Setup budget exceeded -> remaining instances skipped")
                    break
                start_setup = time.time()
                X_dict_precomputed = compute_solution_sets_once(cost_matrix, x_method)
                elapsed_setup = time.time() - start_setup
                print(f"[n={n}] instance {i}: setup {elapsed_setup:.1f}s "
                      f"(cumul {budget.get_setup_time(n) + elapsed_setup:.0f}s / {budget.setup_total_budget:.0f}s)")
                budget.record_setup(n, elapsed_setup)

            row_accumulated = {
                "w_type": w_type,
                "instance_tag": tag,
                "gen_inst": gen_inst,
                "x_method": x_method,
                "n": n,
                "seed": seed,
                "instance": i,
                "threshold": threshold,
                "setup_time": elapsed_setup,
                "minsum_time": X_dict_precomputed['times']['minsum_computation'] if X_dict_precomputed is not None else np.nan,
                "ksum_filter_time": X_dict_precomputed['times']['ksum_filtering'] if X_dict_precomputed is not None else np.nan,
            }

            if "min_sum" not in methods_to_run:
                # Fill with NaN for all min_sum variants
                for variant in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
                    variant_label = f"min_sum_{variant}"
                    row_accumulated[f"{variant_label}_time"] = np.nan
                    row_accumulated[f"{variant_label}_nb_q"] = np.nan
                    row_accumulated[f"{variant_label}_sol"] = np.nan
                    row_accumulated[f"{variant_label}_value"] = np.nan
                    row_accumulated[f"{variant_label}_nb_sols_final"] = np.nan
            else:
                # For each variant
                for variant in ['no_filter', 'k_sum_no_del', 'k_sum_del']:
                    print(f"    {variant}...", end="", flush=True)
                    variant_label = f"min_sum_{variant}"
                    
                    if not budget.should_run_instance(variant_label, n, i):
                        print(f" SKIPPED")
                        # ← Fill with NaN for this variant
                        row_accumulated[f"{variant_label}_time"] = np.nan
                        row_accumulated[f"{variant_label}_nb_q"] = np.nan
                        row_accumulated[f"{variant_label}_sol"] = np.nan
                        row_accumulated[f"{variant_label}_value"] = np.nan
                        row_accumulated[f"{variant_label}_nb_sols_final"] = np.nan
                        continue
                    
                    # Run elicitation for this variant
                    row = run_one_elicitation(
                        cost_matrix, W, n, i, seed, fct, threshold, budget, w_type,
                        variant=variant,
                        methods=methods,
                        X_dict_precomputed=X_dict_precomputed)
                    
                    # ← Accumulate results for this variant
                    row_accumulated[f"{variant_label}_time"] = row.get(f"{variant_label}_time", np.nan)
                    row_accumulated[f"{variant_label}_nb_q"] = row.get(f"{variant_label}_nb_q", np.nan)
                    row_accumulated[f"{variant_label}_sol"] = row.get(f"{variant_label}_sol", np.nan)
                    row_accumulated[f"{variant_label}_value"] = row.get(f"{variant_label}_value", np.nan)
                    row_accumulated[f"{variant_label}_nb_sols_final"] = row.get(f"{variant_label}_nb_sols_final", np.nan)
                    row_accumulated["nb_sols_raw"] = row.get("nb_sols_raw", np.nan)
                    print(f" OK")

            # Exact : optimum lu dans les resultats actuels, puis ratio de chaque variante
            exact_value = (exact_value_for(cost_matrix, W, tag, w_type, n, seed, i, exact_by_hash, exact_by_key)
                           if "exact" in methods_to_run else np.nan)
            row_accumulated["exact_value"] = exact_value
            for v in VARIANTS:
                value = row_accumulated.get(f"min_sum_{v}_value", np.nan)
                row_accumulated[f"min_sum_{v}_ratio"] = (value / exact_value
                                                         if exact_value and not np.isnan(exact_value) else np.nan)
                
            # ← ONE UPSERT per instance
            rows.append(row_accumulated)
            key_cols = ["instance_tag", "x_method", "w_type", "n", "seed", "instance"]
            _upsert_parquet(row_accumulated, output_path, key_cols=key_cols)
            print(f"    Instance {i} saved.")
        
        # Print summary
        budget.print_summary(n)
        
        # Check if all min_sum variants are stopped
        all_min_sum_stopped = all(budget.is_variant_stopped(f"min_sum_{v}", n) 
            for v in ['no_filter', 'k_sum_no_del', 'k_sum_del'])
        if all_min_sum_stopped:
            print(f"[STOP] n={n}: all min_sum variants have been stopped.")
    
    return pd.DataFrame(rows)




def print_comparison(df: pd.DataFrame):
    """Par (famille, poids, n) et par variante : nombre de questions, temps, ratio a l'exact."""
    pd.set_option("display.width", 200)
    if df.empty:
        print("Aucun resultat.")
        return
    lines = []
    for (tag, w_type, n), g in df.groupby(["instance_tag", "w_type", "n"]):
        for v in VARIANTS:
            lab = f"min_sum_{v}"
            if f"{lab}_nb_q" not in g or g[f"{lab}_nb_q"].isna().all():
                continue
            lines.append({"famille": tag, "poids": w_type, "n": n, "variante": v,
                          "instances": int(g[f"{lab}_nb_q"].notna().sum()),
                          "|X| moy.": g["nb_sols_raw"].mean(),
                          "questions moy.": g[f"{lab}_nb_q"].mean(),
                          "temps moy. (s)": g[f"{lab}_time"].mean(),
                          "ratio moy.": g[f"{lab}_ratio"].mean(),
                          "ratio max": g[f"{lab}_ratio"].max()})
    print(pd.DataFrame(lines).round(4).to_string(index=False))
    



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-values", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--w-type", default="linear_weights")
    parser.add_argument("--x-method", choices=list(X_METHODS), default="v2",
                        help="solutions candidates : seuils de Min-Lorenz v1 (max(c, t)) ou v2 (max(c - t, 0))")
    parser.add_argument("--gen-inst", choices=GEN_INST, default="uniform")
    parser.add_argument("--factors", type=float, nargs="+", default=FACTORS)
    parser.add_argument("--prop", type=float, nargs="+", default=PROP)
    parser.add_argument("--coef", type=float, default=COEF)
    parser.add_argument("--k", type=int, default=K_HEAVY)
    parser.add_argument("--rho", type=float, default=NORTA_RHO)
    parser.add_argument("--rho-col", type=float, default=NORTA_RHO_COL)
    parser.add_argument("--norta-alpha", type=float, default=NORTA_ALPHA)
    parser.add_argument("--exact-dir", nargs="+", default=["../results/assignment"],
                        help="dossier(s) des resultats exacts (exact_n*.csv, exact_warm_start_n*.csv)")
    parser.add_argument("--nb-instances", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=3600.0,
                         help="mean budget (s) per (method, n) -- default 3600s.")
    parser.add_argument("--threshold", type=float, default=0.0,
                         help="MMR threshold for elicitation. Default: 0.0 (optimal).")
    parser.add_argument("--methods", default=None,
                         help="subset separated by commas of methods to run: min_sum, exact. Default: both.")
    parser.add_argument("--instance-start", type=int, default=0,
                         help="first instance to process (included).")
    parser.add_argument("--instance-end", type=int, default=None,
                         help="last instance to process (not included). Default = nb_instances.")
    parser.add_argument("--output", default=None,
                         help="output file path. Default: elicitation_<w_type>.parquet")
    parser.add_argument("--no-resume", action="store_true",
                         help="recalculate even if instances are already present in the parquet file.")
    
    args = parser.parse_args()
    
    gen_params = dict(factors=args.factors, prop=args.prop, coef=args.coef, k=args.k,
                      rho=args.rho, rho_col=args.rho_col, norta_alpha=args.norta_alpha)
    tag = instance_tag(args.gen_inst, **gen_params)
    output_path = args.output
    if output_path is None:
        n_tag = "n" + "-".join(str(n) for n in args.n_values)
        base = f"../results/assignment/elicitation/{tag}/elicitation_{args.x_method}_{args.w_type}_{n_tag}"
        if args.instance_start != 0 or args.instance_end is not None:
            end = args.instance_end if args.instance_end is not None else args.nb_instances
            output_path = f"{base}_inst{args.instance_start}-{end}.parquet"
        else:
            output_path = f"{base}.parquet"
    
    methods = set(args.methods.split(",")) if args.methods else None
    
    df = run_comparison_elicitation(
        n_values=args.n_values,
        w_type=args.w_type,
        nb_instances=args.nb_instances,
        seed=args.seed,
        threshold=args.threshold,
        methods=methods,
        instance_start=args.instance_start,
        instance_end=args.instance_end,
        output_path=output_path,
        setup_limit_seconds=1900.0,
        variant_limit_seconds=1900.0,
        resume=not args.no_resume,
        gen_inst=args.gen_inst,
        gen_params=gen_params,
        x_method=args.x_method,
        exact_dirs=args.exact_dir,
    )
    print_comparison(df)


