import numpy as np
import gurobipy as gp
from scipy.optimize import linear_sum_assignment
from gurobipy import GRB
import numpy.typing as npt
import pandas as pd
import os
import time
import sys
import fcntl
import multiprocessing
import traceback
import random
import glob
import re
import lap as lp
from pathlib import Path
from openpyxl import Workbook
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter



# -------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------

WEIGHTS_TYPE = "s_gini_1.5"
#WEIGHTS_TYPE = "linear"
#WEIGHTS_TYPE = "random"
#WEIGHTS_TYPE = "sqrt"



try:
    EPS = float(sys.argv[3]) if len(sys.argv) > 3 else None
except (ValueError, IndexError):
    EPS = None
    
if EPS is None:
    RESULTS_DIR = f"../results/uniform_costs/{WEIGHTS_TYPE}_weights"
else:
    RESULTS_DIR = f"../results/uniform_costs/{WEIGHTS_TYPE}_weights/{EPS}_eps"


KEY_COLS = ["n", "seed", "instance"]


#####################################################################
################ HELPER FUNCTIONS FOR THE ALGORITHMS ################
#####################################################################


# ------------------------------------------------------------------
# Generation d'instances
# ------------------------------------------------------------------
def random_instance(n, cost_high=10000, seed=None):
    """Genere une matrice de couts aleatoire nxn et un vecteur de poids
    OWA decroissant (typique d'un OWA equitable, ex. Gini-like)."""
    rng = np.random.default_rng(seed)
    cost_matrix = rng.integers(1, cost_high, size=(n, n)).astype(float)

    # Vecteur de poids decroissant "type S-Gini" : w_i = (n - i)^delta
    delta = 1.5
    W = np.array([(n - i) ** delta for i in range(n)], dtype=float)
    W = W / W.max()  # normalisation

    return cost_matrix, W




def compute_objective(assignment, cost_matrix, mu, _lambda):
    """
    Compute objective.
    """
    n = len(assignment)
    costs = cost_matrix
    assignment_costs = costs[np.arange(n), assignment]

    lambda_padded = np.concatenate(([-1], _lambda.astype(int), [n - 1]))
    counts = np.diff(lambda_padded) 
    mu_padded = np.concatenate((mu, [0]))
    W = np.repeat(mu_padded, counts)[:n]

    obj = (-np.sort(-assignment_costs) * W).sum()
    return obj



def compute_obj_matrix(x_sol, cost_matrix, W):
    """
    Compute objective .
    """
    row_costs = (cost_matrix * x_sol).sum(axis=1)

    return np.dot(W, np.sort(row_costs)[::-1])



#####################################################################
###################### ALGORITHMS IMPLEMENTATION ####################
#####################################################################


def min_lorenz(cost_matrix, W, lap=False):

    costs = cost_matrix.copy()
    n = np.shape(costs)[0]
    _, assign = linear_sum_assignment(costs)

    f_assign = compute_obj_matrix(np.eye(n, dtype=int)[assign], costs, W)

    unique_solutions = set()
    unique_solutions.add(tuple(assign))

    if not lap:
        for t in np.unique(costs)[1::]:
            # Compute the temporary cost matrix where costs smaller than t are replaced by t
            temp_costs_t = np.maximum(costs, t)

            # Compute assignment minimizing the sum of the costs per agent with costs temp_costs_t
            _, assign_t = linear_sum_assignment(temp_costs_t)

            f_assign_t = compute_obj_matrix(np.eye(n, dtype=int)[assign_t], costs, W)

            # Keep unique cost vectors
            unique_solutions.add(tuple(assign_t))
        
            if f_assign_t < f_assign:
                assign = assign_t
                f_assign = f_assign_t
    
    else: 
        for t in np.unique(costs)[1::]:
            # Compute the temporary cost matrix where costs smaller than t are replaced by t
            temp_costs_t = np.maximum(costs, t)

            # Compute assignment minimizing the sum of the costs per agent with costs temp_costs_t
            _, assign_t, _ = lp.lapjv(temp_costs_t)

            f_assign_t = compute_obj_matrix(np.eye(n, dtype=int)[assign_t], costs, W)

            # Keep unique cost vectors
            unique_solutions.add(tuple(assign_t))
        
            if f_assign_t < f_assign:
                assign = assign_t
                f_assign = f_assign_t
                

    return assign, len(unique_solutions)





def min_lorenz_v2(cost_matrix, W, lap=False):

    costs = cost_matrix.copy()
    n = np.shape(costs)[0]
    _, assign = linear_sum_assignment(costs)
    rows = np.arange(n)

    f_assign = compute_obj_matrix(np.eye(n, dtype=int)[assign], costs, W)

    unique_solutions = set()
    unique_solutions.add(tuple(assign))

    if not lap:
        for t in np.unique(costs)[1::]:
            # Compute the temporary cost matrix where costs smaller than t are replaced by t
            temp_costs_t = np.maximum(costs - t, 0)

            # Compute assignment minimizing the sum of the costs per agent with costs temp_costs_t
            _, assign_t = linear_sum_assignment(temp_costs_t)

            f_assign_t = compute_obj_matrix(np.eye(n, dtype=int)[assign_t], costs, W)

            # Keep unique cost vectors
            unique_solutions.add(tuple(assign_t))
        
            if f_assign_t < f_assign:
                assign = assign_t
                f_assign = f_assign_t

            if np.sum(temp_costs_t[rows, assign_t]) <= 1e-9:
                break
    
    else: 
        for t in np.unique(costs)[1::]:
            # Compute the temporary cost matrix where costs smaller than t are replaced by t
            temp_costs_t = np.maximum(costs, t)

            # Compute assignment minimizing the sum of the costs per agent with costs temp_costs_t
            _, assign_t, _ = lp.lapjv(temp_costs_t)

            f_assign_t = compute_obj_matrix(np.eye(n, dtype=int)[assign_t], costs, W)

            # Keep unique cost vectors
            unique_solutions.add(tuple(assign_t))
        
            if f_assign_t < f_assign:
                assign = assign_t
                f_assign = f_assign_t

            if np.sum(temp_costs_t[rows, assign_t]) <= 1e-9:
                break
                

    return assign, len(unique_solutions)





def lorenz(cost_matrix, lambda_1, n, lap=False, eps=None):
    assign = np.arange(n)
    costs = cost_matrix.copy()
    rows = np.arange(n)

    k = lambda_1 + 1
    L_assign = np.partition(costs[rows, assign], n - k)[-k:].sum()

    # Grille ε-approximée si eps est fourni, sinon valeurs exactes
    if eps is not None:
        c_min = costs[costs > 0].min() if np.any(costs > 0) else costs.min()
        c_max = costs.max()
        R = c_max / c_min
        n_steps = int(np.ceil(np.log(R) / np.log(1 + eps))) + 1
        t_values = c_min * (1 + eps) ** np.arange(n_steps)
    else:
        t_values = np.unique(costs)

    for t in t_values:
        temp_costs_t = np.maximum(costs, t)

        if lap:
            _, assign_t, _ = lp.lapjv(temp_costs_t)
        else:
            _, assign_t = linear_sum_assignment(temp_costs_t)

        L_assign_t = np.partition(costs[rows, assign_t], n - k)[-k:].sum()

        if L_assign_t < L_assign:
            assign = assign_t
            L_assign = L_assign_t   # mise à jour, pas de recalcul au prochain tour

    return assign




def k_sum(cost_matrix, lambda_1, n, lap=False, eps=None):
    assign = np.arange(n)
    costs = cost_matrix.copy()
    rows = np.arange(n)

    k = lambda_1 + 1
    L_assign = np.partition(costs[rows, assign], n - k)[-k:].sum()

    # Grille ε-approximée si eps est fourni, sinon valeurs exactes
    if eps is not None:
        c_min = costs[costs > 0].min() if np.any(costs > 0) else costs.min()
        c_max = costs.max()
        R = c_max / c_min
        n_steps = int(np.ceil(np.log(R) / np.log(1 + eps))) + 1
        t_values = c_min * (1 + eps) ** np.arange(n_steps)
    else:
        t_values = np.unique(costs)

    for t in t_values:
        temp_costs_t = np.maximum(costs - t, 0)

        if lap:
            _, assign_t, _ = lp.lapjv(temp_costs_t)
        else:
            _, assign_t = linear_sum_assignment(temp_costs_t)

        L_assign_t = np.partition(costs[rows, assign_t], n - k)[-k:].sum()

        if L_assign_t < L_assign:
            assign = assign_t
            L_assign = L_assign_t 

        if np.sum(temp_costs_t[rows, assign_t]) <= 1e-9:
            break

    return assign




def solve(cost_matrix, mu, _lambda: npt.NDArray[np.int_], k:int):

    costs = cost_matrix.copy()
    n = np.shape(costs)[0]

    if k == 1:
        assign = lorenz(costs, int(_lambda[0]), n)
        obj = compute_objective(assign, costs, mu, _lambda)

    else:
        # Compute v = max_{assignment} {lambda_{k-1}}-th value of cost per agent (when sorted in decreasing order)
        #v = generalized_bottleneck(costs, int(_lambda[k-1]))
        v = generalized_bottleneck(costs, int(_lambda[k-1]))

        mu_ = np.zeros(np.shape(mu)[0] - 1)
        lambda_ = _lambda[:-1].copy()
        for i in range(k-2):
            mu_[i] = mu[i] / (mu[k-2])
        mu_[k-2] = 1
        lambda_[k-2] = _lambda[k-1]

        assign = np.arange(n)
        obj = compute_objective(assign, costs, mu, _lambda)

        for t in np.unique(costs):
            if t >= v:
                s = (mu[k-2] - mu[k-1]) * t / mu[k-2] 
                mask = costs >= t
                costs_t = np.where(mask, mu[k - 2] * (costs - s), mu[k - 1] * costs)

                assign_t = solve(costs_t, mu_, lambda_, k-1)

                obj_t = compute_objective(assign_t, costs, mu, _lambda)

                if obj_t < obj:
                    assign = assign_t
                    obj = obj_t

    return assign




def solve_v2(cost_matrix, mu, _lambda: npt.NDArray[np.int_], k:int):

    costs = cost_matrix.copy()
    n = np.shape(costs)[0]

    if k == 1:
        assign = k_sum(costs, int(_lambda[0]), n)
        obj = compute_objective(assign, costs, mu, _lambda)

    else:
        # Compute v = max_{assignment} {lambda_{k-1}}-th value of cost per agent (when sorted in decreasing order)
        #v = generalized_bottleneck(costs, int(_lambda[k-1]))
        v = generalized_bottleneck(costs, int(_lambda[k-1]))

        mu_ = np.zeros(np.shape(mu)[0] - 1)
        lambda_ = _lambda[:-1].copy()
        for i in range(k-2):
            mu_[i] = mu[i] / (mu[k-2])
        mu_[k-2] = 1
        lambda_[k-2] = _lambda[k-1]

        assign = np.arange(n)
        obj = compute_objective(assign, costs, mu, _lambda)

        for t in np.unique(costs):
            if t >= v:
                s = (mu[k-2] - mu[k-1]) * t / mu[k-2] 
                mask = costs >= t
                costs_t = np.where(mask, mu[k - 2] * (costs - s), mu[k - 1] * costs)

                assign_t = solve(costs_t, mu_, lambda_, k-1)

                obj_t = compute_objective(assign_t, costs, mu, _lambda)

                if obj_t < obj:
                    assign = assign_t
                    obj = obj_t

    return assign





# ------------------------------------------------------------------
# Regroupement geometrique des poids
# ------------------------------------------------------------------
def approximate_weights(W, eps):
    """
    Regroupe un vecteur de poids W (non-croissant, W[i] >= 0) en au plus
    ceil(log_{1+eps}(R)) groupes, R = w_1 / w_lambda_k (plus grand poids
    / plus petit poids NON NUL). Chaque poids d'un groupe est remplace
    par le plus petit poids du groupe.

    Retourne (W_prime, k, mu, lambda_).
    """
    W = np.asarray(W, dtype=float)
    n = len(W)

    nonzero_mask = W > 0
    n_nz = int(nonzero_mask.sum())

    if n_nz == 0:
        W_prime = np.zeros_like(W)
        return W_prime, 1, np.array([0.0]), np.array([n - 1])

    W_nz = W[:n_nz]  # W est trie decroissant : les non-nuls sont un prefixe

    h = np.floor(np.log(W_nz) / np.log(1 + eps) + 1e-9)

    # h est non-croissant (car W_nz l'est et log est croissant) : les
    # frontieres de groupe se reperent par un simple diff en O(n_nz),
    # pas besoin du tri interne de np.unique (O(n_nz log n_nz)).
    breaks = np.flatnonzero(np.diff(h) != 0) + 1
    group_start = np.concatenate(([0], breaks))
    group_end = np.concatenate((breaks, [n_nz]))  # borne exclusive

    k = len(group_start)
    mu = W_nz[group_end - 1]          # plus petit poids de chaque groupe
    lam_local = (group_end - 1).astype(int)  # dernier indice (= indice dans W) du groupe

    W_prime_nz = np.repeat(mu, group_end - group_start)

    if n_nz < n:
        W_prime = np.concatenate([W_prime_nz, np.zeros(n - n_nz)])
    else:
        W_prime = W_prime_nz

    return W_prime, k, mu, lam_local




def theoretical_k(nz, eps):
    """k' theorique : nombre de groupes obtenus par le regroupement
    geometrique de base (1+eps), sur les poids non nuls tries
    decroissants. Formule coherente avec celle utilisee dans
    approximate_weights (meme floor + meme tolerance numerique), pour
    eviter les ecarts de +/-1 qu'on avait entre check_k_bound et
    plot_results dans la version precedente."""
    h0 = np.floor(np.log(nz[0]) / np.log(1 + eps) + 1e-9)
    h_last = np.floor(np.log(nz[-1]) / np.log(1 + eps) + 1e-9)
    return int(h0 - h_last + 1)





def affectation_1_1_solver(cost_matrix, W=None, mu=None, _lambda=None):
    costs = cost_matrix.copy()
    n = np.shape(costs)[0]
    if W is None:
        k = len(mu)

    m = gp.Model("affectation")

    m.setParam("Method", 1)     
    m.setParam("Presolve", 0)
    m.setParam("Crossover", 0)
    m.setParam("NumericFocus", 3)
    m.setParam("OutputFlag", 0)
    m.setParam("Threads", 4)
    m.setParam("MemLimit", 12000)
    m.setParam("NumericFocus", 3)

    # Compute value of W
    if W is None:
        W = np.zeros(n)
        for j in range(_lambda[0] + 1):
            W[j] = mu[0]
        for i in range(1, k):
            for j in range(_lambda[i-1] + 1, _lambda[i] + 1):
                W[j] = mu[i]
        for j in range(_lambda[k-1] + 1, n):
            W[j] = 0

    # Add variables
    alpha = m.addMVar(shape=n, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="alpha")
    beta = m.addMVar(shape=n, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="beta")
    x = m.addMVar(shape=(n, n), lb=0.0, vtype=GRB.BINARY, name="x")
    z = m.addMVar(n, lb=0.0, name="z")

    for i in range(n):
        for j in range(n):
            if costs[i, j] == np.inf:
                costs[i, j] = 0
                x[i, j].UB = 0
    
    # Add constraints
    # Constraints
    for i in range(n):
        m.addConstr(z[i] == gp.quicksum(costs[i, j] * x[i, j] for j in range(n)), name=f"linearization_z_{i}")

    for i in range(n):
        for k in range(n):
            m.addConstr(alpha[i] + beta[k] - W[i] * z[k] >= 0)

    for a in range(n):
        m.addConstr(gp.quicksum(x[a, b] for b in range(n)) == 1, name=f"constr_u_{a}")

    for b in range(n):
        m.addConstr(gp.quicksum(x[a, b] for a in range(n)) == 1, name=f"constr_v_{b}")
  

    # Objective function
    m.setObjective(gp.quicksum(alpha[i] + beta[i] for i in range(n)), GRB.MINIMIZE)

    m.update()

    m.optimize()

    if m.Status in [GRB.TIME_LIMIT, GRB.INTERRUPTED]:
        print("Time or memory limit reached.")
        return None

    if m.Status != GRB.OPTIMAL:
        print("not optimal")
        return None

    obj = m.ObjVal
    x_sol = x.X.reshape((n, n)).astype(int)
    z_sol = z.X.astype(np.float64)
    
    m.dispose()
    del m
    import gc; gc.collect()

    return {"obj value" : obj,
            "x" : x_sol,    
            "z" : z_sol
            }
            

    

def generalized_bottleneck(cost_matrix, k):
    costs = cost_matrix
    n = costs.shape[0]
    sorted_costs = np.sort(np.unique(costs))
    nb_values = len(sorted_costs)
    LB, UB = 1, nb_values
    j = int(np.ceil(nb_values / 2))
    last_cols = None

    while UB - LB > 0:
        d = (costs > sorted_costs[j - 1]).astype(int)
        _, cols = linear_sum_assignment(d)
        obj = d[np.arange(n), cols].sum()
        last_cols = cols

        if obj < k:
            UB = j
        else:
            LB = j + 1
        j = LB + (UB - LB) // 2

    if last_cols is None or j != UB:  # sécurité si la boucle ne s'exécute jamais / dernier j différent
        d = (costs > sorted_costs[j - 1]).astype(int)
        _, last_cols = linear_sum_assignment(d)

    sorted_values = np.sort(costs[np.arange(n), last_cols])[::-1]
    return sorted_values[k - 1]



def proxy_min_max(W, eps, eps_tol=1e-6):

    #eps = np.exp((np.log(W[0]) - np.log(W[-1])) / (k-1)) - 1 + eps_tol

    W_prime = (1 + eps)**(np.floor(np.log(W) / np.log(1 + eps)))

    K = np.floor(((np.log(W[0]) - np.log(W[-1])) / np.log(1 + eps))) 

    return W_prime




def W_to_mu_lambda(W):

    n = np.shape(W)[0]
    i = int(1)
    k = 1
    curr_w = W[0]

    mu = np.sort(np.unique(W))[::-1]

    if np.any(mu == 0):
        mu = mu[:-1]
    
    _lambda = np.zeros_like(mu)

    while i < n:
        if W[i] < curr_w:
            curr_w = W[i]
            _lambda[k-1] = i-1
            k += 1
        if W[i] == 0:
            break

        i += 1
    if i == n:
        _lambda[k-1] = n-1
    
    return mu, _lambda.astype(int)




def approx_from_lorenz(cost_matrix, W, all=True, lap=False):

    costs = cost_matrix.copy()
    n = np.shape(W)[0]
    best_sol = np.arange(n)
    best_val = np.inf

    if all:
        for k in range(int(np.floor(1/W[0]))):
            x_sol = np.zeros((n, n))
            assign_k = lorenz(cost_matrix, k, n, lap=lap)
            for i in range(n):
                x_sol[i, int(assign_k[i])] = 1

            val_i = compute_obj_matrix(x_sol, costs, W)

            if val_i < best_val:
                best_val = val_i
                best_sol = x_sol

    else:
        for k in range(int(np.floor(1/W[0])) - 1):
            if W[k] == W[k+1]:
                continue
            x_sol = np.zeros((n, n))
            assign_k = lorenz(cost_matrix, k, n, lap=lap)
            for i in range(n):
                x_sol[i, int(assign_k[i])] = 1

            val_i = compute_obj_matrix(x_sol, costs, W)

            if val_i < best_val:
                best_val = val_i
                best_sol = x_sol

        k = int(np.floor(1/W[0])) - 1
        x_sol = np.zeros((n, n))
        assign_k = lorenz(cost_matrix, k, n, lap=lap)
        for i in range(n):
            x_sol[i, int(assign_k[i])] = 1

        val_i = compute_obj_matrix(x_sol, costs, W)

        if val_i < best_val:
            best_val = val_i
            best_sol = x_sol
    
    
    return {"x": best_sol, "obj value": best_val}




#####################################################################
######################### TESTING AND EXPORT ########################
#####################################################################


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def wrapper(q, func, args):
    try:
        res = func(*args)
        q.put(("OK", res))
    except Exception:
        q.put(("ERR", traceback.format_exc()))




def run_with_timeout(func, args=(), timeout=10):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=wrapper, args=(q, func, args))
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        return "TIMEOUT"

    if not q.empty():
        status, result = q.get()
        if status == "ERR":
            print(result)
            raise RuntimeError("Error in child process")
        return result

    return None




def s_gini_weights(n, delta):
    k = np.arange(n, -1, -1)
    f = (k/n) ** delta
    W = f[:-1] - f[1:]

    #W = np.where(W < 1e-7, 0, W)

    return W




def _solution_to_vector(x: np.ndarray) -> np.ndarray:
    """
    Convert an assignment solution to a 1D vector of size n where
    tab[i] is the index of the object assigned to agent i.
    Accepts either a 1D vector (returned as-is) or an n x n
    permutation matrix (argmax along rows).
    """
    x = np.asarray(x)
    if x.ndim == 1:
        return x.astype(int)
    if x.ndim == 2:
        return np.argmax(x, axis=1).astype(int)
    raise ValueError(f"Unexpected solution dimension: {x.ndim}")




def _is_missing(value) -> bool:
    """
    Scalar-and-array-aware missing value check.
    pd.isna() raises on numpy arrays, so we handle them separately.
    """
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False








# -------------------------------------------------------------------
# Parquet upsert (called after every single instance)
# -------------------------------------------------------------------


def _upsert_parquet(row: dict, parquet_path: str, key_cols=None) -> None:
    """
    Append a single result row to the method-specific parquet file.
    If a row with the same key (key_cols, default KEY_COLS = n, seed, instance)
    already exists, it is replaced by the new one (keep last).
    """
    key_cols = KEY_COLS if key_cols is None else key_cols
    df_new = pd.DataFrame([row])

    if os.path.exists(parquet_path):
        df_old = pd.read_parquet(parquet_path)
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
        df_combined = (
            df_combined
            .drop_duplicates(subset=key_cols, keep="last")
            .sort_values(by=key_cols)
            .reset_index(drop=True)
        )
    else:
        df_combined = df_new

    df_combined.to_parquet(parquet_path, index=False)



# -------------------------------------------------------------------
# Cache "exact" results (Gurobi)
# -------------------------------------------------------------------

EXACT_CACHE_KEY_COLS = ["w_type", "n", "seed", "instance"]


def default_exact_cache_path(w_type, n, cache_dir="results"):
    """
    Chemin par defaut du cache exact, UN FICHIER PAR (w_type, n) --
    aligne sur le decoupage des jobs OAR (un job par n dans
    submit_array_oar.sh), pour qu'un job donne ne lise/n'ecrive jamais
    dans le meme fichier qu'un job traitant un autre n. Le seul risque
    de concurrence restant est un job compare_min_lorenz.py et un job
    elicitation.py tournant EN MEME TEMPS sur le MEME n : dans ce cas
    (comme pour _upsert_parquet), une course est possible mais reste
    benigne -- au pire les deux recalculent la meme instance une fois
    chacun (temps perdu), jamais de corruption de fichier, car
    drop_duplicates(keep="last") retient juste l'une des deux lignes
    identiques."""
    return os.path.join(cache_dir, f"exact_cache_{w_type}_n{n}.parquet")


def _exact_cache_lookup(w_type, n, seed, instance, cache_path):
    """Retourne {"exact obj value": ..., "x": ...} si un resultat exact
    existe deja dans le cache pour cette cle, sinon None."""
    if not os.path.exists(cache_path):
        return None
    try:
        df = pd.read_parquet(cache_path)
    except Exception:
        return None
    if df.empty:
        return None
    mask = (
        (df["w_type"] == w_type)
        & (df["n"] == n)
        & (df["seed"] == seed)
        & (df["instance"] == instance)
    )
    hit = df.loc[mask]
    if hit.empty:
        return None
    last = hit.iloc[-1]
    return {"exact obj value": last["exact_obj"], "x": last["exact_sol"]}


def _exact_cache_store(w_type, n, seed, instance, obj_value, sol_vector, cache_path):
    row = {
        "w_type": w_type,
        "n": n,
        "seed": seed,
        "instance": instance,
        "exact_obj": obj_value,
        "exact_sol": np.asarray(sol_vector),
    }
    df_new = pd.DataFrame([row])

    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    df_old = None
    if os.path.exists(cache_path):
        try:
            df_old = pd.read_parquet(cache_path)
        except Exception as e:
            # Cache corrompu -- typiquement un job precedent tue par le
            # walltime OAR en pleine ecriture, AVANT l'ecriture atomique
            # ci-dessous. On ne plante pas : on met le fichier illisible
            # de cote (pour investigation eventuelle) et on repart d'un
            # cache ne contenant que la nouvelle ligne. Les anciennes
            # entrees de ce fichier corrompu sont perdues, mais elles
            # seront simplement recalculees au prochain passage puisque
            # _exact_cache_lookup ne les trouvera plus.
            backup_path = f"{cache_path}.corrupted.{int(time.time())}"
            print(f"[WARNING] cache exact illisible ({e}) -- "
                  f"sauvegarde dans {backup_path} et reinitialisation.")
            try:
                os.replace(cache_path, backup_path)
            except OSError:
                pass
            df_old = None

    if df_old is not None:
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
        df_combined = (
            df_combined
            .drop_duplicates(subset=EXACT_CACHE_KEY_COLS, keep="last")
            .sort_values(by=EXACT_CACHE_KEY_COLS)
            .reset_index(drop=True)
        )
    else:
        df_combined = df_new

    # Ecriture ATOMIQUE : on ecrit dans un fichier temporaire puis on le
    # renomme par-dessus cache_path (os.replace est atomique sur un
    # meme systeme de fichiers POSIX). Si CE processus est tue pendant
    # le to_parquet, seul le fichier .tmp est incomplet -- cache_path
    # lui-meme reste intact (l'ancienne version valide, ou absent si
    # c'est la toute premiere ecriture). Ca elimine a la source le
    # risque de cache corrompu par une coupure en cours d'ecriture.
    tmp_path = f"{cache_path}.tmp{os.getpid()}"
    df_combined.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, cache_path)


def has_cached_exact(w_type, n, seed, instance, cache_path):
    """True si un resultat exact est deja present dans le cache pour
    cette cle (w_type, n, seed, instance) -- permet de decider de
    reutiliser le cache meme quand le budget de temps de la methode
    'exact' est deja depasse (la reutilisation ne coute rien)."""
    return _exact_cache_lookup(w_type, n, seed, instance, cache_path) is not None


def _exact_cache_lock_path(cache_path):
    return cache_path + ".lock"


def solve_exact_cached(cost_matrix, W, w_type, n, seed, instance, cache_path):
    """
    Retourne (obj_value, sol_vector, elapsed, from_cache).

    Si le resultat exact pour (w_type, n, seed, instance) est deja dans
    le cache, il est reutilise tel quel (elapsed=0.0, from_cache=True) --
    Gurobi n'est PAS relance. Sinon, affectation_1_1_solver est appele
    normalement, le resultat est stocke dans le cache puis renvoye.

    En cas d'echec du solveur (res is None, ex. limite de temps/memoire
    Gurobi atteinte), rien n'est mis en cache et (None, None, elapsed,
    False) est renvoye.

    VERROUILLAGE : tout le bloc "verifier le cache -> calculer si absent
    -> stocker" est protege par un verrou de fichier EXCLUSIF
    (fcntl.flock, bloquant) sur cache_path + '.lock'. Sans ca, deux
    processus qui demandent l'exact pour la MEME cle EN MEME TEMPS (ex.
    deux valeurs de compute_X_method lancees en parallele avec le meme
    w_type et le meme n) peuvent tous les deux trouver le cache vide et
    lancer Gurobi chacun de leur cote -- pas de corruption de fichier
    (drop_duplicates(keep='last') absorbe ca), mais le calcul est
    effectivement fait deux fois, ce qui est exactement ce qu'on veut
    eviter. Avec le verrou, le second processus attend que le premier
    ait fini d'ecrire dans le cache, puis relit son resultat au lieu de
    relancer le MILP.

    ATTENTION : fcntl.flock suppose un verrouillage de fichiers
    fonctionnel sur le systeme de fichiers partage entre les noeuds du
    cluster (NFS avec lockd actif, ou systeme de fichiers local). Si vos
    jobs OAR tournent sur des noeuds differents avec un NFS ou le
    verrouillage est desactive/peu fiable, le verrou peut ne pas
    empecher la course inter-noeuds (il reste efficace intra-noeud, et
    dans le cas usuel ou un seul noeud heberge tous les sous-jobs d'un
    meme n via 'core=4', cf. submit_array_oar.sh, ca couvre le cas
    decrit ici).
    """
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    lock_path = _exact_cache_lock_path(cache_path)

    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)  # bloquant : attend si un autre processus tient le verrou
        try:
            cached = _exact_cache_lookup(w_type, n, seed, instance, cache_path)
            if cached is not None:
                return (
                    cached["exact obj value"],
                    _solution_to_vector(cached["x"]),
                    0.0,
                    True,
                )

            start = time.time()
            res = affectation_1_1_solver(cost_matrix, W=W)
            elapsed = time.time() - start

            if res is None:
                return None, None, elapsed, False

            obj_value = res["obj value"]
            sol_vector = _solution_to_vector(res["x"])
            _exact_cache_store(w_type, n, seed, instance, obj_value, sol_vector, cache_path)
            return obj_value, sol_vector, elapsed, False
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)

# -------------------------------------------------------------------
# Main test function
# -------------------------------------------------------------------


def test_approx(
    n: int,
    nb_instances: int,
    method: str,
    save: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Run nb_instances assignment tests on random n x n cost matrices
    and save results to a method-specific parquet file after each instance.

    :param n: number of agents / objects
    :param nb_instances: number of random instances to test
    :param method: "exact"  -> computes exact solution only.
                   "lorenz" -> computes approx solution (kfw.approx_from_lorenz)
                               as well as the exact solution needed to compute
                               the ratio at export time.
    :param save: if True, upsert each instance result into the parquet file
                 right after it is computed
    :param seed: random seed for reproducibility
    :return: DataFrame with one row per instance
    """
    print(f"Weight type: {WEIGHTS_TYPE}; method: {method}; n: {n}")
    if method not in ("lorenz", "exact", "approx_precomputed", "approx_weights"):
        raise ValueError(f"method must be 'lorenz' or 'exact', got: {method}")

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)

    parquet_path = f"{RESULTS_DIR}/results_{method}_n{n}.parquet"

    # Generate random instances with a reproducible seed
    rng = np.random.default_rng(seed)

    # Generate weights W based on the selected WEIGHTS_TYPE
    if WEIGHTS_TYPE == "linear":
        W = np.arange(1, n + 1)[::-1] / (n * (n + 1))

    if WEIGHTS_TYPE.startswith("s_gini"): 
        delta = float(WEIGHTS_TYPE.split("_")[2])
        W = s_gini_weights(n, delta)

    if WEIGHTS_TYPE == "sqrt":
        W = np.ones(n)
        W[0] = np.sqrt(n)


    if method == "approx_weights":
        print(f"{'n':>6} {'eps':>8} {'k mesure':>10} {'k theorique':>12} {'O(n**(2k+3))':>14}" )

    rows = []
    for i in range(nb_instances):
        print("Instance:", i)

        if WEIGHTS_TYPE == "random":
            BASE_SEED = 12345
            rng_i = np.random.default_rng(BASE_SEED + i)
            rand = rng_i.uniform(0, 1, n)
            W = np.sort(rand)[::-1]

        cost_matrix = rng.integers(1, 10**4, (n, n), dtype=int)

        if method == "exact":
            start = time.time()
            res = affectation_1_1_solver(cost_matrix, W)
            elapsed = time.time() - start

            row = {
                "n": n,
                "instance": i,
                "seed": seed,
                "exact sol": _solution_to_vector(res["x"]),
                "exact obj value": res["obj value"],
                "exact sol time": elapsed,
            }

        elif method == "lorenz":  # lorenz
            start = time.time()
            if EPS > 0:
                costs_approx = np.floor(np.log(cost_matrix.copy()) / np.log(1 + EPS)).astype(int)
                res_approx = approx_from_lorenz(costs_approx, W)
            else:
                res_approx = approx_from_lorenz(cost_matrix, W)
            elapsed = time.time() - start

            row = {
                "n": n,
                "instance": i,
                "seed": seed,
                "approx sol": _solution_to_vector(res_approx["x"]),
                "approx obj value": res_approx["obj value"],
                "approx time": elapsed,
            }

        elif method == "approx_precomputed":
            start = time.time()
            if EPS > 0:
                costs_approx = (1 + EPS) ** np.floor(np.log(cost_matrix.copy()) / np.log(1 + EPS)).astype(int)
                pre_sol, nb_sol = min_lorenz(costs_approx, W)
                sol = np.eye(n, dtype=int)[pre_sol]
                obj_value = compute_obj_matrix(sol, cost_matrix, W)
                res_approx_precomputed = {"x": sol, "obj value": obj_value}
            else:
                pre_sol, nb_sol = min_lorenz(cost_matrix, W)
                sol = np.eye(n, dtype=int)[pre_sol]
                obj_value = compute_obj_matrix(sol, cost_matrix, W)
                res_approx_precomputed = {"x": sol, "obj value": obj_value}
            elapsed = time.time() - start

            row = {
                "n": n,
                "instance": i,
                "seed": seed,
                "approx pre sol": _solution_to_vector(res_approx_precomputed["x"]),
                "approx pre obj value": res_approx_precomputed["obj value"],
                "approx pre time": elapsed,
                "approx pre nb sols": nb_sol,
            }

        elif method == "approx_weights":
        
            _, k, mu, _lambda = approximate_weights(W, EPS)
            expected_time = n**(2*k + 3)/10**9
            if expected_time > 3600 * 10:  # 10h
                print(f"Warning: expected time {expected_time:.2f}s > 10h")
            
            if expected_time > 3600 * 24 * 10 and n > 100:  # 10 days
                print(f"Warning: expected time {expected_time:.2f}s > 10 days, skipping instance.")
                row = {
                    "n": n,
                    "instance": i,
                    "seed": seed,
                    "approx weights sol": None,
                    "approx weights obj value": np.nan,
                    "approx weights time": np.nan,
                    "approx weights k": k,
                }
            else:
                nz = W[W > 0]
                k_theo = theoretical_k(nz, EPS)
                print(f"{n:>6} {EPS:>8.3f} {k:>10} {k_theo:>12} {expected_time:>14}")

                start = time.time()
                res_approx_weights = solve(cost_matrix, mu, _lambda, k)
                sol = np.eye(n, dtype=int)[res_approx_weights["assignment"]]
                obj_val = compute_obj_matrix(sol, cost_matrix, W)
                elapsed = time.time() - start

                row = {
                    "n": n,
                    "instance": i,
                    "seed": seed,
                    "approx weights sol": res_approx_weights["assignment"],
                    "approx weights obj value": obj_val,
                    "approx weights time": elapsed,
                    "approx weights k": k,
                }

        rows.append(row)

        if save:
            _upsert_parquet(row, parquet_path)
            print(f"[{method}] n={n}, instance {i+1}/{nb_instances} saved.")

    return pd.DataFrame(rows)





# -------------------------------------------------------------------
# Excel export (combines both parquet files if available)
# -------------------------------------------------------------------


def _compute_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean, std, min, max for all numeric result columns.
    NaN values are ignored (e.g. ratio is NaN for instances where
    only one method has been computed).
    """
    numeric_cols = [
        "exact obj value", "exact sol time",
        "approx pre obj value", "approx pre time", "approx weights obj value", "approx weights time", "ratio",
    ]
    existing_cols = [c for c in numeric_cols if c in df.columns]
    stats = {"indicator": ["mean", "std", "min", "max"]}
    for col in existing_cols:
        stats[col] = [
            df[col].mean(skipna=True),
            df[col].std(skipna=True),
            df[col].min(skipna=True),
            df[col].max(skipna=True),
        ]
    return pd.DataFrame(stats)



# Regeneration des couts
# ------------------------------------------------------------------
def generate_cost_matrices(n, nb_instances, seed=0):
    """Reproduit exactement la sequence de matrices de couts generee par
    rng = np.random.default_rng(seed); for i in range(nb_instances):
    cost_matrix = rng.integers(1, 10**4, (n, n), dtype=int)
 
    Retourne une liste de longueur nb_instances (index = numero d'instance)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, 10**4, (n, n), dtype=int) for _ in range(nb_instances)]
 
 
# ------------------------------------------------------------------
# Regeneration des poids (memes formules que le script de generation)
# ------------------------------------------------------------------
def s_gini_weights(n, delta):
    k = np.arange(n, -1, -1)
    f = (k / n) ** delta
    return f[:-1] - f[1:]
 
 
def get_weights(w_type, n, instance):
    """w_type attendu sous la forme utilisee dans les noms de dossiers,
    ex. 'linear_weights', 's_gini_1.5_weights', 'random_weights',
    'sqrt_weights'. instance = valeur de la colonne 'instance' (i)."""
    base = w_type.replace("_weights", "")
 
    if base == "linear":
        return np.arange(1, n + 1)[::-1] / (n * (n + 1))
 
    if base.startswith("s_gini"):
        delta = float(base.split("_")[2])
        return s_gini_weights(n, delta)
 
    if base == "sqrt":
        W = np.ones(n)
        W[0] = np.sqrt(n)
        return W
 
    if base == "random":
        BASE_SEED = 12345
        rng_i = np.random.default_rng(BASE_SEED + instance)
        rand = rng_i.uniform(0, 1, n)
        return np.sort(rand)[::-1]
 
    raise ValueError(f"w_type inconnu : {w_type}")
 
 
# ------------------------------------------------------------------
# Objectif OWA "vrai" (poids complets, pas de regroupement mu/lambda)
# ------------------------------------------------------------------
def owa_objective(assignment, cost_matrix, W):
    """Objectif OWA exact : somme des couts tries decroissant, ponderes
    par le vecteur de poids COMPLET W (pas de risque d'erreur de
    regroupement mu/lambda -- on reste au niveau du vecteur original)."""
    assignment = np.asarray(assignment, dtype=int)
    n = len(assignment)
    costs = cost_matrix[np.arange(n), assignment]
    return float((-np.sort(-costs) * W).sum())
 
 
# ------------------------------------------------------------------
# Recalcul d'une colonne "approx weights obj value" pour un DataFrame
# ------------------------------------------------------------------
def recompute_approx_obj_column(df, n, w_type, seed=0, sol_col="approx weights sol"):
    """
    Retourne une nouvelle Series alignee sur df.index, contenant l'objectif
    de chaque solution approx recalcule avec les VRAIS poids (W, pas W').
    Les lignes ou sol_col est manquant (NaN/None) restent NaN.
    """
    nb_instances = int(df["instance"].max()) + 1
    cost_matrices = generate_cost_matrices(n, nb_instances, seed=seed)
 
    # cache des poids par instance (utile pour 'random', qui depend de i)
    weight_cache = {}
 
    def recompute_one(row):
        sol = row[sol_col]
        if sol is None or (isinstance(sol, float) and np.isnan(sol)):
            return np.nan
        i = int(row["instance"])
        if i not in weight_cache:
            weight_cache[i] = get_weights(w_type, n, i)
        W = weight_cache[i]
        cost_matrix = cost_matrices[i]
        return owa_objective(sol, cost_matrix, W)
 
    return df.apply(recompute_one, axis=1)





def export_to_excel(n: int, nb_instances: int) -> None:
    """
    Combine the exact and lorenz parquet files (whichever exist) into
    a single Excel file with two sheets:
      - 'results': one row per instance, with all columns from both
        methods. If both files exist the rows are joined on
        (n, seed, instance) and the ratio approx/exact is computed
        for all instances that have both values.
      - 'stats': mean, std, min, max for all numeric columns.
    """

    for w_type in ["linear_weights", "s_gini_1.5_weights", "s_gini_2.0_weights", "s_gini_3.0_weights", "random_weights", "sqrt_weights"]:
        
        results_dir = f"../results/uniform_costs/{w_type}"
        #results_dir = f"../results/{w_type}"

        for eps in ["1.0", "2.0", "5.0"]:
            if not os.path.exists(f"{results_dir}/{eps}_eps"):
                continue
 
            parquet_approx_weights = f"{results_dir}/{eps}_eps/results_approx_weights_n{n}.parquet"
            parquet_exact = f"{results_dir}/results_exact_n{n}.parquet"
    
            has_exact = os.path.exists(parquet_exact)
            has_approx_weights = os.path.exists(parquet_approx_weights)
    
            if not has_exact and not has_approx_weights:
                print(
                    f"No parquet files found for n={n}, nb_instances={nb_instances} "
                    f"in {RESULTS_DIR}"
                )
                continue
    
            if has_exact and has_approx_weights:
                df_exact = pd.read_parquet(parquet_exact)
                df_approx_weights = pd.read_parquet(parquet_approx_weights)
    
                # --- RECALCUL : l'objectif stocke a la generation a ete calcule
                # avec les poids APPROXIMES (mu, lambda issus de
                # approximate_weights), pas avec les vrais poids W. On le
                # remplace ici par le vrai objectif OWA (poids W complets)
                # de la meme solution, seule quantite comparable a l'objectif
                # exact.
                df_approx_weights["approx weights obj value"] = recompute_approx_obj_column(
                    df_approx_weights, n=n, w_type=w_type, seed=0
                )
    
                df = pd.merge(df_exact, df_approx_weights, on=KEY_COLS, how="outer")
                has_both = (
                    ~df["exact obj value"].apply(_is_missing)
                    & ~df["approx weights obj value"].apply(_is_missing)
                )
                df["ratio"] = np.nan
                df.loc[has_both, "ratio"] = (
                    df.loc[has_both, "approx weights obj value"]
                    / df.loc[has_both, "exact obj value"]
                )
    
            elif has_exact:
                df = pd.read_parquet(parquet_exact)
                df["approx weights sol"] = None
                df["approx weights obj value"] = np.nan
                df["approx weights time"] = np.nan
                df["approx weights k"] = np.nan
                df["ratio"] = np.nan
    
            elif has_approx_weights:  # has_approx_weights only
                try:
                    df = pd.read_parquet(parquet_approx_weights)
    
                    # --- RECALCUL, meme correction que ci-dessus, sans exact
                    # disponible pour le ratio (ratio reste NaN).
                    df["approx weights obj value"] = recompute_approx_obj_column(
                        df, n=n, w_type=w_type, seed=0
                    )
    
                    df["exact sol"] = None
                    df["exact obj value"] = np.nan
                    df["exact sol time"] = np.nan
                    df["ratio"] = np.nan
                except Exception:
                    print(f"File {parquet_approx_weights} can't be read.")
    



            # Reorder columns for readability
            col_order = [
                "n", "seed", "instance",
                "exact sol", "exact obj value", "exact sol time",
                "approx weights sol", "approx weights obj value", "approx weights time", "approx weights k",
                "ratio",
            ]
            df = df[[c for c in col_order if c in df.columns]]
            df = df.sort_values(by=KEY_COLS).reset_index(drop=True)

            # Format solution vectors as readable lists for Excel
            df_export = df.copy()
            for col in ("exact sol", "approx weights sol"):
                if col in df_export.columns:
                    df_export[col] = df_export[col].apply(
                        lambda x: str([int(v) for v in x]) if not _is_missing(x) else ""
                    )

            stats_df = _compute_stats(df)

            xlsx_path = f"{results_dir}/{eps}_eps/results_n{n}_eps{eps}.xlsx"
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                df_export.to_excel(writer, sheet_name="results", index=False)
                stats_df.to_excel(writer, sheet_name="stats", index=False)

            methods_found = []
            if has_exact:
                methods_found.append("exact")
            if has_approx_weights:
                methods_found.append("approx_weights")
            print(
                f"Excel exported to {xlsx_path} "
                f"({len(df)} rows, methods: {', '.join(methods_found)})"
            )

        '''
        for eps in ["0.0", "0.001", "0.01"]:
            if not os.path.exists(f"{results_dir}/{eps}_eps"):
                continue

            parquet_lorenz = f"{results_dir}/{eps}_eps/results_lorenz_n{n}.parquet"
            parquet_precomputed = f"{results_dir}/{eps}_eps/results_approx_precomputed_n{n}.parquet"
            parquet_exact = f"{results_dir}/results_exact_n{n}.parquet"

            has_exact  = os.path.exists(parquet_exact)
            has_lorenz = os.path.exists(parquet_lorenz)
            has_precomputed = os.path.exists(parquet_precomputed)

            if not has_exact and not has_lorenz and not has_precomputed:
                print(
                    f"No parquet files found for n={n}, nb_instances={nb_instances} "
                    f"in {RESULTS_DIR}"
                )
                continue

            if has_exact and has_precomputed:
                df_exact  = pd.read_parquet(parquet_exact)
                df_precomputed = pd.read_parquet(parquet_precomputed)
                # Outer join on key columns so instances computed in only one
                # method still appear (with NaN for the missing columns)
                df = pd.merge(df_exact, df_precomputed, on=KEY_COLS, how="outer")
                # Compute ratio wherever both obj values are available
                has_both = (
                    ~df["exact obj value"].apply(_is_missing)
                    & ~df["approx pre obj value"].apply(_is_missing)
                )
                df["ratio"] = np.nan
                df.loc[has_both, "ratio"] = (
                    df.loc[has_both, "approx pre obj value"]
                    / df.loc[has_both, "exact obj value"]
                )

            elif has_exact:
                df = pd.read_parquet(parquet_exact)
                df["approx sol"] = None
                df["approx obj value"] = np.nan
                df["approx time"] = np.nan
                df["approx pre nb sols"] = np.nan
                df["ratio"] = np.nan

            elif has_precomputed:  # has_lorenz only
                try:
                    df = pd.read_parquet(parquet_precomputed)
                    #print("precomputed")
                    #print(df.head())
                    df["exact sol"] = None
                    df["exact obj value"] = np.nan
                    df["exact sol time"] = np.nan
                    df["ratio"] = np.nan
                except:
                    print(f"File {parquet_precomputed} can't be read.")

            else:
                print(f"No file for n={n} and method={method}.")
                continue

            # Reorder columns for readability
            col_order = [
                "n", "seed", "instance",
                "exact sol", "exact obj value", "exact sol time",
                "approx pre sol", "approx pre obj value", "approx pre time", "approx pre nb sols",
                "ratio",
            ]
            df = df[[c for c in col_order if c in df.columns]]
            df = df.sort_values(by=KEY_COLS).reset_index(drop=True)

            # Format solution vectors as readable lists for Excel
            df_export = df.copy()
            for col in ("exact sol", "approx sol"):
                if col in df_export.columns:
                    df_export[col] = df_export[col].apply(
                        lambda x: str([int(v) for v in x]) if not _is_missing(x) else ""
                    )

            stats_df = _compute_stats(df)

            xlsx_path = f"{results_dir}/{eps}_eps/results_n{n}_eps{eps}.xlsx"
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                df_export.to_excel(writer, sheet_name="results", index=False)
                stats_df.to_excel(writer, sheet_name="stats", index=False)

            methods_found = []
            if has_exact:
                methods_found.append("exact")
            if has_precomputed:
                methods_found.append("precomputed")
            print(
                f"Excel exported to {xlsx_path} "
                f"({len(df)} rows, methods: {', '.join(methods_found)})"
            )
        '''


EPS_LIST = ['0.0', '0.001', '0.01']

EXACT_FILL  = PatternFill("solid", fgColor="D9D9D9")
APPROX_FILLS = {
    '0.0':   PatternFill("solid", fgColor="BDD7EE"),
    '0.001': PatternFill("solid", fgColor="C6EFCE"),
    '0.01':  PatternFill("solid", fgColor="FCE4D6"),
}

COMMON_COLS = ["n", "seed", "instance"]
EXACT_COLS  = ["exact obj value", "exact sol time"]
APPROX_COLS = ["approx pre obj value", "approx pre time", "approx pre nb sols", "ratio"]
STAT_COLS   = EXACT_COLS + APPROX_COLS


def _write_header_block(ws, row1, col_start, label, columns, fill):
    """Write a two-row header block: merged label on row1, column names on row2."""
    end_col = col_start + len(columns) - 1
    ws.merge_cells(
        start_row=row1, start_column=col_start,
        end_row=row1,   end_column=end_col,
    )
    label_cell = ws.cell(row1, col_start)
    label_cell.value = label
    label_cell.font  = Font(bold=True)
    label_cell.fill  = fill

    for j, c in enumerate(columns):
        cell = ws.cell(row1 + 1, col_start + j)
        cell.value = c
        cell.font  = Font(bold=True)
        cell.fill  = fill


def _write_stats_sheet(ws_stats, dfs_by_eps):
    """Fill the stats sheet from a dict {eps: DataFrame}."""
    stats = ["mean", "std", "min", "max"]

    # Build column layout: one block per eps
    # Row 1: eps label (merged); Row 2: column names; Rows 3+: stat values
    col = 2
    ws_stats.cell(1, 1).value = "indicator"
    ws_stats.cell(1, 1).font  = Font(bold=True)

    eps_col_ranges = {}   # eps -> (col_start, col_end)

    # Exact block (written once, independent of eps)
    ws_stats.cell(1, col).value = "Exact"
    ws_stats.cell(1, col).font  = Font(bold=True)
    ws_stats.cell(1, col).fill  = EXACT_FILL
    ws_stats.merge_cells(
        start_row=1, start_column=col,
        end_row=1,   end_column=col + len(EXACT_COLS) - 1,
    )
    for j, c in enumerate(EXACT_COLS):
        cell = ws_stats.cell(2, col + j)
        cell.value = c
        cell.font  = Font(bold=True)
        cell.fill  = EXACT_FILL
    exact_col_start = col
    col += len(EXACT_COLS)

    for eps in EPS_LIST:
        if eps not in dfs_by_eps:
            continue
        fill = APPROX_FILLS[eps]
        ws_stats.cell(1, col).value = f"eps={eps}"
        ws_stats.cell(1, col).font  = Font(bold=True)
        ws_stats.cell(1, col).fill  = fill
        ws_stats.merge_cells(
            start_row=1, start_column=col,
            end_row=1,   end_column=col + len(APPROX_COLS) - 1,
        )
        for j, c in enumerate(APPROX_COLS):
            cell = ws_stats.cell(2, col + j)
            cell.value = c
            cell.font  = Font(bold=True)
            cell.fill  = fill
        eps_col_ranges[eps] = col
        col += len(APPROX_COLS)

    # Stat rows
    # Use the first available df to get exact stats (same for all eps)
    any_df = next(iter(dfs_by_eps.values()))

    for r, stat in enumerate(stats, start=3):
        ws_stats.cell(r, 1).value = stat

        def stat_val(series):
            s = series.dropna()
            if s.empty:
                return None
            return {"mean": s.mean, "std": s.std,
                    "min": s.min, "max": s.max}[stat]()

        # Exact columns
        for j, c in enumerate(EXACT_COLS):
            v = stat_val(any_df[c]) if c in any_df.columns else None
            ws_stats.cell(r, exact_col_start + j).value = v

        # Approx columns per eps
        for eps, df_eps in dfs_by_eps.items():
            c_start = eps_col_ranges[eps]
            for j, c in enumerate(APPROX_COLS):
                v = stat_val(df_eps[c]) if c in df_eps.columns else None
                ws_stats.cell(r, c_start + j).value = v


def _autofit(sheet):
    """Centre all cells and auto-fit column widths."""
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal="center")
    for col_idx in range(1, sheet.max_column + 1):
        letter = get_column_letter(col_idx)
        width = max(
            (len(str(sheet.cell(r, col_idx).value))
             if sheet.cell(r, col_idx).value is not None else 0)
            for r in range(1, sheet.max_row + 1)
        )
        sheet.column_dimensions[letter].width = width + 3



def merge_results(root_folder, output_folder):
    """
    Merge exact + all approximation results (eps=0.0, 0.001, 0.01) into
    one Excel file per n, with one results sheet and one stats sheet.

    Each eps block appears as a clearly labelled, colour-coded column group.
    """
    root   = Path(root_folder)
    output = Path(output_folder)
    output.mkdir(exist_ok=True)

    # Collect all n values across every eps folder
    all_n = set()
    for eps in EPS_LIST:
        eps_dir = root / f"{eps}_eps"
        if eps_dir.exists():
            for f in eps_dir.glob(f"results_n*_eps{eps}.xlsx"):
                n = int(f.stem.split("_n")[1].split("_")[0])
                all_n.add(n)

    for n in sorted(all_n):
        print(f"Processing n={n} ...")

        # Load one DataFrame per eps
        dfs_by_eps = {}
        for eps in EPS_LIST:
            path = root / f"{eps}_eps" / f"results_n{n}_eps{eps}.xlsx"
            if not path.exists():
                print(f"  [warning] {path} not found, skipping eps={eps}")
                continue
            try:
                dfs_by_eps[eps] = pd.read_excel(path, sheet_name="results")
            except Exception as e:
                print(f"  [warning] could not read {path}: {e}")

        if not dfs_by_eps:
            print(f"  No data found for n={n}, skipping.")
            continue

        wb = Workbook()

        # ----------------------------------------------------------------
        # Results sheet
        # ----------------------------------------------------------------
        ws = wb.active
        ws.title = f"n={n}"

        # Row 1 / Row 2 headers
        col = 1
        for c in COMMON_COLS:
            cell = ws.cell(2, col)
            cell.value = c
            cell.font  = Font(bold=True)
            col += 1

        _write_header_block(ws, 1, col, "Exact", EXACT_COLS, EXACT_FILL)
        exact_data_col = col
        col += len(EXACT_COLS)

        eps_data_cols = {}
        for eps in EPS_LIST:
            if eps not in dfs_by_eps:
                continue
            _write_header_block(
                ws, 1, col, f"eps={eps}", APPROX_COLS, APPROX_FILLS[eps]
            )
            eps_data_cols[eps] = col
            col += len(APPROX_COLS)

        # Data rows (start at row 3 because of the two header rows)
        any_df = next(iter(dfs_by_eps.values()))
        for r in range(len(any_df)):
            row_data = any_df.iloc[r]
            data_row = r + 3

            # Common columns
            for j, c in enumerate(COMMON_COLS):
                ws.cell(data_row, j + 1).value = row_data.get(c, None)

            # Exact columns (same for all eps, use any_df)
            for j, c in enumerate(EXACT_COLS):
                ws.cell(data_row, exact_data_col + j).value = row_data.get(c, None)

            # Approx columns per eps
            for eps, df_eps in dfs_by_eps.items():
                if r >= len(df_eps):
                    continue
                c_start = eps_data_cols[eps]
                row_eps = df_eps.iloc[r]
                for j, c in enumerate(APPROX_COLS):
                    ws.cell(data_row, c_start + j).value = row_eps.get(c, None)

        # ----------------------------------------------------------------
        # Stats sheet
        # ----------------------------------------------------------------
        ws_stats = wb.create_sheet("stats")
        _write_stats_sheet(ws_stats, dfs_by_eps)

        # ----------------------------------------------------------------
        # Formatting
        # ----------------------------------------------------------------
        _autofit(ws)
        _autofit(ws_stats)

        out_path = output / f"results_n{n}.xlsx"
        wb.save(out_path)
        print(f"  Saved → {out_path}")

    print("Done.")





def create_latex_tables(results_dir=RESULTS_DIR, weight_type=WEIGHTS_TYPE):
    rows = []

    if weight_type == "linear":
        wgt = "linear weights"

    if weight_type == "random":
        wgt = "random weights"

    if weight_type == "sqrt":
        wgt = r"$w = (\sqrt{n}, 1, \dots, 1)$pyth"

    if weight_type == "s_gini_1.5":
        wgt = r"S-Gini weights ($\delta = 1.5)$"

    if weight_type == "s_gini_2.0":
        wgt = r"S-Gini weights ($\delta = 2.0$)"

    if weight_type == "s_gini_3.0":
        wgt = r"S-Gini weights ($\delta = 3.0)$"
    

    for file in glob.glob(os.path.join(results_dir, "*.xlsx")):
        if "all_stats" in file:
            continue

        m = re.search(r"results_n(\d+)\.xlsx", os.path.basename(file))
        if not m:
            continue

        n = int(m.group(1))

        stats = load_stats_sheet(file)

        row = {"n": n}
        for _, r in stats.iterrows():
            stat = str(r.iloc[0]).lower()
            for col in stats.columns[1:]:
                row[f"{stat}_{col}".lower()]= r[col]   # tout en minuscule pour homogénéiser


        rows.append(row)

    df = pd.DataFrame(rows).sort_values("n")

    print("Colonnes du df agrégé:", [c for c in df.columns if "exact" in c])
    print(df[["n"] + [c for c in df.columns if "exact sol time" in c]])

    # =====================================================
    # TABLEAU TEMPS
    # =====================================================

    latex_time = []

    latex_time.append(r"\begin{table}[h]")
    latex_time.append(r"\centering")
    latex_time.append(r"\footnotesize")
    latex_time.append(r"\caption{Mean execution times (in seconds) for exact and approximate methods with " + f"{wgt}" + r"}")
    latex_time.append(r"\begin{tabular}{c|")
    latex_time.append("S[table-format=4.2(4)] " * 4 + "}")
    latex_time.append(r"\toprule")
    latex_time.append(
        r"$n$ & {Exact} & {$\varepsilon=0$} & {$\varepsilon=10^{-3}$} & {$\varepsilon=10^{-2}$}\\"
    )
    latex_time.append(r"\midrule")

    print(df.dtypes)
    print(df[["mean_exact sol time"]].applymap(type) if "mean_exact sol time" in df.columns else "colonne absente")

    for _, row in df.iterrows():
        exact_mean = get_stat(row, "mean_exact sol time", "mean_exact exact sol time")
        exact_std  = get_stat(row, "std_exact sol time", "std_exact exact sol time")
        exact = (
            f"{exact_mean:.2f} \\pm {exact_std:.2f}"
            if exact_mean is not None and exact_std is not None
            else "{--}"
        )

        approx0_mean = get_stat(row, "mean_approx pre time (eps=0)", "mean_eps=0.0 approx pre time")
        approx0_std  = get_stat(row, "std_approx pre time (eps=0)", "std_eps=0.0 approx pre time")
        approx0 = (
            f"{approx0_mean:.2f} \\pm {approx0_std:.2f}"
            if approx0_mean is not None and approx0_std is not None
            else "  "
        )

        approx1_mean = get_stat(row, "mean_approx pre time (eps=0.001)", "mean_eps=0.001 approx pre time")
        approx1_std  = get_stat(row, "std_approx pre time (eps=0.001)", "std_eps=0.001 approx pre time")
        approx1 = (
            f"{approx1_mean:.2f} \\pm {approx1_std:.2f}"
            if approx1_mean is not None and approx1_std is not None
            else "  "
        )

        approx2_mean = get_stat(row, "mean_approx pre time (eps=0.05)", "mean_eps=0.01 approx pre time")
        approx2_std  = get_stat(row, "std_approx pre time (eps=0.05)", "std_eps=0.01 approx pre time")
        approx2 = (
            f"{approx2_mean:.2f} \\pm {approx2_std:.2f}"
            if approx2_mean is not None and approx2_std is not None
            else "  "
        )

        latex_time.append(
            f"{int(row['n'])} & {exact} & {approx0} & {approx1} & {approx2} \\\\"
        )

    latex_time.append(r"\bottomrule") 
    latex_time.append(r"\end{tabular}") 
    latex_time.append(r"\label{tab:execution_times_" + weight_type + "}") 
    latex_time.append(r"\end{table}")

    # =====================================================
    # TABLEAU RATIOS
    # =====================================================

    df_ratio = df[df["n"] <= 150].sort_values("n")

    latex_ratio = []

    latex_ratio.append(r"\begin{table}[h]")
    latex_ratio.append(r"\centering")
    latex_ratio.append(r"\footnotesize")
    latex_ratio.append(r"\caption{Mean approximation ratios for the approximation methods with " + f"{wgt}" + r"}")
    latex_ratio.append(r"\begin{tabular}{c|" + "S[table-format=1.4]"*len(df_ratio) + "}")
    latex_ratio.append(r"\toprule")

    header = "Method"
    for n in df_ratio["n"]:
        header += f" & {{{int(n)}}}"

    latex_ratio.append(header + r"\\")
    latex_ratio.append(r"\midrule")

    ratio_columns = [
        ("$\\varepsilon=0$", ["mean_ratio (eps=0)", "mean_eps=0.0 ratio"]),
        ("$\\varepsilon=10^{-3}$", ["mean_ratio (eps=0.001)", "mean_eps=0.001 ratio"]),
        ("$\\varepsilon=5\\times10^{-2}$", ["mean_ratio (eps=0.01)", "mean_eps=0.01 ratio"]),
    ]

    for label, keys in ratio_columns:
        line = label
        for _, row in df_ratio.iterrows():
            val = get_stat(row, *keys)
            line += f" & {val:.4f}" if val is not None else " & --"
        latex_ratio.append(line + r"\\")

    latex_ratio.append(r"\bottomrule")
    latex_ratio.append(r"\end{tabular}")
    latex_ratio.append(r"\label{tab:approx_ratios_" + weight_type + "}")
    latex_ratio.append(r"\end{table}")

    with open(os.path.join(results_dir, "table_ratios.tex"), "w") as f:
        f.write("\n".join(latex_ratio))

    with open(os.path.join(results_dir, "table_times.tex"), "w") as f:
        f.write("\n".join(latex_time))

    return "\n".join(latex_time), "\n".join(latex_ratio)




def load_stats_sheet(path):
    """Lit la feuille 'stats', gère à la fois le format plat et le format multi-header."""
    raw = pd.read_excel(path, sheet_name="stats", header=[0, 1])

    # Si ce n'est pas vraiment un multi-header (fichiers "plats"), on retombe en lecture simple
    if all(str(c[1]).startswith("Unnamed") or pd.isna(c[1]) for c in raw.columns[1:]):
        return pd.read_excel(path, sheet_name="stats")

    level0 = pd.Series([c[0] for c in raw.columns]).ffill()
    level1 = [c[1] for c in raw.columns]

    new_cols = []
    for g, s in zip(level0, level1):
        g = "" if pd.isna(g) else str(g).strip()
        s = "" if (pd.isna(s) or str(s).startswith("Unnamed")) else str(s).strip()
        if not s:
            new_cols.append("indicator")
        elif not g or g.startswith("Unnamed"):
            new_cols.append(s)
        else:
            new_cols.append(f"{g} {s}")

    raw.columns = new_cols
    return raw


def get_stat(row, *keys, default=None):
    """Retourne la première valeur non-NaN trouvée parmi les clés possibles."""
    for key in keys:
        if key in row.index and pd.notna(row[key]):
            return row[key]
    return default



# -------------------------------------------------------------------
# Main for command-line execution
# -------------------------------------------------------------------

if __name__ == "__main__":
    n = int(sys.argv[1])
    nb_instances = 30
    method = sys.argv[2]

    test_approx(n, nb_instances, method, True, 0)


