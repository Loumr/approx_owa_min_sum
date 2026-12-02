"""
instance_generator.py

Regenere les instances exactement comme dans le pipeline original :
    - couts : rng = np.random.default_rng(seed) rejoue dans l'ordre
      croissant d'instance (meme logique que regenerate_instances.py) ;
    - poids : meme formules que le script de generation (linear, s_gini_*,
      sqrt, random) ;
    - k n'est PAS un parametre libre : il est DERIVE du regroupement
      geometrique approximate_weights(W, eps), exactement comme dans
      kfowama_benchmark.py. mu et lambda proviennent aussi de ce
      regroupement.
"""

import numpy as np
from scipy.stats import norm, beta


# Default parameters of the cost generators
FACTORS = [1, 2, 4]
PROP = [0.8, 0.15, 0.05]
COEF = 1
K_HEAVY = 1       # 2_aff : nombre d'agents qui portent tout le coût dans l'affectation A1
NORTA_RHO = 0.6       # norta : corrélation entre deux lignes (agents)
NORTA_RHO_COL = 0.6   # norta : corrélation entre deux colonnes (tâches)
NORTA_ALPHA = 1       # norta : marges Beta(alpha, alpha) ; alpha = 1 -> marges uniformes
GEN_INST = ("uniform", "double_uniform", "heterogene", "same", "2_aff", "norta")


# ----------------------------------------------------------------------
# Couts
# ----------------------------------------------------------------------
def generate_cost_matrices(n, nb_instances, seed=0):
    """Rejoue rng = np.random.default_rng(seed); puis
    rng.integers(1, 10**4, (n, n), dtype=int) dans l'ordre croissant
    d'instance -- meme logique que regenerate_instances.py."""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, 10**4, (n, n), dtype=int).astype(float) for _ in range(nb_instances)]


def generate_cost_matrices_double_uniform(n, nb_instances, prob, seed=0):
    rng = np.random.default_rng(seed)
    instances = []

    for _ in range(nb_instances):
        A = rng.integers(1, 1001, (n, n), dtype=int).astype(float)
        B = rng.integers(5000, 10000, (n, n), dtype=int).astype(float)

        mask = rng.choice([1, 0], (n, n), p=[prob, 1-prob])

        inst = A * mask + B * (1 - mask)

        instances.append(inst)

    return instances


def generate_cost_matrices_heterogene(n, nb_instances, factors, prop=[0.8, 0.15, 0.05], seed=0):
    if len(factors) != len(prop):
        raise ValueError("List of multipliers not the same size as the list of probabilities")
    
    rng = np.random.default_rng(seed)
    factors = np.asarray(factors, dtype=float)
    instances = []

    for _ in range(nb_instances):
        mask = rng.choice(len(prop), size=(n, n), p=prop)
        A = rng.integers(1, 1001, (n, n), dtype=int).astype(float)

        instances.append(A * factors[mask])

    return instances


def generate_cost_matrices_same(n, nb_instances, seed=0):
    rng = np.random.default_rng(seed)
    instances = []

    for _ in range(nb_instances):
        vect_costs = rng.integers(1, 1001, n, dtype=int).astype(float)
        A = np.tile(vect_costs, (n, 1))
        instances.append(A)

    return instances


def generate_cost_matrices_2_aff(n, nb_instances, k=1, S_range=(2000, 8000), seed=0):
    """
    Deux affectations plantées, coûts entiers dans [1, 10000] :
        A1  k agents paient S // k, les autres 1          -> la moins chère au total
        A2  chaque agent paie (S + n - k) // n + d, d in [1, 4]
                                                          -> plus chère au total, équilibrée
    Le min-somme choisit A1, l'OWA (poids décroissants) préfère A2.
    A2 = A1 composée avec un cycle de longueur n : les cases de A1 et A2 ne forment aucune
    autre affectation (le min-somme ne peut pas éviter les agents lourds en mélangeant A1 et A2).
    Les autres cases sont tirées dans [S + 1, 10000], plus chères que tout coût planté.
    """
    if not 1 <= k < n:
        raise ValueError("k must be between 1 and n-1")
    if S_range[1] >= 10000:
        raise ValueError("S must be less than 10000")
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    instances = []

    for _ in range(nb_instances):
        S = int(rng.integers(max(S_range[0], n), S_range[1] + 1))
        C = rng.integers(S + 1, 10001, (n, n)).astype(float)
        A1 = rng.permutation(n)
        order = rng.permutation(n)
        cycle = np.empty(n, dtype=int)
        cycle[order] = np.roll(order, -1)
        A2 = A1[cycle]
        bigM = rng.choice(n, k, replace=False)
        C[rows, A1] = 1
        C[bigM, A1[bigM]] = S // k
        d = int(rng.integers(1, 5))
        C[rows, A2] = (S + n - k) // n + d
        instances.append(C)
    return instances



def generate_cost_matrices_norta(n, nb_instances, rho=NORTA_RHO, rho_col=NORTA_RHO_COL,
                                 c_range=(1, 10001), alpha=NORTA_ALPHA, seed=0):
    """
    Coûts corrélés par la méthode NORTA (NORmal To Anything), entiers dans [c_range[0], c_range[1] - 1].
 
    :param rho: corrélation entre deux lignes, dans [0, 1) : deux agents ont des coûts proches
                pour une même tâche (rho proche de 1 -> famille 'same')
    :param rho_col: corrélation entre deux colonnes, dans [0, 1) : deux tâches ont des coûts
                    proches pour un même agent ; 0 = corrélation entre lignes seulement
    :param c_range: les coûts sont tirés dans [c_range[0], c_range[1])
    :param alpha: marges Beta(alpha, alpha) : alpha < 1 -> coûts concentrés près des bornes,
                  alpha = 1 -> marges uniformes, alpha > 1 -> coûts concentrés au milieu
    :param seed: graine ; les instances sont tirées dans l'ordre, comme les autres familles
 
    Z = L_lignes @ X @ L_colonnes.T (X gaussien indépendant), puis U = Phi(Z), puis la
    fonction de répartition inverse de la loi Beta(alpha, alpha), mise à l'échelle de c_range.
    """
    if not (0 <= rho < 1 and 0 <= rho_col < 1):
        raise ValueError("rho and rho_col must be in [0, 1)")
    rng = np.random.default_rng(seed)
 
    def cholesky_equicorr(r):
        corr_matrix = np.full((n, n), r)
        np.fill_diagonal(corr_matrix, 1.0)
        return np.linalg.cholesky(corr_matrix)
 
    L_row, L_col = cholesky_equicorr(rho), cholesky_equicorr(rho_col)
    instances = []
    for _ in range(nb_instances):
        Z = L_row @ rng.normal(0, 1, size=(n, n)) @ L_col.T
        U_beta = beta.ppf(norm.cdf(Z), a=alpha, b=alpha)
        C = np.floor(c_range[0] + U_beta * (c_range[1] - c_range[0]))
        instances.append(np.clip(C, c_range[0], c_range[1] - 1))
    return instances




# ----------------------------------------------------------------------
# Poids
# ----------------------------------------------------------------------
def s_gini_weights(n, delta):
    k = np.arange(n, -1, -1)
    f = (k / n) ** delta
    return f[:-1] - f[1:]


def get_weights(w_type, n, instance):
    """w_type sous la forme 'linear_weights', 's_gini_1.5_weights',
    'random_weights', 'sqrt_weights' (meme convention que
    regenerate_instances.py)."""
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


# ----------------------------------------------------------------------
# Instance complete : couts + (mu, lambda, k) derives de eps
# ----------------------------------------------------------------------
def generate_instances(n, nb_instances, w_type, cost_seed=0):
    """
    Genere nb_instances instances pour (n, w_type).

    Retourne une liste de dicts :
        {"instance": i, "cost_matrix": ..., "W": ...}
    """
    cost_matrices = generate_cost_matrices(n, nb_instances, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances


def generate_instances_double_uniform(n, nb_instances, w_type, prob, cost_seed=0):
    cost_matrices = generate_cost_matrices_double_uniform(n, nb_instances, prob, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances


def generate_instances_heterogene(n, nb_instances, w_type, factors, prop, cost_seed=0):
    cost_matrices = generate_cost_matrices_heterogene(n, nb_instances, factors, prop, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances



def generate_instances_same(n, nb_instances, w_type, cost_seed=0):
    cost_matrices = generate_cost_matrices_same(n, nb_instances, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances



def generate_instances_2_aff(n, nb_instances, w_type, k=K_HEAVY, cost_seed=0):
    cost_matrices = generate_cost_matrices_2_aff(n, nb_instances, k=k, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances


def generate_instances_norta(n, nb_instances, w_type, rho=NORTA_RHO, rho_col=NORTA_RHO_COL,
                             alpha=NORTA_ALPHA, cost_seed=0):
    cost_matrices = generate_cost_matrices_norta(n, nb_instances, rho=rho, rho_col=rho_col,
                                                 alpha=alpha, seed=cost_seed)
    instances = []
    for i in range(nb_instances):
        W = get_weights(w_type, n, i)
        instances.append({
            "instance": i,
            "cost_matrix": cost_matrices[i],
            "W": W,
        })
    return instances


def _fmt_list(values):
    """[1, 2, 4] -> '1-2-4' ; [0.8, 0.15, 0.05] -> '0.8-0.15-0.05'."""
    return "-".join(f"{v:g}" for v in values)


def instance_tag(gen_inst, factors=FACTORS, prop=PROP, coef=COEF, k=K_HEAVY,
                 rho=NORTA_RHO, rho_col=NORTA_RHO_COL, norta_alpha=NORTA_ALPHA):
    """Sub-folder name identifying the instance family AND its parameters."""
    if gen_inst == "uniform":
        return "uniform"
    if gen_inst == "double_uniform":
        return f"double_uniform_coef{coef:g}"
    if gen_inst == "heterogene":
        return f"heterogene_f{_fmt_list(factors)}_p{_fmt_list(prop)}"
    if gen_inst == "same":
        return "same"
    if gen_inst == "2_aff":
        return f"2_aff_k{int(k)}"
    if gen_inst == "norta":
        return f"norta_r{rho:g}_rc{rho_col:g}_a{norta_alpha:g}"
    raise ValueError(f"unknown gen_inst: {gen_inst}")



def generate_instances_by_type(gen_inst, n, nb_instances, w_type, seed=0,
                               factors=FACTORS, prop=PROP, coef=COEF, k=K_HEAVY,
                               rho=NORTA_RHO, rho_col=NORTA_RHO_COL, norta_alpha=NORTA_ALPHA):
    """Same instances whatever the script that calls it."""
    if gen_inst == "uniform":
        return generate_instances(n, nb_instances, w_type, cost_seed=seed)
    if gen_inst == "double_uniform":
        prob = min(coef / n, 1.0)
        return generate_instances_double_uniform(n, nb_instances, w_type, prob, cost_seed=seed)
    if gen_inst == "heterogene":
        return generate_instances_heterogene(n, nb_instances, w_type, factors, prop, cost_seed=seed)
    if gen_inst == "same":
        return generate_instances_same(n, nb_instances, w_type, cost_seed=seed)
    if gen_inst == "2_aff":
        return generate_instances_2_aff(n, nb_instances, w_type, k=int(k), cost_seed=seed)
    if gen_inst == "norta":
        return generate_instances_norta(n, nb_instances, w_type, rho=rho, rho_col=rho_col,
                                        alpha=norta_alpha, cost_seed=seed)
 
    raise ValueError(f"unknown gen_inst: {gen_inst}")