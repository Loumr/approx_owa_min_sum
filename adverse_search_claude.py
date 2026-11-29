"""
adverse_search.py : recherche locale d'instances adverses pour Min-Lorenz.

On modifie une matrice de coûts entiers (dans [1, c_max]) case par case et on garde les
modifications qui augmentent
        ratio = OWA(solution de Min-Lorenz) / OWA de référence.

Référence :
    n <= 9   optimum exact par énumération de toutes les permutations (ratio exact) ;
    n >  9   meilleure affectation connue (recherche locale par échanges de 2 agents,
             lancée depuis le min-somme, la solution de Min-Lorenz et des affectations
             aléatoires). Comme cette référence est >= l'optimum, le ratio calculé est une
             borne INFÉRIEURE du vrai ratio : une instance trouvée est donc bien adverse.

Usage :
    python adverse_search.py --n 8 --w-type linear_weights --restarts 6 --iters 1500
    python adverse_search.py --n 8 --w-type s_gini_4_weights --variant tiebreak
    python adverse_search.py --n 20 --w-type linear_weights --iters 3000

Les meilleures matrices sont écrites en CSV (une par essai) dans --out-dir.
"""

import argparse
import itertools
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from instance_generator import get_weights


def owa(M, a, W):
    return float(np.sort(M[np.arange(len(a)), a])[::-1] @ W)


def min_lorenz_assign(M, W, variant="v2", eta=1e-6):
    """
    Min-Lorenz : un min-somme par seuil t (valeurs distinctes des coûts), meilleure OWA gardée.
        v1        coûts max(c, t)
        v2        coûts max(c - t, 0)
        tiebreak  coûts max(c - t, 0) + eta * c : départage les égalités vers les coûts bas
    """
    best, best_a = np.inf, None
    for t in np.unique(M):
        if variant == "v1":
            temp = np.maximum(M, t)
        elif variant == "v2":
            temp = np.maximum(M - t, 0)
        else:
            temp = np.maximum(M - t, 0) + eta * M
        _, a = linear_sum_assignment(temp)
        v = owa(M, a, W)
        if v < best:
            best, best_a = v, a
    return best_a, best


class Reference:
    """OWA de référence : optimum exact (n <= 9) ou meilleure affectation connue."""

    def __init__(self, n, W, rng, exact_max_n=9, random_starts=5):
        self.n, self.W, self.rng, self.random_starts = n, W, rng, random_starts
        self.perms = (np.array(list(itertools.permutations(range(n))))
                      if n <= exact_max_n else None)

    @property
    def exact(self):
        return self.perms is not None

    def __call__(self, M, extra_starts=()):
        if self.exact:
            rows = np.arange(self.n)
            return float((np.sort(M[rows, self.perms], axis=1)[:, ::-1] @ self.W).min())
        starts = [linear_sum_assignment(M)[1], *extra_starts]
        starts += [self.rng.permutation(self.n) for _ in range(self.random_starts)]
        return min(self._two_swap(M, a.copy()) for a in starts)

    def _two_swap(self, M, a):
        """Échanges de tâches entre 2 agents tant que l'OWA diminue."""
        val, improved = owa(M, a, self.W), True
        while improved:
            improved = False
            for i in range(self.n - 1):
                for j in range(i + 1, self.n):
                    a[i], a[j] = a[j], a[i]
                    v = owa(M, a, self.W)
                    if v < val - 1e-12:
                        val, improved = v, True
                    else:
                        a[i], a[j] = a[j], a[i]
        return val


def search(n, W, variant, iters, rng, c_max=1000, sigma=150, max_changes=3):
    ref = Reference(n, W, rng)

    def ratio(M):
        a, ml = min_lorenz_assign(M, W, variant)
        return ml / ref(M, extra_starts=[a])

    M = rng.integers(1, c_max + 1, (n, n)).astype(float)
    r = ratio(M)
    for _ in range(iters):
        Q = M.copy()
        k = rng.integers(1, max_changes + 1)                 # 1 à 3 cases modifiées
        i, j = rng.integers(0, n, k), rng.integers(0, n, k)
        Q[i, j] = np.clip(Q[i, j] + rng.normal(0, sigma, k).round(), 1, c_max)
        rq = ratio(Q)
        if rq >= r:                                          # >= : on se déplace sur les plateaux
            M, r = Q, rq
    return M, r, ref.exact


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Recherche d'instances adverses pour Min-Lorenz")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--w-type", default="linear_weights")
    p.add_argument("--variant", choices=["v1", "v2", "tiebreak"], default="v2")
    p.add_argument("--restarts", type=int, default=6)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--c-max", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="../results/adverse")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    W = get_weights(args.w_type, args.n, 0)
    rng = np.random.default_rng(args.seed)
    for restart in range(args.restarts):
        t0 = time.time()
        M, r, exact = search(args.n, W, args.variant, args.iters, rng, c_max=args.c_max)
        kind = "exact" if exact else "borne inférieure"
        path = os.path.join(args.out_dir, f"adverse_{args.variant}_n{args.n}_{args.w_type}_{restart}.csv")
        np.savetxt(path, M.astype(int), fmt="%d", delimiter=",")
        print(f"essai {restart} : ratio Min-Lorenz ({args.variant}) / référence = {r:.4f} ({kind}), "
              f"{time.time() - t0:.0f} s -> {path}", flush=True)
