import numpy as np
from gurobipy import *
from copy import deepcopy
from scipy.optimize import linear_sum_assignment

#--------------------------------------
from dataclasses import dataclass, field

@dataclass
class Assignment:
    """Assignment of tasks to agents with associated costs."""
    id: int
    assignment: np.ndarray  # assignment[i] = task assigned to agent i
    costs: np.ndarray       # costs[i] = cost of agent i for their assigned task

    def __post_init__(self):
        if len(self.assignment) != len(self.costs):
            raise ValueError("assignment and costs must have the same length.")



class PMR_OWA_Solver:
    """
    Version a modele Gurobi PERSISTANT de PMR_OWA : variables et
    contrainte de normalisation construites une seule fois (a
    l'instanciation), contraintes de preference ajoutees UNIQUEMENT pour
    les elements nouveaux de P, objectif seul reconstruit a chaque appel.

    Usage : creer UNE instance par processus d'elicitation independant
    (meme duree de vie que P dans css_threshold/css). Ne PAS reutiliser
    la meme instance entre deux elicitations differentes -- les
    contraintes s'accumuleraient de facon incorrecte.
    """

    def __init__(self, p):
        self.p = p
        self.model = Model()
        self.model.setParam('OutputFlag', 0)

        self.w = np.empty(p, dtype=Var)
        for i in range(p):
            self.w[i] = self.model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name=f"w_{i}")
        self.model.addConstr(quicksum(self.w[i] for i in range(p)) == 1)
        self.model.addConstrs(self.w[i] >= self.w[i+1] for i in range(p-1)) 
        self.model.update()

        self._n_constraints_added = 0

    def __call__(self, x_, y_, p, P, hypothesis=None):
        assert p == self.p, "PMR_OWA_Solver instancie pour une autre taille p"

        for u_, v_ in P[self._n_constraints_added:]:
            u = np.sort(u_.costs)[::-1]
            v = np.sort(v_.costs)[::-1]
            self.model.addConstr(quicksum(self.w[i] * (v[i] - u[i]) for i in range(p)) >= 0)
        self._n_constraints_added = len(P)

        x = np.sort(x_.costs)[::-1]
        y = np.sort(y_.costs)[::-1]
        self.model.setObjective(quicksum(self.w[i] * (x[i]-y[i]) for i in range(p)), sense=GRB.MAXIMIZE)

        self.model.optimize()

        if self.model.status == GRB.OPTIMAL:
            return self.model.objVal
        print("Did not converge to optimal solution.")
        return None
    
# ----------------------------------------------------------------------------
# Minimax regret functions
# ----------------------------------------------------------------------------


def PMR_OWA(x_, y_, p, P, hypothesis=None):
    '''
    Computes the pairwise max regret of alternative x with respect to y
    for OWA functions that agree with the preferences in P with Gurobi solver.
    Input: - x_: alternative (np.array of size p with value of solution for each criterion)
           - y_: alternative (np.array of size p with value of solution for each criterion)
           - p: int, number of criteria
           - P: list of preferences (list of tuples of two alternatives)
           - hypothesis: string (additional information about the DM's preferences)
    Output: float: pairwise max regret'''
    # Sort vectors
    x = deepcopy(x_)
    y = deepcopy(y_)
    x = np.sort(x.costs)[::-1]  # Sort in descending order
    y = np.sort(y.costs)[::-1]  # Sort in descending order

    # Create Gurobi model
    pmr_owa = Model()

    # Add variables to define the weighted average function
    w = np.empty(p, dtype=Var) 
    for i in range(p):
        w[i] = pmr_owa.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name=f"w_{i}")

    # Set objective function
    pmr_owa.setObjective(quicksum(w[i] * (x[i]-y[i]) for i in range(p)), sense=GRB.MAXIMIZE)

    # Add constraints
    pmr_owa.addConstr(quicksum(w[i] for i in range(p)) == 1)  # contrainte de normalisation
    pmr_owa.addConstrs(w[i] >= w[i+1] for i in range(p-1))  # contrainte de monotonie

    # Constraints due to the hypothesis
    if hypothesis == "linear":
        a = pmr_owa.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="a")
        b = pmr_owa.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="b")
        pmr_owa.addConstrs(w[i] == -a * i + b  for i in range(p))  # linearity constraint

    if hypothesis == "s_gini":
        pass

    
    # Constraints due to already known preferences
    for pref in P:
        u_, v_ = pref
        u = deepcopy(u_)
        v = deepcopy(v_)
        u = np.sort(u.costs)[::-1]  # Sort in descending order
        v = np.sort(v.costs)[::-1]  # Sort in descending order
        pmr_owa.addConstr(quicksum(w[i] * (v[i] - u[i]) for i in range(p)) >= 0)
    
    # Optimize
    pmr_owa.setParam('OutputFlag', 0)
    pmr_owa.optimize()

    # Get value of PMR
    if pmr_owa.status == GRB.OPTIMAL:
        PMR = pmr_owa.objVal
        return PMR
    else:
        print("Did not converge to optimal solution.")



def MR(x, X, p, funct, P=[], hypothesis=None, dominated=None, eps=1e-9, curr_minmax=np.inf):
    '''
    Computes the max regret for alternative x with regards to set of alternatives X.
    Input: - x(Assignment): alternative
           - X(list(Assignment)): list of possible assignments
           - p(int): number of criteria
           - funct(function): type of agregator (PMR_WA, PMR_OWA, PMR_C)
           - P(list(tuple)): list of preferences (list of tuples of two alternatives)
           - dominated(set or None): if a set is given, the id of every y such that
             PMR(x, y) < -eps (y strictly dominated by x for all weights compatible
             with P) is added to it. None = no bookkeeping (default behaviour).
    Output: float: max regret'''
    mr = -np.inf
    res_y = []
    for y in X:
        if np.all(x.costs==y.costs):  # Skip if x and y are equivalent
            continue
        pmr_y = funct(x, y, p, P, hypothesis)
        if dominated is not None and pmr_y < -eps:
            dominated.add(y.id)
        if pmr_y > mr:
            mr = pmr_y
            res_y = [y]
            if mr > curr_minmax + eps:
                return None, None
        elif pmr_y == mr:
            res_y.append(y)
    return mr, res_y



def MMR(X, funct, P=[], hypothesis=None, delete_sols=False, prune=True):
    '''
    Computes the minimax regret of set of alternatives X.
    Input: - X(list(Assignment)): list of possible assignments
           - funct(function): type of aggregator (PMR_WA, PMR_OWA, PMR_C)
           - P(list(tuple)): list of preferences (list of tuples of two alternatives)
           - delete_sols(bool): if True, alternatives found strictly dominated
             (PMR(x, y) < 0 for some x) are removed from X IN PLACE (X[:] = ...) once
             the pass is over, and skipped in the outer loop. Does not change the MMR.
    Output: mmr(float): minimax regret, res_x(list): list of alternatives that minimize the max regret,
            res_x_y(list): list of lists of alternatives that maximize the regret for each alternative in res_x
    '''
    mmr = np.inf
    p = np.shape(X[0].assignment)[0]  # number of criteria
    res_x = []
    res_x_y = []
    dominated = set() if delete_sols else None
    curr_minmax = np.inf

    for i, x in enumerate(X):
        if delete_sols and x.id in dominated:
            continue  # a dominated alternative can never minimize the max regret
        mr_x, res_xy = MR(x, X, p, funct, P, hypothesis, dominated, curr_minmax=(curr_minmax if prune else np.inf))
        if mr_x is not None:
            if mr_x < mmr:
                mmr = mr_x
                curr_minmax = mmr
                res_x = [x]
                res_x_y = [res_xy]
            elif mr_x == mmr:
                res_x.append(x)
                res_x_y.append(res_xy)

    if delete_sols and dominated:
        X[:] = [x for x in X if x.id not in dominated]
        keep = [k for k, x in enumerate(res_x) if x.id not in dominated]
        res_x = [res_x[k] for k in keep]
        res_x_y = [[y for y in res_x_y[k] if y.id not in dominated] for k in keep]
    return mmr, res_x, res_x_y



# ----------------------------------------------------------------------------
# Minimization of the sum of costs per agent functions
# ----------------------------------------------------------------------------


def get_sols_min_sum(cost_matrix):
    """
    Computes the set of unique solutions that minimize the sum of the costs per agent using the Hungarian algorithm (linear sum assignment).
    :param cost_matrix: Cost matrix (2D numpy array)
    :return: List of unique solutions (Assignment objects) that minimize the sum of the costs per agent for the modified cost matrices.
    """

    costs = cost_matrix.copy()
    n = np.shape(costs)[0]
    _, assign = linear_sum_assignment(costs)

    unique_assigns = set()
    unique_assigns.add(tuple(assign))

    for t in np.unique(costs)[1::]:
        # Compute the temporary cost matrix where costs smaller than t are replaced by t
        temp_costs_t = np.maximum(costs, t)

        # Compute assignment minimizing the sum of the costs per agent with costs temp_costs_t
        _, assign_t = linear_sum_assignment(temp_costs_t)

        # Keep unique cost vectors
        unique_assigns.add(tuple(assign_t))
    
    X = []
    for i, sol in enumerate(unique_assigns):
        assignment = Assignment(i, np.array(sol), costs[np.arange(n), sol])
        X.append(assignment)
    
    return X


def get_sols_min_sum_v2(cost_matrix):
    """
    Same as get_sols_min_sum, with the costs of Min-Lorenz v2: max(c - t, 0) instead of
    max(c, t), and early stop as soon as an assignment of cost 0 is found (all its costs
    are <= t: it stays optimal for every larger threshold, later ones would only be ties).
    :param cost_matrix: Cost matrix (2D numpy array)
    :return: List of unique solutions (Assignment objects), in the order they were found.
    """
    costs = cost_matrix.copy()
    n = np.shape(costs)[0]
    rows = np.arange(n)
    _, assign = linear_sum_assignment(costs)

    unique_assigns = {tuple(assign): None}       # dict: keeps the order in which solutions are found

    for t in np.unique(costs)[1::]:
        temp_costs_t = np.maximum(costs - t, 0)
        _, assign_t = linear_sum_assignment(temp_costs_t)
        unique_assigns[tuple(assign_t)] = None
        if temp_costs_t[rows, assign_t].sum() <= 1e-9:
            break

    return [Assignment(i, np.array(sol), costs[rows, np.array(sol)])
            for i, sol in enumerate(unique_assigns)]



def get_sols_min_lorenz(cost_matrix, X=None):
    """
    Computes the set of solutions that minimize the Lorenz components (sum of the k largest
    costs, k = 1..n) among the solutions of X (by default the min_sum set, which contains an
    exact minimizer of every component). Ties are broken lexicographically, so that no returned
    solution is Lorenz-dominated.
    :param cost_matrix: Cost matrix (2D numpy array)
    :param X: List of Assignment objects that minimize the sum of the costs per agent
    :return: List of Assignment objects (one per distinct minimizer).
    """
    if X is None:
        X = get_sols_min_sum(cost_matrix)

    costs = cost_matrix.copy()
    rows = np.arange(np.shape(costs)[0])
    S = np.array([X[i].assignment for i in range(len(X))])  # Array of assignments for the solutions in X
    C = costs[rows[None, :], S]  # Costs per agent for the solutions in X
    L = np.cumsum(-np.sort(-C, axis=1), axis=1)  # Lorenz matrix: L[i, j] = sum of the (j+1) largest costs of solution i

    n = L.shape[1]
    best = set()
    for k in range(n):
        # primary key = L_k, then the other components (np.lexsort: last key = primary)
        order = [k] + [j for j in range(n) if j != k]
        best.add(int(np.lexsort(L[:, order[::-1]].T)[0]))
    return [X[i] for i in sorted(best)]



def remove_dominated(X, lorenz=False, tol=1e-9):
    """
    Removes dominated solutions from X (list of Assignment). Original ids are kept.
    lorenz=False : componentwise dominance on the cost vectors sorted in decreasing
                   order (valid for any OWA weights w >= 0).
    lorenz=True  : Lorenz dominance, i.e. componentwise dominance on the cumulative
                   sums of those sorted vectors (valid only if the OWA weights are
                   non-increasing -- make sure PMR_OWA_Solver enforces it).
    Among equivalent vectors, the first one is kept.
    """
    if len(X) <= 1:
        return list(X)

    S = np.sort(np.array([x.costs for x in X], dtype=float), axis=1)[:, ::-1]
    if lorenz:
        S = np.cumsum(S, axis=1)

    keep = []
    for i in range(len(X)):
        le = np.all(S <= S[i] + tol, axis=1)   # S[j] <= S[i] everywhere
        lt = np.any(S < S[i] - tol, axis=1)    # and strictly smaller somewhere
        strictly_dominated = (le & lt).any()
        equal = le & ~lt                        # equivalent vectors (includes i itself)
        equal[i] = False
        duplicate_of_earlier = equal[:i].any()
        if not (strictly_dominated or duplicate_of_earlier):
            keep.append(X[i])
    return keep



def unique_solutions(X):
    """
    Removes duplicates from X (list of Assignment), keeping the first occurrence and the
    original ids. Two solutions are duplicates if they have the same multiset of costs
    (same sorted cost vector): this covers the same assignment found twice, and different
    assignments that are interchangeable for ANY OWA function. Raises if ids are not unique
    (MMR(..., delete_sols=True) identifies solutions by id).
    """
    seen, out = set(), []
    for x in X:
        key = tuple(np.sort(np.asarray(x.costs, dtype=float)))
        if key in seen:
            continue
        seen.add(key)
        out.append(x)
    ids = [x.id for x in out]
    if len(set(ids)) != len(ids):
        raise ValueError("Assignment ids are not unique in X: build X with unique ids.")
    return out