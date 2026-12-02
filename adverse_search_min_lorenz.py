"""
adverse_search_min_lorenz.py: local search to find hard instances for min_lorenz

Usage: 
    python adverse_search_min_lorenz.PY --n 10 --w_type linear_weights
"""

import argparse
import itertools
import os
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

from instance_generator import get_weights

def owa_value(costs_vec, W):
    """OWA : coûts triés par ordre décroissant, pondérés par W (décroissant)."""
    return float(np.dot(W, np.sort(costs_vec)[::-1]))