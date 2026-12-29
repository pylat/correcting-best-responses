"""
Instances of the Cournot games.

nonlinear(N, seed): the shared constraints are h = 0.8 H x_ne, with x_ne the equilibrium without
shared constraints (computed by BRF and cached in cache_dir, since it costs one run), sigma_min is
1e-3 times its total output, and x^0 = t 1 with t half the largest value for which t 1 lies in X.

linear(N, seed): h = 0.8 H x_ne with x_ne the equilibrium over the boxes (in closed form), x^0 = 0.
stiff(N, kappa, seed): as linear, with the stiff convex costs of stiff.StiffCournot.
"""

import os

import numpy as np

from .game import Cournot
from .linear import LinearCournot
from .methods import prox_rosen
from .stiff import StiffCournot


def nonlinear(N, seed, cache_dir=None):
    P = Cournot(N, seed=seed)
    path = os.path.join(cache_dir, f'cal_N{N}_s{seed}.npz') if cache_dir else None
    if path and os.path.exists(path):
        x_ne = np.load(path)['x_ne']
    else:
        x_ne, _ = prox_rosen(P, np.ones(N), init='dir', constrained=False, tol=1e-8)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(path, x_ne=x_ne)
    P.calibrate(x_ne)
    x0 = np.full(N, 0.5 * np.min(P.h / (P.H @ np.ones(N))))
    return P, x0


def linear(N, seed):
    P = LinearCournot(N, seed=seed)
    P.calibrate()
    return P, np.zeros(N)


def stiff(N, kappa, seed):
    P = StiffCournot(N, kappa, seed=seed)
    P.calibrate()
    return P, np.zeros(N)
