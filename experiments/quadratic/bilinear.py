"""
Bilinear games, that is, the quadratic games with affine coupling constraints and Q_i = 0 for all
players (Figure 3).
"""

import os

import common
import config
import runners
import plots as qp

import numpy as np

from gnep.quadratic.game import QuadraticGame

EXP = 'quadratic/bilinear'
Q, B = config.QUADRATIC, config.BILINEAR


def task(job):
    seed, key = job
    path = common.result_path(EXP, qp.name(B['kappa'], B['m'], seed, key, B['n_singular']))
    if os.path.exists(path):
        return None
    P = QuadraticGame(kappa=B['kappa'], m=B['m'], seed=seed, n_singular=B['n_singular'])
    fn, kw = runners.QUADRATIC[key]
    _, hist = fn(P, np.zeros(P.n), tol=config.TOL, max_iter=B['budget'], **kw)
    common.save(path, hist, L=P.L, LF=P.LF, kappa=B['kappa'], m=B['m'], n_singular=B['n_singular'], seed=seed,
                method=key, tol=config.TOL, budget=B['budget'])
    return f"res {hist[-1]['res']:.1e} qp {hist[-1]['qp']}"


def jobs(seeds):
    return [(s, key) for s in seeds for key in B['methods']]
