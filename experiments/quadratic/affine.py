"""
Quadratic games with affine coupling constraints: the runs behind the top rows of Figures 1 and 2.

With extra=True the runs also include the linesearch variants of BRF and BR^2 (config.AFFINE['extra']),
which the paper does not show.
"""

import os

import common
import config
import runners
import plots as qp

import numpy as np

from gnep.quadratic.game import QuadraticGame

EXP = 'quadratic/affine'
Q, S = config.QUADRATIC, config.AFFINE


def grid():
    return [(k, Q['m0']) for k in Q['kappas']] + [(Q['kappa_m'], m) for m in Q['ms']]


def task(job):
    kappa, m, seed, key = job
    path = common.result_path(EXP, qp.name(kappa, m, seed, key))
    if os.path.exists(path):
        return None
    P = QuadraticGame(kappa=kappa, m=m, seed=seed)
    fn, kw = runners.QUADRATIC[key]
    _, hist = fn(P, np.zeros(P.n), tol=config.TOL, max_iter=S['budget'], **kw)
    common.save(path, hist, L=P.L, LF=P.LF, kappa=kappa, m=m, seed=seed, method=key, tol=config.TOL,
                budget=S['budget'])
    return f"res {hist[-1]['res']:.1e} qp {hist[-1]['qp']}"


def jobs(seeds, extra=False):
    methods = S['methods'] + (S['extra'] if extra else [])
    return [(k, m, s, key) for k, m in grid() for s in seeds for key in methods]


def plot_extra(seeds, out, extra=False):
    """This game alone (not in the paper)."""
    methods = S['methods'] + (S['extra'] if extra else [])
    qp.sweeps(EXP, methods, Q, config.TOL, seeds, os.path.join(out, 'lq_sweeps.pdf'))
    qp.traces(EXP, methods, Q, config.TOL, S['trace_xmax'], os.path.join(out, 'lq_traces.pdf'))
