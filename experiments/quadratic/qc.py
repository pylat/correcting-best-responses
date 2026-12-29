"""
Quadratic games with quadratic coupling constraints: the runs behind the bottom rows of Figures 1
and 2.

For Tseng's method, aGRAAL, and adaFRB_1, the residual (which costs a projection onto X) is
evaluated at every 10th iteration only.
"""

import os

import common
import config
import runners
import plots as qp

import numpy as np

from gnep.quadratic.qc import QCGame

EXP = 'quadratic/qc'
Q, S = config.QUADRATIC, config.QC


def grid():
    return [(k, Q['m0']) for k in Q['kappas']] + [(Q['kappa_m'], m) for m in Q['ms']]


def task(job):
    kappa, m, seed, key = job
    path = common.result_path(EXP, qp.name(kappa, m, seed, key))
    if os.path.exists(path):
        return None
    P = QCGame(kappa=kappa, m=m, seed=seed)
    if key in S['sparse_residual']:
        full, calls = P.residual, [0]

        def sparse_residual(x):
            calls[0] += 1
            return full(x) if calls[0] % S['res_every'] == 0 else np.nan
        P.residual = sparse_residual
    fn, kw = runners.QUADRATIC[key]
    _, hist = fn(P, np.zeros(P.n), tol=config.TOL, max_iter=S['budget'], **kw)
    common.save(path, hist, L=P.L, LF=P.LF, polish_fail=P.polish_fail, kappa=kappa, m=m, seed=seed,
                method=key, tol=config.TOL, budget=S['budget'])
    return f"res {np.nanmin([r['res'] for r in hist]):.1e} qp {hist[-1]['qp']}"


def jobs(seeds):
    js = [(k, m, s, key) for k, m in grid() for s in seeds for key in S['methods']]
    js.sort(key=lambda j: (j[3] not in S['sparse_residual'], -j[0]))     # long runs first
    return js


def plot_extra(seeds, out):
    """This game alone (not in the paper)."""
    qp.sweeps(EXP, S['methods'], Q, config.TOL, seeds, os.path.join(out, 'qc_sweep.pdf'))
    qp.traces(EXP, S['methods'], Q, config.TOL, [S['trace_xmax']] * len(Q['kappas']),
              os.path.join(out, 'qc_traces.pdf'))
