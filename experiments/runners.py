"""
The method settings of every experiment, by key. A key names one method with one choice of
parameters; the experiment scripts and the figures refer to methods only through these keys.
"""

import common  # noqa: F401  (single-threaded linear algebra, before numpy is imported)

import numpy as np

from gnep.quadratic import methods as qm
from gnep.cournot.methods import prox_rosen, relaxation
from gnep.cournot.br2 import korp_adaptive
from gnep.cournot.projection import tseng_proj, agraal_proj, adafrb_proj
from gnep.cournot.lifted import tseng_lifted, agraal_lifted, adafrb_lifted

# ------------------------------------------------------------------------------ quadratic games
# key: (function, keyword arguments); every function takes (P, x0, tol, max_iter)
QUADRATIC = {
    'ours':     (qm.prox_rosen, {}),                         # BRF, 0.99 / L
    'korp':     (qm.korp, {'variant': 'base'}),              # BR^2, 0.99 / L
    'korp5':    (qm.korp, {'variant': 'IV'}),                # FastBR^2, 0.99 / L
    'ours_ls':  (qm.prox_rosen_ls, {'growth': 1.1}),         # BRF, linesearch, gamma_{k,0} = 1.1 gamma_{k-1}
    'korp_ls':  (qm.korp_ls, {'warm': 1.1}),                 # BR^2, linesearch, gamma_{k,0} = 1.1 gamma_{k-1}
    'relax':    (qm.relaxation, {}),
    'tseng':    (qm.tseng, {}),                              # 0.99 / L_F
    'agraal':   (qm.agraal, {}),
    'adafrb':   (qm.adafrb, {'a': 1.0}),
    'tseng_l':  (qm.tseng_lifted, {}),                       # KKT reformulation
    'agraal_l': (qm.agraal_lifted, {}),
    'adafrb_l': (qm.adafrb_lifted, {'a': 1.0}),
}


# ------------------------------------------------------------------------------- Cournot games
def cournot_nonlinear(name, P, x0, budget, inner_tol, tol, max_iter=10 ** 7):
    """Nonlinear demand (not in the paper): L is unknown, so our methods use linesearches that start
    from 0.9 / ||Jac_2 F(x0, x0)||."""
    kw = dict(tol=tol, max_units=budget, max_iter=max_iter)
    rho0 = P.jac2_norm(x0)
    g00 = min(1e6, 0.9 / rho0) if rho0 > 0 else 1e6
    if name == 'ours-warm':     # BRF, gamma_{k,0} = 1.1 gamma_{k-1}
        return prox_rosen(P, x0, init='growth', gam_const=g00 / 1.1, growth=1.1, inner_tol=inner_tol, **kw)
    if name in ('ours-rho', 'ours-dir', 'ours-const'):      # BRF, other initializations
        return prox_rosen(P, x0, init=name[5:], inner_tol=inner_tol, **kw)
    if name == 'korp-warm':     # BR^2, gamma_{k,0} = 1.1 gamma_{k-1}
        return korp_adaptive(P, x0, gam0=g00, variant='base', warm=1.1, inner_tol=inner_tol, **kw)
    if name == 'korp-ls':       # BR^2, nonincreasing stepsize (the linesearch of the analysis)
        return korp_adaptive(P, x0, gam0=g00, variant='base', inner_tol=inner_tol, **kw)
    if name == 'flex4-ls':      # FastBR^2, nonincreasing stepsize
        return korp_adaptive(P, x0, gam0=g00, variant='IV', inner_tol=inner_tol, **kw)
    if name == 'relaxation':
        return relaxation(P, x0, gam=1.0, inner_tol=inner_tol, **kw)
    if name == 'tseng-proj':    # linesearch
        return tseng_proj(P, x0, **kw)
    if name == 'agraal-proj':
        return agraal_proj(P, x0, **kw)
    if name == 'adafrb1-proj':
        return adafrb_proj(P, x0, alpha=1.0, **kw)
    if name == 'tseng':         # KKT reformulation
        return tseng_lifted(P, x0, **kw)
    if name == 'agraal':
        return agraal_lifted(P, x0, **kw)
    if name == 'adafrb1':
        return adafrb_lifted(P, x0, alpha=1.0, **kw)
    raise ValueError(name)


def cournot_linear(name, P, x0, budget, inner_tol, tol, stepsize=0.99, res_every=10, max_iter=10 ** 7):
    """Linear demand, with the data of Bigi and Passacantando or with stiff costs: L and L_F are
    known, so our methods use stepsize / L and Tseng's method stepsize / L_F. The budget ends the
    runs, and max_iter only lifts the iteration caps of the solvers (their default of 5000 stops BRF
    and BR^2 early for N = 100). res_every applies to the lifted methods only."""
    kw = dict(tol=tol, max_units=budget, max_iter=max_iter)
    gam = stepsize / P.L
    if name == 'algI':          # BRF
        return prox_rosen(P, x0, init='const', gam_const=gam, nu=1e10, inner_tol=inner_tol, **kw)
    if name in ('korp', 'flex4'):   # BR^2, FastBR^2
        return korp_adaptive(P, x0, gam0=gam, variant='base' if name == 'korp' else 'IV', fixed=True,
                             inner_tol=inner_tol, **kw)
    if name == 'tseng-proj':    # F is affine with Jacobian A
        A = np.diag(2 * P.ai + P.d) + np.outer(P.d, np.ones(P.N))
        return tseng_proj(P, x0, gam_const=stepsize / np.linalg.norm(A, 2), **kw)
    if name == 'agraal-proj':
        return agraal_proj(P, x0, **kw)
    if name == 'adafrb1-proj':
        return adafrb_proj(P, x0, alpha=1.0, **kw)
    if name == 'tseng':
        return tseng_lifted(P, x0, res_every=res_every, **kw)
    if name == 'agraal':
        return agraal_lifted(P, x0, res_every=res_every, **kw)
    if name == 'adafrb1':
        return adafrb_lifted(P, x0, alpha=1.0, res_every=res_every, **kw)
    raise ValueError(name)
