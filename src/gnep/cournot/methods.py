"""
BRF and the relaxation method on the Cournot games.

    prox_rosen   BRF (Algorithm I) with backtracking linesearch and several initializations
    relaxation   the relaxation method of von Heusinger and Kanzow with the regularized Nikaido-Isoda
                 function

Every method records, after each iteration, the cumulative counts of the problem (grad, obj, hess,
matvec, subproblem) and the natural residual of its current output. The residual is a certificate
computed outside the method and is not counted.
"""

import numpy as np

from .subproblem import best_response


def _snapshot(P, hist, res, **extra):
    row = dict(P.count)
    if hasattr(P, 'clock'):
        row['time'] = P.clock()
    row['res'] = res
    row.update(extra)
    hist.append(row)


# ======================================================================== BRF
def prox_rosen(P, x0, init='rho', nu=0.98, eta=0.5, nu_bar=0.9, gam_bar=1e6,
               gam_const=1.0, growth=1.1, tol=1e-8, max_units=10 ** 5, max_iter=5000,
               constrained=True, inner_tol=1e-8):
    """
    BRF with backtracking linesearch. Initializations of gamma_{k,0}:
      'const' : gam_const at every iteration
      'growth': growth * gamma_{k-1}, starting from gam_const
      'rho'   : min{gam_bar, nu_bar / ||Jac_2 F(x^k, x^k)||}
      'dir'   : min{gam_bar, nu_bar / rho_k}, rho_k = ||Jac_2 F(x^k, x^k) d|| / ||d|| with d the
                previous displacement x^{k-1} - xbar^{k-1} (one Jacobian-vector product);
                'rho' at k = 0. Since rho_k <= ||Jac_2 F||, this is never smaller than 'rho'.
    """
    P.reset_counts()
    hist = []
    x = x0.copy()
    xbar = x0.copy()
    gam = gam_const
    for k in range(max_iter):
        if init == 'const':
            g0 = gam_const
        elif init == 'growth':
            g0 = growth * gam
        elif init == 'dir' and k > 0:
            nd = np.linalg.norm(dprev)
            rho = np.linalg.norm(P.jac2_vec(x, dprev)) / nd if nd > 0 else 0.0
            g0 = gam_bar if rho == 0 else min(gam_bar, nu_bar / rho)
        else:
            rho = P.jac2_norm(x)
            g0 = gam_bar if rho == 0 else min(gam_bar, nu_bar / rho)
        gam = g0
        trials = 0
        while True:
            trials += 1
            xbar, st = best_response(P, x, gam, xbar, tol=inner_tol, constrained=constrained)
            Fbb = P.F2(xbar, xbar)
            Fbx = P.F2(xbar, x)
            d = xbar - x
            if gam ** 2 * np.sum((Fbb - Fbx) ** 2) <= nu ** 2 * np.sum(d ** 2):
                break
            gam *= eta
        dprev = x - xbar
        R = (x - xbar) / gam + Fbb - Fbx
        x = x - gam * R
        res = P.residual(xbar) if constrained else np.linalg.norm(xbar - np.maximum(xbar - P.F(xbar, False), 0))
        _snapshot(P, hist, res, gam=gam, g0=g0, backtracks=trials - 1, status=st)
        if res <= tol or P.count['grad'] >= max_units:
            break
    return xbar, hist


# ======================================================= relaxation method
def relaxation(P, x0, gam=1.0, sigma=1e-4, beta=0.5, tol=1e-8, max_units=10 ** 5, max_iter=5000,
               inner_tol=1e-8):
    """
    Relaxation method with the regularized Nikaido-Isoda function,
        x+ = x + t (Z(x) - x),  Z(x) = argmin_{y in X} sum_i f_i(y_i, x_{-i}) + 1/(2 gam)||y - x||^2,
    with t = beta^l the largest such that V(x + t d) <= V(x) - sigma t^2 ||d||^2, where
    V(x) = sum_i [f_i(x) - f_i(Z_i(x), x_{-i})] - 1/(2 gam)||x - Z(x)||^2.
    Each evaluation of V solves one subproblem.
    """
    P.reset_counts()
    hist = []

    def V_and_Z(x, w0):
        Z, st = best_response(P, x, gam, w0, tol=inner_tol)
        c = P.rivals(x)
        P.count['obj'] += 2
        fx = np.sum(P.phi(x) - x * P.p(x + c))
        fZ = np.sum(P.phi(Z) - Z * P.p(Z + c))
        return fx - fZ - np.sum((x - Z) ** 2) / (2 * gam), Z, st

    x = x0.copy()
    V, Z, st = V_and_Z(x, x)
    for k in range(max_iter):
        d = Z - x
        t, trials = 1.0, 0
        while True:
            trials += 1
            xt = x + t * d
            Vt, Zt, st = V_and_Z(xt, Z)
            if Vt <= V - sigma * t ** 2 * np.sum(d ** 2) or t < 1e-12:
                break
            t *= beta
        x, V, Z = xt, Vt, Zt
        res = P.residual(x)
        _snapshot(P, hist, res, t=t, backtracks=trials - 1, status=st)
        if res <= tol or P.count['grad'] >= max_units:
            break
    return x, hist
