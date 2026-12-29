"""
Projection versions of Tseng's method, aGRAAL, and adaFRB_1 for the Cournot games, applied to
0 in F(x) + N_X(x) with one or more projections onto X per iteration (P.proj_X, exact).

Counts: 'proj' (projections onto X, the cost unit of the paper) and 'grad' (evaluations of F).
Parameters mirror the lifted versions in lifted.py (in particular aGRAAL starts from alpha = 1, as
agraal_lifted does). The budget max_units counts evaluations of F, as for all Cournot runs.
"""

import numpy as np

from .methods import _snapshot


def _proj(P, v):
    P.count['proj'] += 1
    return P.proj_X(v)


def _start(P):
    P.reset_counts()
    P.count['proj'] = 0


def tseng_proj(P, x0, gam0=1.0, nu=0.98, eta=0.5, growth=1.1, gam_const=None, tol=1e-8,
               max_units=10 ** 5, max_iter=10 ** 6):
    """Tseng's method. With gam_const, the constant stepsize gam_const; otherwise the linesearch
    gam ||F(xb) - F(x)|| <= nu ||xb - x||, first trial growth * gam_{k-1}, factor eta."""
    _start(P)
    hist = []
    x = x0.copy()
    Fx = P.F(x)
    gam = (gam_const if gam_const is not None else gam0 / growth)
    for k in range(max_iter):
        trials = 0
        if gam_const is None:
            gam *= growth
        while True:
            trials += 1
            xb = _proj(P, x - gam * Fx)
            Fxb = P.F(xb)
            if not (np.all(np.isfinite(Fxb)) and np.all(np.isfinite(Fx))):
                raise FloatingPointError('non-finite F in Tseng linesearch')
            if gam_const is not None or gam * np.linalg.norm(Fxb - Fx) <= nu * np.linalg.norm(xb - x):
                break
            gam *= eta
        x = xb - gam * (Fxb - Fx)
        Fx = P.F(x)
        res = P.residual(xb)
        _snapshot(P, hist, res, gam=gam, backtracks=trials - 1)
        if res <= tol or P.count['grad'] >= max_units:
            break
    return xb, hist


def agraal_proj(P, x0, tol=1e-8, max_units=10 ** 5, max_iter=10 ** 6):
    """aGRAAL, as agraal_lifted with the projection onto X."""
    _start(P)
    hist = []
    var_phi = (np.sqrt(5) + 1) / 2
    phi = (1 + var_phi) / 2
    gamma = 1 / phi + 1 / phi ** 2
    alpha, theta = 1.0, phi
    xk = x0.copy()
    x_bar_prev = xk.copy()
    Fx_prev = P.F(xk)
    x_prev = xk
    xk = _proj(P, xk)
    Fxk = P.F(xk)
    _snapshot(P, hist, P.residual(xk))
    for k in range(max_iter):
        alpha_prev, theta_prev = alpha, theta
        dx, dF = np.linalg.norm(xk - x_prev), np.linalg.norm(Fxk - Fx_prev)
        if dF != 0:
            alpha = min(gamma * alpha_prev, (phi * theta_prev / (4 * alpha_prev)) * (dx ** 2 / dF ** 2), 1e10)
        else:
            alpha = min(gamma * alpha, 1e10)
        x_bar = ((phi - 1) * xk + x_bar_prev) / phi
        x_next = _proj(P, x_bar - alpha * Fxk)
        F_next = P.F(x_next)
        res = P.residual(x_next)
        _snapshot(P, hist, res, gam=alpha)
        if res <= tol or P.count['grad'] >= max_units:
            return x_next, hist
        x_prev, Fx_prev, x_bar_prev = xk, Fxk, x_bar
        xk, Fxk = x_next, F_next
        theta = (alpha / alpha_prev) * phi
    return xk, hist


def adafrb_proj(P, x0, alpha=1.0, gam0=0.01, tol=1e-8, max_units=10 ** 5, max_iter=10 ** 6):
    """adaFRB_alpha, as adafrb_lifted with the projection onto X."""
    _start(P)
    hist = []
    rho = 1.0
    beta = min(2 / 3 + 2 * alpha / 5, (1 + np.sqrt(1 + 4 / alpha)) / 2)
    x_prev = x0.copy()
    F_prev = P.F(x_prev)
    xk = _proj(P, x_prev)
    Fxk = P.F(xk)
    _snapshot(P, hist, P.residual(xk))
    gam = gam0
    for k in range(max_iter):
        dx = np.linalg.norm(xk - x_prev)
        Lk = np.linalg.norm(Fxk - F_prev) / dx if dx > 0 else 0.0
        cbound = 1 / ((7 - alpha) * gam * Lk) if Lk > 0 else np.inf
        rho_next = min(np.sqrt(1 / alpha + rho), beta, cbound)
        gam_next = gam * rho_next
        x_next = _proj(P, xk - gam_next * (Fxk + alpha * rho_next * (Fxk - F_prev)))
        F_next = P.F(x_next)
        res = P.residual(x_next)
        _snapshot(P, hist, res, gam=gam_next)
        if res <= tol or P.count['grad'] >= max_units:
            return x_next, hist
        x_prev, F_prev = xk, Fxk
        xk, Fxk, gam, rho = x_next, F_next, gam_next, rho_next
    return xk, hist
