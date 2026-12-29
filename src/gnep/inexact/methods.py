"""
BRF (Algorithm I) with absolute inner tolerances (alg1) and its inexact version (Algorithm IV) with
the relative inner criterion (alg2), both with the same barrier Newton inner solver. Cost is the
total number of Newton steps and the number of evaluations of F.
"""

import numpy as np


def _snap(P, hist, xb, **extra):
    row = dict(P.count)
    row['res'] = P.residual(xb)
    row.update(extra)
    hist.append(row)
    return row['res']


def alg1(P, x0, eps, nu=0.5, beta0=1.0, tol=1e-7, max_iter=2000, max_newton=10 ** 5):
    """BRF with gam = nu/L.  The subproblem is solved until the computable bound
    gam ||e|| + sqrt(gam m beta) >= ||xbar - J(x)|| is at most eps(k)."""
    P.count = {'newton': 0, 'F': 0}
    gam, m = nu / P.L, P.m
    x, w, beta, hist = x0.copy(), x0.copy(), beta0, []
    rho = beta / -P.g(w)
    for k in range(max_iter):
        ek = eps(k)
        accept = lambda w, r, e, mu: gam * np.linalg.norm(e) + np.sqrt(gam * mu) <= ek
        reduce = lambda w, b: np.sqrt(gam * m * b) > ek / 2
        try:
            w, rho, beta, e, mu = P.pd_newton(x, gam, w, rho, beta, accept, reduce)
        except RuntimeError as err:     # floating-point floor of the inner solver
            if hist:
                hist[-1]['stop'] = str(err)
            else:
                hist.append(dict(P.count, res=np.nan, stop=str(err)))
            break
        xb = w
        P.count['F'] += 1                         # F(xb, xb) - F(xb, x) = C (xb - x)
        x = xb - gam * (P.C @ (xb - x))
        if _snap(P, hist, xb, beta=beta, eps=ek, mu=mu) <= tol or P.count['newton'] >= max_newton:
            break
    return xb, hist


def alg2(P, x0, nu=0.5, sigma=0.9, beta0=1.0, tol=1e-7, max_iter=2000, max_newton=10 ** 5):
    """Inexact BRF with gam = nu/L and the relative inner criterion; beta is decreased geometrically
    from its previous value until the criterion holds."""
    P.count = {'newton': 0, 'F': 0}
    gam, m = nu / P.L, P.m
    x, w, beta, hist = x0.copy(), x0.copy(), beta0, []
    rho = beta / -P.g(w)
    for k in range(max_iter):
        xk = x

        def accept(w, r, e, mu):
            P.count['F'] += 1                     # F(w) = F(w, x) + C (w - x)
            Rbar = e + P.C @ (w - xk)          # F(w) + v + (w - x)/gam
            return gam ** 2 * Rbar @ Rbar + 2 * gam * mu <= sigma ** 2 * np.sum((xk - w) ** 2)

        # barrier rule, with mu = m beta on the central path
        reduce = lambda w, b: b > (sigma ** 2 - nu ** 2) / (2 * gam * m) * np.sum((xk - w) ** 2)
        try:
            w, rho, beta, e, mu = P.pd_newton(x, gam, w, rho, beta, accept, reduce)
        except RuntimeError as err:     # floating-point floor of the inner solver
            if hist:
                hist[-1]['stop'] = str(err)
            else:
                hist.append(dict(P.count, res=np.nan, stop=str(err)))
            break
        xb = w
        P.count['F'] += 1
        x = xk - gam * (P.jac_g(xb).T @ rho + P.F(xb))
        if _snap(P, hist, xb, beta=beta, mu=mu) <= tol or P.count['newton'] >= max_newton:
            break
    return xb, hist
