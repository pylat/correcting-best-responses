"""
Tseng's method, aGRAAL, and adaFRB_1 applied to the KKT reformulation of the Cournot games,
0 in G(z) + N_{Z x R^m_+}(z) with z = (x, lam), whose projection is componentwise.
One evaluation of G costs one evaluation of F and increments P.count['grad'].

aGRAAL is the method of Y. Malitsky, Golden ratio algorithms for variational inequalities, Math.
Program., 184 (2020), pp. 383-410. adaFRB_1 is adapted from the simulation code of H. Ou, A. Themelis,
and P. Latafat, An adaptive linesearch-free method for monotone variational inequalities under local
Lipschitz continuity, arXiv:2609.15936 (2026), with alpha = 1.
"""

import numpy as np

from .methods import _snapshot


def _lifted_res(P, z):
    return P.residual(z[:P.N])


def tseng_lifted(P, x0, gam0=1.0, nu=0.98, eta=0.5, growth=1.1, tol=1e-8, max_units=10 ** 5, max_iter=10 ** 6, res_every=1):
    """Tseng's FBF on the lifted KKT inclusion with Armijo linesearch
    gam ||G(zb) - G(z)|| <= nu ||zb - z||, followed by projection onto R^{N+m}_+."""
    P.reset_counts()
    hist = []
    z = np.concatenate([x0, np.zeros(P.m)])
    Gz = P.G(z)
    gam = gam0 / growth
    for k in range(max_iter):
        gam *= growth
        trials = 0
        while True:
            trials += 1
            zb = P.proj_lifted(z - gam * Gz)
            Gzb = P.G(zb)
            if gam * np.linalg.norm(Gzb - Gz) <= nu * np.linalg.norm(zb - z):
                break
            gam *= eta
        z = P.proj_lifted(zb - gam * (Gzb - Gz))
        Gz = P.G(z)
        res = _lifted_res(P, zb) if k % res_every == 0 else np.nan
        _snapshot(P, hist, res, gam=gam, backtracks=trials - 1)
        if res <= tol or P.count['grad'] >= max_units:
            break
    return zb[:P.N], hist


def agraal_lifted(P, x0, tol=1e-8, max_units=10 ** 5, max_iter=10 ** 6, res_every=1):
    """aGRAAL of Malitsky with initial stepsize 1."""
    P.reset_counts()
    hist = []
    zk = np.concatenate([x0, np.zeros(P.m)])
    z_bar = zk.copy()
    var_phi = (np.sqrt(5) + 1) / 2
    phi = (1 + var_phi) / 2
    gamma = 1 / phi + 1 / phi ** 2
    alpha, theta = 1.0, phi
    Fzk = P.G(zk)
    zk_next = P.proj_lifted(zk)
    Fzk_next = P.G(zk_next)
    _snapshot(P, hist, _lifted_res(P, zk_next))
    z_prev, Fzk_prev, z_bar_prev = zk.copy(), Fzk.copy(), z_bar.copy()
    zk, Fzk = zk_next, Fzk_next
    for k in range(max_iter):
        alpha_prev, theta_prev = alpha, theta
        z_res = np.linalg.norm(zk - z_prev)
        F_res = np.linalg.norm(Fzk - Fzk_prev)
        if F_res != 0:
            alpha = min(gamma * alpha_prev, (phi * theta_prev / (4 * alpha_prev)) * (z_res ** 2 / F_res ** 2), 1e10)
        else:
            alpha = min(gamma * alpha, 1e10)
        z_bar = ((phi - 1) * zk + z_bar_prev) / phi
        zk_next = P.proj_lifted(z_bar - alpha * Fzk)
        Fzk_next = P.G(zk_next)
        res = _lifted_res(P, zk_next) if k % res_every == 0 else np.nan
        _snapshot(P, hist, res, gam=alpha)
        if res <= tol or P.count['grad'] >= max_units:
            return zk_next[:P.N], hist
        z_prev, Fzk_prev, z_bar_prev = zk.copy(), Fzk.copy(), z_bar.copy()
        zk, Fzk = zk_next, Fzk_next
        theta = (alpha / alpha_prev) * phi
    return zk[:P.N], hist


def adafrb_lifted(P, x0, alpha=1.0, gam0=0.01, tol=1e-8, max_units=10 ** 5, max_iter=10 ** 6, res_every=1):
    """adaFRB_alpha, Algorithm 2.1 of Ou, Themelis, and Latafat, adapted from their simulation code."""
    P.reset_counts()
    hist = []
    zk = np.concatenate([x0, np.zeros(P.m)])
    rhok = 1.0
    beta = min(2 / 3 + 2 * alpha / 5, (1 + np.sqrt(1 + 4 / alpha)) / 2)
    Fzk = P.G(zk)
    zk_next = P.proj_lifted(zk)
    Fzk_next = P.G(zk_next)
    _snapshot(P, hist, _lifted_res(P, zk_next))
    zk_prev, Fzk_prev = zk.copy(), Fzk.copy()
    zk, Fzk = zk_next, Fzk_next
    gam = gam0
    for k in range(max_iter):
        zk_res = np.linalg.norm(zk - zk_prev)
        Fzk_res = np.linalg.norm(Fzk - Fzk_prev)
        Lk = Fzk_res / zk_res if zk_res > 0 else 0.0
        cbound = 1 / ((7 - alpha) * gam * Lk) if Lk > 0 else np.inf
        rhok_next = min(np.sqrt(1 / alpha + rhok), beta, cbound)
        gam_next = gam * rhok_next
        Fuk = Fzk + alpha * rhok_next * (Fzk - Fzk_prev)
        zk_next = P.proj_lifted(zk - gam_next * Fuk)
        Fzk_next = P.G(zk_next)
        res = _lifted_res(P, zk_next) if k % res_every == 0 else np.nan
        _snapshot(P, hist, res, gam=gam_next)
        if res <= tol or P.count['grad'] >= max_units:
            return zk_next[:P.N], hist
        zk_prev, Fzk_prev = zk.copy(), Fzk.copy()
        zk, Fzk = zk_next, Fzk_next
        gam, rhok = gam_next, rhok_next
    return zk[:P.N], hist
