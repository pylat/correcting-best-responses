"""
Methods compared on the quadratic games (gnep.quadratic.game and gnep.quadratic.qc).

    prox_rosen      BRF (Algorithm I) with constant stepsize nu / L
    prox_rosen_ls   BRF with backtracking linesearch
    korp            BR^2 (Algorithm II) and FastBR^2 (Algorithm III) with constant stepsize nu / L
    korp_ls         BR^2 with backtracking linesearch
    relaxation      the relaxation method of A. von Heusinger and C. Kanzow, Relaxation methods for
                    generalized Nash equilibrium problems with inexact line search, J. Optim. Theory
                    Appl., 143 (2009), pp. 159-183
    tseng, agraal, adafrb                      projection methods applied to 0 in F(x) + N_X(x)
    tseng_lifted, agraal_lifted, adafrb_lifted the same methods applied to the KKT reformulation

Every program over X (a subproblem or a projection onto X) increments P.count['qp']. Every method
records, after each iteration, the cumulative counts and the natural residual at its output in X.
"""

import numpy as np

from ..anderson import AAII


def _snap(P, hist, x, every=1, **extra):
    """Record counts, and the residual at x on every `every`-th call (nan otherwise)."""
    row = dict(P.count)
    if hasattr(P, 'clock'):
        row['time'] = P.clock()
    row['res'] = P.residual(x) if len(hist) % every == 0 else np.nan
    row.update(extra)
    hist.append(row)
    return row['res']


def prox_rosen(P, x0, nu=0.99, tol=1e-8, max_iter=10 ** 5):
    """BRF with constant stepsize gam = nu / L; the update is xbar - gam C (xbar - x)."""
    P.reset_counts()
    hist, x, gam = [], x0.copy(), nu / P.L
    for _ in range(max_iter):
        xb = P.best_response(x, gam)
        x = xb - gam * (P.C @ (xb - x))
        if _snap(P, hist, xb, gam=gam) <= tol:
            break
    return xb, hist


def tseng(P, x0, nu=0.99, tol=1e-8, max_iter=10 ** 5):
    """Tseng's method (P. Tseng, A modified forward-backward splitting method for maximal monotone
    mappings, SIAM J. Control Optim., 38 (2000), pp. 431-446) on 0 in F(x) + N_X(x) with constant
    stepsize gam = nu / ||M||."""
    P.reset_counts()
    hist, x, gam = [], x0.copy(), nu / P.LF
    Fx = P.F(x)
    for _ in range(max_iter):
        xb = P.proj_X(x - gam * Fx)
        Fxb = P.F(xb)
        x = xb - gam * (Fxb - Fx)
        Fx = P.F(x)
        if _snap(P, hist, xb, gam=gam) <= tol:
            break
    return xb, hist


def agraal(P, x0, tol=1e-8, max_iter=10 ** 5):
    """aGRAAL of Y. Malitsky, Golden ratio algorithms for variational inequalities, Math. Program., 184
    (2020), pp. 383-410, with phi = (1 + golden ratio)/2, growth 1/phi + 1/phi^2, initial stepsize 1."""
    P.reset_counts()
    hist = []
    var_phi = (np.sqrt(5) + 1) / 2
    phi = (1 + var_phi) / 2
    growth = 1 / phi + 1 / phi ** 2
    alpha, theta = 1.0, phi
    x_prev = x0.copy()
    F_prev = P.F(x_prev)
    x = P.proj_X(x_prev)
    Fx = P.F(x)
    xbar_prev = x_prev.copy()
    _snap(P, hist, x)
    for _ in range(max_iter):
        alpha_prev = alpha
        dx, dF = np.linalg.norm(x - x_prev), np.linalg.norm(Fx - F_prev)
        alpha = min(growth * alpha_prev, phi * theta / (4 * alpha_prev) * dx ** 2 / dF ** 2 if dF > 0 else np.inf, 1e10)
        xbar = ((phi - 1) * x + xbar_prev) / phi
        x_new = P.proj_X(xbar - alpha * Fx)
        F_new = P.F(x_new)
        theta = alpha / alpha_prev * phi
        x_prev, F_prev, xbar_prev = x, Fx, xbar
        x, Fx = x_new, F_new
        if _snap(P, hist, x, gam=alpha) <= tol:
            break
    return x, hist


def adafrb(P, x0, a=1.0, gam0=0.01, tol=1e-8, max_iter=10 ** 5):
    """adaFRB_a, Algorithm 2.1 of H. Ou, A. Themelis, and P. Latafat, An adaptive linesearch-free method
    for monotone variational inequalities under local Lipschitz continuity, arXiv:2609.15936 (2026)."""
    P.reset_counts()
    hist = []
    beta = min(2 / 3 + 2 * a / 5, (1 + np.sqrt(1 + 4 / a)) / 2)
    x_prev = x0.copy()
    F_prev = P.F(x_prev)
    x = P.proj_X(x_prev)
    Fx = P.F(x)
    _snap(P, hist, x)
    gam, rho = gam0, 1.0
    for _ in range(max_iter):
        dx = np.linalg.norm(x - x_prev)
        Lk = np.linalg.norm(Fx - F_prev) / dx if dx > 0 else 0.0
        cbound = 1 / ((7 - a) * gam * Lk) if Lk > 0 else np.inf
        rho = min(np.sqrt(1 / a + rho), beta, cbound)
        gam_new = gam * rho
        x_new = P.proj_X(x - gam_new * (Fx + a * rho * (Fx - F_prev)))
        F_new = P.F(x_new)
        x_prev, F_prev = x, Fx
        x, Fx, gam = x_new, F_new, gam_new
        if _snap(P, hist, x, gam=gam) <= tol:
            break
    return x, hist


# ============================================ lifted primal-dual methods
# Applied to 0 in G(z) + N_{[0,u] x R^m_+}(z), z = (x, y), with the parameters of the
# Cournot experiments.  Cost is counted in evaluations of G; the residual is taken at x
# every EVERY iterations, since it costs a QP.
EVERY = 10

def tseng_lifted(P, x0, gam0=1.0, nu=0.99, eta=0.5, growth=1.1, tol=1e-8, max_iter=10 ** 5):
    """Tseng's method with linesearch gam ||G(zb) - G(z)|| <= nu ||zb - z||."""
    P.reset_counts()
    hist = []
    z = np.concatenate([x0, np.zeros(P.m)])
    Gz = P.G(z)
    gam = gam0 / growth
    while P.count['G'] < max_iter:
        gam *= growth
        while True:
            zb = P.proj_lifted(z - gam * Gz)
            Gzb = P.G(zb)
            if gam * np.linalg.norm(Gzb - Gz) <= nu * np.linalg.norm(zb - z):
                break
            gam *= eta
        z = P.proj_lifted(zb - gam * (Gzb - Gz))
        Gz = P.G(z)
        if _snap(P, hist, zb[:P.n], EVERY, gam=gam) <= tol:
            break
    return zb[:P.n], hist


def agraal_lifted(P, x0, tol=1e-8, max_iter=10 ** 5):
    P.reset_counts()
    hist = []
    var_phi = (np.sqrt(5) + 1) / 2
    phi = (1 + var_phi) / 2
    growth = 1 / phi + 1 / phi ** 2
    alpha, theta = 1.0, phi
    z_prev = np.concatenate([x0, np.zeros(P.m)])
    G_prev = P.G(z_prev)
    z = P.proj_lifted(z_prev)
    Gz = P.G(z)
    zbar_prev = z_prev.copy()
    _snap(P, hist, z[:P.n])
    while P.count['G'] < max_iter:
        alpha_prev = alpha
        dz, dG = np.linalg.norm(z - z_prev), np.linalg.norm(Gz - G_prev)
        alpha = min(growth * alpha_prev, phi * theta / (4 * alpha_prev) * dz ** 2 / dG ** 2 if dG > 0 else np.inf, 1e10)
        zbar = ((phi - 1) * z + zbar_prev) / phi
        z_new = P.proj_lifted(zbar - alpha * Gz)
        G_new = P.G(z_new)
        theta = alpha / alpha_prev * phi
        z_prev, G_prev, zbar_prev = z, Gz, zbar
        z, Gz = z_new, G_new
        if _snap(P, hist, z[:P.n], EVERY, gam=alpha) <= tol:
            break
    return z[:P.n], hist


def adafrb_lifted(P, x0, a=1.0, gam0=0.01, tol=1e-8, max_iter=10 ** 5):
    P.reset_counts()
    hist = []
    beta = min(2 / 3 + 2 * a / 5, (1 + np.sqrt(1 + 4 / a)) / 2)
    z_prev = np.concatenate([x0, np.zeros(P.m)])
    G_prev = P.G(z_prev)
    z = P.proj_lifted(z_prev)
    Gz = P.G(z)
    _snap(P, hist, z[:P.n])
    gam, rho = gam0, 1.0
    while P.count['G'] < max_iter:
        dz = np.linalg.norm(z - z_prev)
        Lk = np.linalg.norm(Gz - G_prev) / dz if dz > 0 else 0.0
        cbound = 1 / ((7 - a) * gam * Lk) if Lk > 0 else np.inf
        rho = min(np.sqrt(1 / a + rho), beta, cbound)
        gam_new = gam * rho
        z_new = P.proj_lifted(z - gam_new * (Gz + a * rho * (Gz - G_prev)))
        G_new = P.G(z_new)
        z_prev, G_prev = z, Gz
        z, Gz, gam = z_new, G_new, gam_new
        if _snap(P, hist, z[:P.n], EVERY, gam=gam) <= tol:
            break
    return z[:P.n], hist


# ============================== BR^2 and FastBR^2, constant stepsize gam = nu / L
def _resolvent(P, x, z, gam):
    """J_{gam T_z}(x) = argmin_{w in X} sum_i f_i(w_i, z_{-i}) + 1/(2 gam)||w - x||^2, one QP."""
    P.count['F'] += 1
    return P._qp(P.D + np.eye(P.n) / gam, P.C @ z + P.q - x / gam)


def _V(P, x, xb, gam):
    """V_gam(x) = Psi(x, xb) - ||x - xb||^2/(2 gam) with xb = J_{gam T_x}(x), where
    Psi(x, y) = 1/2 x'Dx - 1/2 y'Dy + <x - y, Cx + q>."""
    d = x - xb       # 1/2 x'Dx - 1/2 xb'D xb = 1/2 d'D(x + xb), which avoids cancellation
    return max(d @ (0.5 * (P.D @ (x + xb)) + P.C @ x + P.q) - d @ d / (2 * gam), 0.0)


def korp(P, x0, variant='base', nu=0.99, mem=10, rho=0.99 ** 2, sigma=0.1, beta=0.3, M=2,
         tol=1e-8, max_iter=10 ** 5):
    """
    BR^2 ('base') or FastBR^2 ('IV', trial K(x + d)) with the constant stepsize gam = nu / L, where
    L = ||C|| is the coupling constant. Directions are type-II Anderson steps (anderson.AAII, residual
    x - xbar); the parameters of the safeguard are those of the experiments of M. Upadhyaya, P. Latafat,
    and P. Giselsson, A Lyapunov analysis of Korpelevich's extragradient method with fast and flexible
    extensions, Math. Program. (2026).
    The residual is recorded at x^k, which lies in X.
    """
    assert variant in ('base', 'IV')
    P.reset_counts()
    hist, gam = [], nu / P.L
    AA = AAII(P.n, min(mem, P.n), 'FB')   # memory at most the dimension, so that Y'Y can be nonsingular
    x = x0.copy()
    xb = _resolvent(P, x, x, gam)
    V = _V(P, x, xb, gam)
    for k in range(1, max_iter + 1):
        if _snap(P, hist, x, gam=gam) <= tol:
            break
        w = None          # nominal step K(x^k), computed only if the candidate is rejected
        xnew = None
        if variant != 'base':
            d, ok = AA.compute_direction(x, xb, w, None, None, k)   # 'FB' does not use w
            if ok and np.all(np.isfinite(d)):
                y = x + d
                yb0 = _resolvent(P, y, y, gam)
                yh = _resolvent(P, y, yb0, gam)
                yhb = _resolvent(P, yh, yh, gam)
                Vh = _V(P, yh, yhb, gam)
                if Vh <= rho * V:
                    xnew, xbnew, Vnew = yh, yhb, Vh
                else:
                    w = _resolvent(P, x, xb, gam)
                    thr = V - sigma * (1 - nu ** 2) / (2 * gam) * np.sum((w - xb) ** 2)
                    tau = beta
                    for _ in range(M):
                        xt = (1 - tau) * w + tau * yh
                        xtb = _resolvent(P, xt, xt, gam)
                        Vt = _V(P, xt, xtb, gam)
                        if Vt <= thr:
                            xnew, xbnew, Vnew = xt, xtb, Vt
                            break
                        tau *= beta
            AA.post_step_update(x, None, xb, None, w, None, None, None, None, None, k)
        if xnew is None:
            xnew = w if w is not None else _resolvent(P, x, xb, gam)
            xbnew = _resolvent(P, xnew, xnew, gam)
            Vnew = _V(P, xnew, xbnew, gam)
        hist[-1]['V'] = V
        x, xb, V = xnew, xbnew, Vnew
    return x, hist


# ======================================== linesearch variants and the relaxation method
def prox_rosen_ls(P, x0, gam0=None, nu=0.99, eta=0.5, growth=1.0, tol=1e-8, max_iter=10 ** 5):
    """BRF with the backtracking linesearch gam ||C(xbar - x)|| <= nu ||xbar - x||, each linesearch
    starting from growth * gam_{k-1} (growth = 1: from the previous stepsize, as in the paper), first
    trial gam0, backtracking factor eta. Each trial is one QP; the budget max_iter counts QPs."""
    if gam0 is None:   # first trial 0.9 / ||Jac_2 F(x, x)|| = 0.9 / ||C||
        gam0 = 0.9 / P.L
    P.reset_counts()
    hist, x, gam = [], x0.copy(), gam0 / growth
    while P.count['qp'] < max_iter:
        gam *= growth
        while True:
            xb = P.best_response(x, gam)
            d = xb - x
            if gam * np.linalg.norm(P.C @ d) <= nu * np.linalg.norm(d):
                break
            gam *= eta
        x = xb - gam * (P.C @ (xb - x))
        if _snap(P, hist, xb, gam=gam) <= tol:
            break
    return xb, hist


def korp_ls(P, x0, gam0=None, nu=0.99, eta=0.5, warm=1.0, tol=1e-8, max_iter=10 ** 5):
    """BR^2 with backtracking linesearch: each linesearch starts from the previous
    stepsize (warm > 1 multiplies it first, a heuristic not covered by the analysis) and multiplies the
    stepsize by eta until gam <C(x - xb), xp - xb> <= nu ||x - xb|| ||xp - xb|| and
    gam ||C(xb - xp)|| <= nu ||xp - xb||. The budget max_iter counts QPs."""
    if gam0 is None:   # first trial 0.9 / ||C||
        gam0 = 0.9 / P.L
    P.reset_counts()
    hist, gam = [], gam0
    x = x0.copy()
    xb = _resolvent(P, x, x, gam)
    V = _V(P, x, xb, gam)
    while P.count['qp'] < max_iter:
        if _snap(P, hist, x, gam=gam) <= tol:
            break
        while True:
            xp = _resolvent(P, x, xb, gam)
            a, b = np.linalg.norm(x - xb), np.linalg.norm(xp - xb)
            ok = (gam * ((xp - xb) @ (P.C @ (x - xb))) <= nu * a * b * (1 + 1e-12)
                  and gam * np.linalg.norm(P.C @ (xb - xp)) <= nu * b * (1 + 1e-12))
            if ok:
                break
            gam *= eta
            xb = _resolvent(P, x, x, gam)
        gam *= warm
        hist[-1]['V'] = V
        x = xp
        xb = _resolvent(P, x, x, gam)
        V = _V(P, x, xb, gam)
    return x, hist


def relaxation(P, x0, gam=1.0, sigma=1e-4, beta=0.5, tol=1e-8, max_iter=10 ** 5):
    """Relaxation method x+ = x + t (Z(x) - x) with Z(x) the regularized best response and the
    inexact linesearch V(x + t d) <= V(x) - sigma t^2 ||d||^2 on the regularized Nikaido-Isoda
    gap V = V_gam, t = beta^l, step taken if t < 1e-12, as in the Cournot runs. Each evaluation
    of V solves one QP; the budget max_iter counts QPs. The residual is recorded at x^k in X."""
    P.reset_counts()
    hist, x = [], x0.copy()
    Z = P.best_response(x, gam)
    V = _V(P, x, Z, gam)
    t = np.nan       # step accepted in the previous iteration, recorded with V = V_gam(x^k)
    while P.count['qp'] < max_iter:
        if _snap(P, hist, x, t=t, V=V) <= tol:
            break
        d, t = Z - x, 1.0
        while True:
            xt = x + t * d
            Zt = P.best_response(xt, gam)
            Vt = _V(P, xt, Zt, gam)
            if Vt <= V - sigma * t ** 2 * (d @ d) or t < 1e-12:
                break
            t *= beta
        x, Z, V = xt, Zt, Vt
    return x, hist
