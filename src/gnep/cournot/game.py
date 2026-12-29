"""
Cournot game with nonlinear demand and shared emission constraints. It is not used in the
experiments of the paper, but it is the base class of the linear-demand games.

Player i minimizes  f_i(x) = phi_i(x_i) - x_i * p(sigma),  sigma = sum_j x_j,  over
X = {x >= 0 : H x <= h}, with

    phi_i(w) = a_i w + b_i/(b_i+1) mu_i^(-1/b_i) w^((b_i+1)/b_i),
    p(sigma) = (5000/sigma)^(1/1.1).

The methods are applied to the modified costs
    phi_i(x_i) - x_i * pt(x_i + sum_{j != i} [x_j]_+),
where pt = p on [sigma_min, inf) and its first-order expansion below sigma_min.

Cost accounting: every evaluation of all the partial gradients nabla_i f_i (one "pass",
the cost of one evaluation of F) increments `self.count['grad']`.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, svds

R_EXP = 1.0 / 1.1
P_SCALE = 5000.0 ** R_EXP


class Cournot:
    def __init__(self, N, m=3, seed=0, h=None, sigma_min=None):
        rng = np.random.default_rng(seed)
        self.N, self.m = N, m
        self.a = rng.uniform(1.0, 10.0, N)
        self.b = rng.uniform(0.8, 1.5, N)
        self.mu = rng.uniform(1.0, 10.0, N)
        # emissions reaching station j from firm i: d_ij * e_i, as in the river basin pollution game of
        # J. B. Krawczyk and S. Uryasev, Relaxation algorithms to find Nash equilibria with economic
        # applications, Environ. Model. Assess., 5 (2000), pp. 63-73
        e = rng.uniform(0.5, 1.5, N)
        d = rng.uniform(0.0, 1.0, (N, m))
        self.H = (d * e[:, None]).T                      # m x N, nonnegative
        self.h = h                                       # set by calibrate()
        self.sigma_min = sigma_min if sigma_min is not None else 1e-6
        self.coef = self.b / (self.b + 1.0) * self.mu ** (-1.0 / self.b)
        self.dcoef = self.mu ** (-1.0 / self.b)
        self.reset_counts()

    def reset_counts(self):
        self.count = {'grad': 0, 'obj': 0, 'hess': 0, 'matvec': 0, 'subproblem': 0}

    # ---------------------------------------------------------------- demand
    def p(self, s):
        s = np.asarray(s, float)
        sm = self.sigma_min
        pm = P_SCALE * sm ** (-R_EXP)
        dpm = -R_EXP * pm / sm
        out = pm + dpm * (s - sm)
        hi = s >= sm
        out = np.where(hi, P_SCALE * np.maximum(s, sm) ** (-R_EXP), out)
        return out

    def dp(self, s):
        s = np.asarray(s, float)
        sm = self.sigma_min
        dpm = -R_EXP * P_SCALE * sm ** (-R_EXP) / sm
        return np.where(s >= sm, -R_EXP * P_SCALE * np.maximum(s, sm) ** (-R_EXP - 1.0), dpm)

    def d2p(self, s):
        s = np.asarray(s, float)
        sm = self.sigma_min
        return np.where(s >= sm, R_EXP * (R_EXP + 1.0) * P_SCALE * np.maximum(s, sm) ** (-R_EXP - 2.0), 0.0)

    # ----------------------------------------------------------------- costs
    # modified costs: phi_i(w) = a_i w for w < 0 (unchanged on w >= 0)
    def phi(self, w):
        wp = np.maximum(w, 0.0)
        return self.a * w + self.coef * wp ** ((self.b + 1.0) / self.b)

    def dphi(self, w):
        return self.a + self.dcoef * np.maximum(w, 0.0) ** (1.0 / self.b)

    def d2phi(self, w):
        with np.errstate(divide='ignore'):
            return np.where(w >= 0, self.dcoef / self.b * np.maximum(w, 0.0) ** (1.0 / self.b - 1.0), 0.0)

    def rivals(self, x):
        """c_i(x) = sum_{j != i} [x_j]_+"""
        xp = np.maximum(x, 0.0)
        return xp.sum() - xp

    # ------------------------------------------------------------- operators
    def F2(self, y, x, count=True):
        """F(y, x)_i = nabla_i f_i(y_i, x_{-i}), one gradient pass."""
        if count:
            self.count['grad'] += 1
        s = y + self.rivals(x)
        return self.dphi(y) - self.p(s) - y * self.dp(s)

    def F(self, x, count=True):
        return self.F2(x, x, count)

    def G(self, z, count=True):
        """Lifted KKT operator (F(x) + H^T lam, h - H x); one pass."""
        x, lam = z[:self.N], z[self.N:]
        return np.concatenate([self.F(x, count) + self.H.T @ lam, self.h - self.H @ x])

    def proj_lifted(self, z):
        return np.maximum(z, 0.0)

    def jac2_norm(self, x):
        """Spectral norm of Jac_2 F(x, x) = u 1^T - diag(u), u_i = -p'(s) - x_i p''(s)."""
        s = np.maximum(x, 0.0).sum()
        u = -self.dp(s) - x * self.d2p(s)
        N = self.N
        if N <= 2:
            M = np.outer(u, np.ones(N)) - np.diag(u)
            return np.linalg.norm(M, 2)

        def mv(v):
            self.count['matvec'] += 1
            v = np.ravel(v)
            return u * v.sum() - u * v

        def rmv(v):
            self.count['matvec'] += 1
            v = np.ravel(v)
            return np.full(N, u @ v) - u * v

        op = LinearOperator((N, N), matvec=mv, rmatvec=rmv, dtype=float)
        # fixed starting vector: ARPACK's default random start makes the result vary between runs
        v0 = np.random.default_rng(0).standard_normal(N)
        return svds(op, k=1, return_singular_vectors=False, tol=1e-6, v0=v0)[0]

    def jac2_vec(self, x, v):
        """Jac_2 F(x, x) v, one O(N) product."""
        self.count['matvec'] += 1
        s = np.maximum(x, 0.0).sum()
        u = -self.dp(s) - x * self.d2p(s)
        return u * v.sum() - u * v

    # ------------------------------------------------- certificate (not counted)
    def proj_X(self, v):
        """Projection onto {x >= 0 : H x <= h}: projected Newton on the m-dimensional dual
        q(lam) = min_{w >= 0} 1/2||w - v||^2 + <lam, Hw - h>, maximized over lam >= 0."""
        H, h = self.H, self.h
        w = np.maximum(v, 0.0)
        if np.all(H @ w <= h):
            return w
        lam = np.zeros(self.m)

        def q(l):
            w = np.maximum(v - H.T @ l, 0.0)
            return 0.5 * np.sum((w - v) ** 2) + l @ (H @ w - h), w

        qv, w = q(lam)
        for _ in range(100):
            g = H @ w - h                                  # gradient of q (ascent)
            kkt = np.linalg.norm(np.minimum(lam, -g))      # lam >= 0, g <= 0, lam*g = 0
            if kkt <= 1e-14 * (1.0 + np.linalg.norm(h)):
                break
            free = (lam > 0) | (g > 0)
            S = (v - H.T @ lam) > 0
            HS = H[:, S]
            B = HS @ HS.T
            d = np.zeros(self.m)
            Bf = B[np.ix_(free, free)] + 1e-14 * np.trace(B) * np.eye(free.sum())
            d[free] = np.linalg.solve(Bf, g[free])
            t = 1.0
            while True:
                lt = np.maximum(lam + t * d, 0.0)
                qt, wt = q(lt)
                if qt >= qv + 1e-4 * g @ (lt - lam) or t < 1e-12:
                    break
                t *= 0.5
            lam, qv, w = lt, qt, wt
        return w

    def residual(self, x):
        """Natural residual ||x - Pi_X(x - F(x))|| at x >= 0 (not counted)."""
        x = np.maximum(x, 0.0)
        return np.linalg.norm(x - self.proj_X(x - self.F(x, count=False)))

    # ------------------------------------------------------------ calibration
    def calibrate(self, x_ne, frac=0.8):
        """h = frac * H x_ne and sigma_min = 1e-3 sigma_ne."""
        self.h = frac * (self.H @ x_ne)
        self.sigma_min = 1e-3 * x_ne.sum()
