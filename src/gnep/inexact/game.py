"""
Quadratic GNEP with convex quadratic shared constraints, and a log-barrier Newton solver for the
subproblem of BRF with absolute inner tolerances and of its inexact version.

The costs are those of gnep.quadratic.QuadraticGame (same kappa and seed):
player i minimizes 1/2 <Q_i x_i, x_i> + sum_{j != i} <C_ij x_j, x_i> + <q_i, x_i> over
    X = {x : g_j(x) = 1/2 <P_j x, x> + <a_j, x> - 1 <= 0, j in [m]},
so F(x) = (D + C) x + q, F(x', x) = D x' + C x + q, and F(x', x) - F(x', x') = C (x - x').
"""

import numpy as np
import cvxpy as cp

from ..quadratic.game import QuadraticGame


class QCGame:
    def __init__(self, N=10, ni=10, m=5, kappa=10.0, n_singular=2, seed=0):
        # costs: the quadratic game with the same kappa and seed (each Q_i has 2 zero eigenvalues,
        # so F is monotone but not strongly monotone)
        assert n_singular == 2, 'QuadraticGame fixes 2 zero eigenvalues per Q_i'
        G = QuadraticGame(N=N, ni=ni, kappa=kappa, seed=seed)
        self.N, self.ni, self.n, self.m = N, ni, G.n, m
        self.blocks, self.D, self.C, self.q, self.L = G.blocks, G.D.copy(), G.C, G.q, G.L
        n = self.n
        # shared convex quadratic constraints, strictly feasible at 0
        rng = np.random.default_rng(10 ** 6 + seed)
        self.P = []
        for _ in range(m):
            W = rng.standard_normal((n, n // 2))
            self.P.append(W @ W.T / n)
        self.a = rng.uniform(0.0, 1.0, (m, n))
        self._proj = None
        self.proj_failures = 0
        self.count = {'newton': 0, 'F': 0}

    # ---------------------------------------------------------------- oracles
    def F(self, x):
        return (self.D + self.C) @ x + self.q

    def g(self, x):
        return np.array([0.5 * x @ P @ x for P in self.P]) + self.a @ x - 1.0

    def jac_g(self, x):
        return np.array([P @ x for P in self.P]) + self.a

    # --------------------------------------------- residual (not counted)
    def proj_X(self, v):
        if self._proj is None:
            w, par = cp.Variable(self.n), cp.Parameter(self.n)
            cons = [0.5 * cp.quad_form(w, P, assume_PSD=True) + a @ w <= 1.0 for P, a in zip(self.P, self.a)]
            self._proj = (cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w - par)), cons), w, par)
        prob, w, par = self._proj
        par.value = v
        for tol in (1e-12, 1e-10, 1e-8):
            try:
                prob.solve(solver='CLARABEL', tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
                if w.value is not None:
                    return self._polish(v, w.value)
            except cp.error.SolverError:
                pass
        self.proj_failures += 1
        return np.full(self.n, np.nan)

    def _polish(self, v, w0, act_tol=1e-6, iters=20):
        """Newton's method on the KKT system of the projection with the constraints g_j >= -act_tol
        treated as equalities; the result is kept only if it is feasible with nonnegative multipliers."""
        act = np.flatnonzero(self.g(w0) >= -act_tol)
        if act.size == 0:
            return w0
        w, lam = w0.copy(), np.zeros(act.size)
        J = self.jac_g(w)[act]
        lam = np.linalg.lstsq(J.T, v - w, rcond=None)[0]
        for _ in range(iters):
            J = self.jac_g(w)[act]
            r1 = w - v + J.T @ lam
            r2 = self.g(w)[act]
            if max(np.abs(r1).max(), np.abs(r2).max()) <= 1e-15 * (1 + np.abs(v).max()):
                break
            H = np.eye(self.n) + sum(l * self.P[j] for l, j in zip(lam, act))
            K = np.block([[H, J.T], [J, np.zeros((act.size, act.size))]])
            d = np.linalg.solve(K, -np.concatenate([r1, r2]))
            w, lam = w + d[:self.n], lam + d[self.n:]
        if lam.min() >= -1e-12 and self.g(w).max() <= 1e-14 and np.linalg.norm(w - w0) <= 1e-3:
            return w
        return w0

    def residual(self, x):
        return float(np.linalg.norm(x - self.proj_X(x - self.F(x))))

    # ------------------------------------------------- subproblem solver
    def pd_newton(self, x, gam, w, rho, beta, accept, reduce, tau=0.2, beta_max=1.0, max_newton=2000):
        """Primal-dual Newton method on the perturbed KKT system of the subproblem
            min_{w in X} 1/2 <(D + I/gam) w, w> + <C x + q - x/gam, w>,
        that is, e(w, rho) = (D + I/gam) w + C x + q - x/gam + Jg(w)^T rho = 0 and
        rho_j (-g_j(w)) = beta, with w strictly feasible and rho > 0 throughout.
        e is the stationarity residual and mu = -<rho, g(w)> the complementarity gap of (w, rho).
        Before each step, accept(w, rho, e, mu) is tested.  Once (w, rho) is approximately centered,
        that is, |rho_j g_j(w) + beta| <= beta/2 and gam ||e|| <= sqrt(gam m beta), beta <- tau beta
        if reduce(w, beta) or if Newton has stalled for this beta.
        Each step increments count['newton'], and each evaluation of F(., x) increments count['F'].  Returns w, rho, beta, e, mu."""
        H0 = self.D + np.eye(self.n) / gam
        c = self.C @ x + self.q - x / gam

        self.count['F'] += 1                      # C x, formed once per subproblem

        def kkt(u, r, b):
            self.count['F'] += 1                  # F(u, x) = D u + C x + q
            gu, J = self.g(u), self.jac_g(u)
            return gu, J, H0 @ u + c + J.T @ r, r * -gu - b

        stalled, it = False, 0
        while it < max_newton:
            gw, J, e, rc = kkt(w, rho, beta)
            mu = float(rho @ -gw)
            if accept(w, rho, e, mu):
                return w, rho, beta, e, mu
            centered = np.abs(rc).max() <= 0.5 * beta and gam * np.linalg.norm(e) <= np.sqrt(gam * self.m * beta)
            if centered and (stalled or reduce(w, beta)):
                beta *= tau
                stalled = False
                continue
            # eliminate drho = (rho * (J dw) - rc) / (-g)
            H = H0 + sum(r * P for r, P in zip(rho, self.P)) + (J.T * (rho / -gw)) @ J
            dw = np.linalg.solve(H, -e + J.T @ (rc / -gw))
            drho = (rho * (J @ dw) - rc) / -gw
            self.count['newton'] += 1
            it += 1
            # fraction to the boundary for rho, strict feasibility for w, decrease of the KKT residual
            neg = drho < 0
            t = min(1.0, 0.99 * np.min(-rho[neg] / drho[neg])) if neg.any() else 1.0
            r0 = np.sqrt(e @ e + rc @ rc)
            while t > 1e-14:
                wn, rn = w + t * dw, rho + t * drho
                gn = self.g(wn)
                if gn.max() < 0:
                    _, _, en, rcn = kkt(wn, rn, beta)
                    if np.sqrt(en @ en + rcn @ rcn) <= (1 - 1e-4 * t) * r0:
                        break
                t *= 0.5
            if t <= 1e-14:
                raise RuntimeError('primal-dual Newton: no progress')
            stalled = t * np.linalg.norm(dw) <= 1e-13 * (1 + np.linalg.norm(w))
            w, rho = wn, rn
            if t < 1e-3 and gam * (e @ e) / self.m > beta:
                # jamming at the boundary, typically after a warm start with small beta:
                # raise beta to the level of the stationarity residual
                beta = min(beta_max, gam * (e @ e) / self.m)
        raise RuntimeError('inner Newton budget exhausted')
