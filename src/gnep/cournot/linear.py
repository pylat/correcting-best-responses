"""
Cournot game with concave quadratic costs and linear inverse demand:
the model of [BP] with the data of [ULG, Sec. 6.3], with capacities [0, T_i] and, in addition, the
shared emission constraints of game.Cournot.

    [BP]  G. Bigi and M. Passacantando, Differentiated oligopolistic markets with concave cost
          functions via Ky Fan inequalities, Decis. Econ. Finance, 40 (2017), pp. 63-79.
    [ULG] M. Upadhyaya, P. Latafat, and P. Giselsson, A Lyapunov analysis of Korpelevich's
          extragradient method with fast and flexible extensions, Math. Program. (2026).

    f_i(x) = a_i x_i^2 + b_i x_i - x_i (m_i - d_i sigma),  sigma = sum_j x_j,

so F(x) = A x + b - m with A = diag(2a + d) + d 1^T, and the coupling constant is
L = ||diag(d)(1 1^T - I)||.
The interface is that of game.Cournot, so all methods of this package apply unchanged. The
subproblems are solved exactly by subproblem(), a weighted projection onto X.
"""

import numpy as np
import quadprog

from .game import Cournot


class LinearCournot(Cournot):
    def __init__(self, N, m=3, seed=0):
        super().__init__(N, m=m, seed=seed)           # draws H (emission data) as in Cournot
        rng = np.random.default_rng(10_000 + seed)
        # data generation of [ULG, Sec. 6.3], following [BP, Sec. 4.1]
        # mi > bi and d > -ai always hold; bi >= -2 ai T is enforced by redrawing (bi, T) of the
        # violating players only, since redrawing all data is accepted with probability ~0.977^N
        self.mi = rng.uniform(150, 250, N)
        self.bi = rng.uniform(30, 50, N)
        self.T = rng.uniform(3, 7, N)
        self.d = np.sort(rng.uniform(5, 20, N))
        self.ai = np.sort(self.d / rng.uniform(-10, -5, N))[::-1].copy()
        while True:
            bad = self.bi < -2 * self.ai * self.T
            if not bad.any():
                break
            self.bi[bad] = rng.uniform(30, 50, bad.sum())
            self.T[bad] = rng.uniform(3, 7, bad.sum())
        assert np.all(self.mi > self.bi) and np.all(self.d > -self.ai)
        self.ub = self.T
        Jac2 = np.diag(self.d) @ (np.ones((N, N)) - np.eye(N))
        self.L = float(np.linalg.norm(Jac2, 2))
        A = np.diag(2 * self.ai + self.d) + np.outer(self.d, np.ones(N))
        self.mono = float(np.linalg.eigvalsh(0.5 * (A + A.T)).min())   # < 0: not monotone

    # price and costs: p_i(s) = m_i - d s, phi_i(w) = a_i w^2 + b_i w
    def p(self, s):
        return self.mi - self.d * np.asarray(s, float)

    def dp(self, s):
        return -self.d

    def d2p(self, s):
        return np.zeros(self.N)

    def phi(self, w):
        return self.ai * w ** 2 + self.bi * w

    def dphi(self, w):
        return 2 * self.ai * w + self.bi

    def d2phi(self, w):
        return 2 * self.ai

    def proj_lifted(self, z):
        """Projection onto [0, T] x R^m_+ (the inherited version ignores the upper bounds)."""
        return np.concatenate([np.clip(z[:self.N], 0.0, self.T), np.maximum(z[self.N:], 0.0)])

    def rivals(self, x):
        """sum_{j != i} x_j, without clipping (F is affine on all of R^N)."""
        return x.sum() - x

    def psi(self, y, yb):
        """Psi(y, yb) = sum_i f_i(y) - f_i(yb_i, y_{-i}) without cancellation: f_i is quadratic in
        its own variable, so each difference is the own partial derivative at the midpoint times
        y_i - yb_i, exactly. Summing the two objective values instead loses all accuracy once
        V_gamma falls below the rounding level eps |sum_i f_i(y)|."""
        c = self.rivals(y)
        g = 2 * (self.ai + self.d) * (0.5 * (y + yb)) + self.bi - self.mi + self.d * c
        return float(np.sum(g * (y - yb)))

    def jac2_norm(self, x):
        return self.L

    def jac2_vec(self, x, v):
        self.count['matvec'] += 1
        return self.d * (v.sum() - v)

    def proj_X(self, v):
        """Projection onto X = {0 <= x <= T : H x <= h}."""
        return self._proj(v, self.H, self.T, 'plain')

    def subproblem(self, x, z, gam):
        """The subproblem J_{gam T_z}(x): with the rivals frozen at z, it minimizes the separable
        quadratic 1/2 sum_i q_i (w_i - v_i)^2 over X, with q_i = 2(a_i + d_i) + 1/gam > 0, so it is
        a weighted projection onto X. In u = sqrt(q) w it is the projection onto
        {0 <= u <= sqrt(q) T : H diag(q)^{-1/2} u <= h}, computed by the same method as proj_X.
        Forming v costs one evaluation of the rivals' part of F."""
        self.count['grad'] += 1
        c = self.rivals(z)
        q = 2 * (self.ai + self.d) + 1.0 / gam
        v = (x / gam - self.bi + self.mi - self.d * c) / q
        s = np.sqrt(q)
        return self._proj(s * v, self.H / s, s * self.T, ('weighted', gam)) / s

    def _proj(self, v, H, T, key):
        """Projection onto {0 <= x <= T : H x <= h}, a strictly convex QP solved by the dual active-set
        method of Goldfarb and Idnani (quadprog), with Clarabel as a counted fallback if quadprog raises
        an error."""
        h = self.h
        w = np.clip(v, 0.0, T)
        if np.all(H @ w <= h):
            return w
        cache = self.__dict__.setdefault('_qpdata', {})
        if key not in cache:                        # constraint data depend only on (H, T)
            N = self.N
            cache[key] = (np.eye(N), np.ascontiguousarray(np.hstack([-H.T, np.eye(N), -np.eye(N)])),
                          np.concatenate([-h, np.zeros(N), -T]))
        I, Cq, bq = cache[key]
        try:
            return np.clip(quadprog.solve_qp(I, np.asarray(v, float), Cq, bq)[0], 0.0, T)
        except ValueError:
            pass
        self.count['proj_fallback'] = self.count.get('proj_fallback', 0) + 1
        import cvxpy as cp
        cvx = self.__dict__.setdefault('_cvx', {})
        if key not in cvx:
            xv, vp = cp.Variable(self.N), cp.Parameter(self.N)
            cvx[key] = (xv, vp, cp.Problem(cp.Minimize(cp.sum_squares(xv - vp)), [xv >= 0, xv <= T, H @ xv <= h]))
        x, vp, prob = cvx[key]
        vp.value = v
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        return np.clip(x.value, 0.0, T)

    def residual(self, x):
        x = np.clip(x, 0.0, self.T)
        return np.linalg.norm(x - self.proj_X(x - self.F(x, count=False)))

    def equilibrium_box(self):
        """Nash equilibrium over the boxes only: x_i = clip((m_i - b_i - d sigma)/(2a_i + d), 0, T_i),
        with sigma the unique root of a decreasing scalar equation (bisection)."""
        c = 2 * self.ai + self.d

        def xs(s):
            return np.clip((self.mi - self.bi - self.d * s) / c, 0.0, self.T)

        lo, hi = 0.0, self.T.sum()
        for _ in range(200):
            s = 0.5 * (lo + hi)
            lo, hi = (s, hi) if xs(s).sum() > s else (lo, s)
        return xs(0.5 * (lo + hi))

    def calibrate(self, frac=0.8):
        self.h = frac * (self.H @ self.equilibrium_box())
