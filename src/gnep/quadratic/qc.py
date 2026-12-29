"""
Quadratic GNEP with shared convex quadratic constraints.

The costs are those of QuadraticGame (same kappa and seed).  The shared set is
    X = {x : 0 <= x <= u,  g_j(x) = 1/2 <P_j x, x> + <a_j, x> - b_j <= 0,  j in [m]},
with P_j = W_j W_j^T / n, W_j in R^{n x n/2} standard Gaussian, a_j with entries in U(0, 1), and
b_j chosen so that g_j(0.3 u) = 0, as for the linear constraints of QuadraticGame.

Every program over X (a subproblem of the decision-dependent methods or a projection onto X) is a
convex QCQP, solved by Clarabel (P. J. Goulart and Y. Chen, Clarabel: An interior-point solver for
conic programs with quadratic objectives, Math. Program. Comput., 18 (2026), pp. 1279-1361) as a
conic program with second-order cones, followed by a Newton polish on the active set.  Each one increments self.count['qp'].
"""

import numpy as np
import scipy.sparse as sp
import clarabel

from .game import QuadraticGame


class QCGame(QuadraticGame):
    def __init__(self, N=10, ni=10, m=5, kappa=1e3, eps=1.0, seed=0):
        super().__init__(N=N, ni=ni, m=m, kappa=kappa, eps=eps, seed=seed)
        n = self.n
        rng = np.random.default_rng(10 ** 6 + seed)
        self.R = [rng.standard_normal((n // 2, n)) / np.sqrt(n) for _ in range(m)]   # P_j = R_j^T R_j
        self.P = [R.T @ R for R in self.R]
        self.a = rng.uniform(0.0, 1.0, (m, n))
        x_ref = 0.3 * self.u
        self.bq = np.array([0.5 * x_ref @ P @ x_ref + a @ x_ref for P, a in zip(self.P, self.a)])

        # conic data: box rows (nonnegative cone), then one SOC per quadratic constraint,
        # ||(R x, b - a'x - 1/2)|| <= b - a'x + 1/2  <=>  1/2 ||R x||^2 <= b - a'x
        rows, h, cones = [sp.eye(n), -sp.eye(n)], [self.u, np.zeros(n)], [clarabel.NonnegativeConeT(2 * n)]
        for R, a, b in zip(self.R, self.a, self.bq):
            rows += [sp.csr_matrix(a[None, :]), sp.csr_matrix(-R), sp.csr_matrix(a[None, :])]
            h += [np.array([b + 0.5]), np.zeros(R.shape[0]), np.array([b - 0.5])]
            cones.append(clarabel.SecondOrderConeT(R.shape[0] + 2))
        self._Acone = sp.vstack(rows).tocsc()
        self._hcone = np.concatenate(h)
        self._cones = cones
        for k in ('tol_gap_abs', 'tol_gap_rel', 'tol_feas'):
            setattr(self._settings, k, 1e-8)
        self.polish_fail = 0

    # ------------------------------------------------------------ constraints
    def g(self, x):
        return np.array([0.5 * x @ P @ x + a @ x - b for P, a, b in zip(self.P, self.a, self.bq)])

    def jac_g(self, x):
        return np.array([P @ x for P in self.P]) + self.a

    # ------------------------------------------------------------ programs over X
    def _qp(self, P, c, count=True):
        """argmin_{w in X} 1/2 <P w, w> + <c, w>."""
        if count:
            self.count['qp'] += 1
        Pd = P.toarray() if sp.issparse(P) else np.asarray(P)
        s = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(Pd)).tocsc(), c, self._Acone, self._hcone,
                                   self._cones, self._settings)
        sol = s.solve()
        w, z = np.array(sol.x), np.array(sol.z)
        # initial working set from Clarabel's multipliers: rows 0..n-1 are w <= u, rows n..2n-1 are
        # w >= 0, then one second-order-cone block per quadratic constraint
        n = self.n
        zs = [np.linalg.norm(z[2 * n + j * (R.shape[0] + 2): 2 * n + (j + 1) * (R.shape[0] + 2)])
              for j, R in enumerate(self.R)]
        zmax = max(1.0, np.abs(z[:2 * n]).max(), max(zs, default=0.0))
        hi0 = np.flatnonzero(z[:n] > 1e-6 * zmax)
        lo0 = np.flatnonzero(z[n:2 * n] > 1e-6 * zmax)
        act0 = np.array([j for j, v in enumerate(zs) if v > 1e-6 * zmax], int)
        return self._polish(Pd, c, w, lo0, hi0, act0)

    def _newton_kkt(self, H, c, w0, lo, hi, act, iters=30):
        """Newton's method on the KKT system with the box bounds in lo/hi fixed and the quadratic
        constraints in act as equalities.  Returns w, the multipliers lam of act, and the
        stationarity vector s = H w + c + Jg^T lam (the box multipliers on lo/hi)."""
        n, u = self.n, self.u
        fix = np.zeros(n, bool)
        fix[lo] = fix[hi] = True
        free = np.flatnonzero(~fix)
        w = w0.copy()
        w[lo], w[hi] = 0.0, u[hi]
        J = self.jac_g(w)[act]
        lam = np.linalg.lstsq(J[:, free].T, -(H @ w + c)[free], rcond=None)[0] if act.size else np.zeros(0)
        scale = 1 + np.abs(c).max()
        for _ in range(iters):
            J = self.jac_g(w)[act]
            r1 = (H @ w + c + J.T @ lam)[free]
            r2 = self.g(w)[act]
            if max(np.abs(r1).max(initial=0.0), np.abs(r2).max(initial=0.0)) <= 1e-14 * scale:
                break
            Hl = H + sum(l * self.P[j] for l, j in zip(lam, act))
            K = np.block([[Hl[np.ix_(free, free)], J[:, free].T], [J[:, free], np.zeros((act.size, act.size))]])
            d = np.linalg.lstsq(K, -np.concatenate([r1, r2]), rcond=None)[0]
            w[free] += d[:free.size]
            lam = lam + d[free.size:]
        J = self.jac_g(w)[act]
        return w, lam, H @ w + c + J.T @ lam

    def _polish(self, H, c, w0, lo0, hi0, act0, rounds=20):
        """Active-set refinement of Clarabel's solution w0, started from the working set given by its
        multipliers (lo0, hi0: box bounds, act0: quadratic constraints): solve the KKT system on the
        working set by Newton's method, drop constraints with negative multipliers, add violated ones,
        and repeat.  The result is kept only if it satisfies the KKT conditions to relative accuracy
        1e-11 and is close to w0; otherwise w0 is returned and polish_fail is incremented. The working
        set comes from the multipliers and not from primal slacks, which fails at degenerate solutions
        with weakly active constraints."""
        u = self.u
        lo, hi, act = set(lo0.tolist()), set(hi0.tolist()), set(act0.tolist())
        for _ in range(rounds):
            L, Hh, A = (np.array(sorted(z), int) for z in (lo, hi, act))
            try:
                w, lam, s = self._newton_kkt(H, c, w0, L, Hh, A)
            except np.linalg.LinAlgError:
                break
            sc = 1 + np.abs(s).max()
            tl = 1e-10 * (1 + np.abs(lam).max(initial=0.0))
            changed = False
            for j, l in zip(A, lam):                   # drop quadratic constraints with lam < 0
                if l < -tl:
                    act.discard(j); changed = True
            for i in L:                                # box multiplier s_i >= 0 at lower bounds
                if s[i] < -1e-9 * sc:
                    lo.discard(i); changed = True
            for i in Hh:                               # and s_i <= 0 at upper bounds
                if s[i] > 1e-9 * sc:
                    hi.discard(i); changed = True
            gw = self.g(w)
            for j in np.flatnonzero(gw > 1e-12 * (1 + np.abs(self.bq))):
                if j not in act:
                    act.add(j); changed = True
            for i in np.flatnonzero(w < -1e-12):
                if i not in lo:
                    lo.add(i); changed = True
            for i in np.flatnonzero(w > u + 1e-12):
                if i not in hi:
                    hi.add(i); changed = True
            if not changed:
                free = np.ones(self.n, bool); free[L] = free[Hh] = False
                r1 = np.abs(s[free]).max(initial=0.0)
                r2 = np.abs(self.g(w)[A]).max(initial=0.0)
                ok = max(r1, r2) <= 1e-11 * (1 + np.abs(c).max() + np.abs(H @ w).max())
                if ok and np.linalg.norm(w - w0) <= 1e-3 * (1 + np.linalg.norm(w0)):
                    return w
                break
        self.polish_fail += 1
        return w0

    # ------------------------------------------------- lifted KKT inclusion
    def G(self, z):
        """Lifted operator (F(x) + Jg(x)^T y, -g(x)) on z = (x, y); one evaluation."""
        self.count['G'] += 1
        x, y = z[:self.n], z[self.n:]
        return np.concatenate([self.M @ x + self.q + self.jac_g(x).T @ y, -self.g(x)])
