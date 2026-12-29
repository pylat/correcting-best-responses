"""
Quadratic GNEP with ill-conditioned players and weak skew coupling (affine shared constraints).

Player i minimizes
    f_i(x) = 1/2 <Q_i x_i, x_i> + sum_{j != i} <C_ij x_j, x_i> + <q_i, x_i>
over the shared set X = {x : A x <= b, 0 <= x <= u}.  Then F(x) = M x + q with M = D + C,
D = blkdiag(Q_i), and C = eps * G with G_ji = -G_ij^T, zero diagonal blocks, and ||G|| = 1.
Each Q_i has its n_singular = 2 smallest eigenvalues set to 0 and the remaining ni - 2 log-spaced in
[1, kappa], so F is monotone but not strongly monotone for every kappa (matches gnep.inexact.QCGame's
n_singular = 2), while L = ||C|| = 1 and L_F = ||M|| ~ kappa are unaffected. With n_singular = ni,
Q_i = 0 for all i, which gives the bilinear games (F affine with skew-symmetric linear part, L_F = L).

Every QP over X (a subproblem of BRF or a projection onto X) is strictly convex, with Hessian
D + I/gam or I, and is solved by the dual active-set method of Goldfarb and Idnani (Math. Program.,
27 (1983), pp. 1-33) as implemented in quadprog, followed by two steps of iterative refinement on the active set it returns
(see `_refine`); each call increments `self.count['qp']`, and evaluations of F increment
`self.count['F']`.  If quadprog raises an error, Clarabel (tolerances 1e-11) solves the QP and
`self.qp_fallback` is incremented.
"""

import numpy as np
import scipy.sparse as sp
import clarabel
import quadprog


class QuadraticGame:
    def __init__(self, N=10, ni=10, m=5, kappa=1e3, eps=1.0, seed=0, n_singular=2):
        rng = np.random.default_rng(seed)
        self.N, self.ni, self.n, self.m = N, ni, N * ni, m
        n = self.n
        self.blocks = [slice(i * ni, (i + 1) * ni) for i in range(N)]

        # players' own curvature: n_singular zero eigenvalues, the rest log-spaced in [1, kappa], so F
        # is merely monotone (not strongly) for every kappa; n_singular = ni gives Q_i = 0
        D = np.zeros((n, n))
        for blk in self.blocks:
            U, _ = np.linalg.qr(rng.standard_normal((ni, ni)))
            eigs = np.concatenate([np.zeros(n_singular), np.logspace(0, np.log10(kappa), ni - n_singular)])
            D[blk, blk] = U @ np.diag(eigs) @ U.T
        # skew coupling with zero diagonal blocks, normalized to ||G|| = 1
        B = rng.standard_normal((n, n))
        for blk in self.blocks:
            B[blk, blk] = 0.0
        G = B - B.T
        G /= np.linalg.norm(G, 2)
        self.D, self.C = D, eps * G
        self.M = self.D + self.C
        self.q = -kappa * rng.uniform(0.5, 1.5, n)

        # shared constraints A x <= b, active at the solution, and box 0 <= x <= u
        self.u = np.full(n, 10.0)
        self.A = rng.uniform(0.0, 1.0, (m, n))
        self.b = 0.3 * self.A @ self.u

        # Lipschitz constants: L = ||C||, the constant of F2(w, .), and ||M||.  The per-player
        # bound sqrt(sum L_i^2), L_i = ||(C_ij)_{j != i}||, is kept for reference only.
        Li = [np.linalg.norm(self.C[blk, :], 2) for blk in self.blocks]
        self.L_players = float(np.sqrt(np.sum(np.square(Li))))
        self.L = float(np.linalg.norm(self.C, 2))
        self.LF = float(np.linalg.norm(self.M, 2))

        self.set_constraints(self.A, self.b)
        self._settings = clarabel.DefaultSettings()
        self._settings.verbose = False
        for k in ('tol_gap_abs', 'tol_gap_rel', 'tol_feas'):
            setattr(self._settings, k, 1e-11)
        self.qp_fallback = 0
        self.refine_reject = 0
        self.reset_counts()

    def set_constraints(self, A, b):
        """Set X = {A w <= b, 0 <= w <= u} and the solver data: G w <= h for Clarabel, C' w >= -h for quadprog."""
        n = self.n
        self.A, self.b = A, b
        self._Acon = sp.csc_matrix(np.vstack([A, np.eye(n), -np.eye(n)]))
        self._bcon = np.concatenate([b, self.u, np.zeros(n)])
        self._Cq = np.ascontiguousarray(-self._Acon.toarray().T)
        self._bq = -self._bcon

    def reset_counts(self):
        self.count = {'qp': 0, 'F': 0, 'G': 0}

    # ----------------------------------------------------------------- oracles
    def F(self, x):
        self.count['F'] += 1
        return self.M @ x + self.q

    def _qp(self, P, c, count=True):
        """argmin_{w in X} 1/2 <P w, w> + <c, w>, with P positive definite in all uses
        (D + I/gam for the subproblems, I for the projections)."""
        if count:
            self.count['qp'] += 1
        H = np.ascontiguousarray(P.toarray() if sp.issparse(P) else P, dtype=float)
        try:
            out = quadprog.solve_qp(H, -np.asarray(c, dtype=float), self._Cq, self._bq)
        except ValueError:
            self.qp_fallback += 1
        else:
            return self._refine(H, np.asarray(c, dtype=float), out[0], out[4], out[5])
        s = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(H)).tocsc(), c, self._Acon, self._bcon,
                                   [clarabel.NonnegativeConeT(self._Acon.shape[0])], self._settings)
        return np.array(s.solve().x)

    def _refine(self, H, c, w, lag, iact, steps=2):
        """Iterative refinement of the quadprog solution on the active set it returns.

        The variables at a bound are fixed there, and the optimality system of the remaining
        variables and the active rows of A is refined with residuals in long double.  The error of a
        backward-stable solver is about cond(H) eps, and r(w) amplifies it by L_F, so without this
        step the methods with subproblems stall at r ~ kappa^2 eps.  The refined point is kept only if
        it is feasible with nonnegative multipliers; otherwise `self.refine_reject` is incremented and
        the quadprog point is returned."""
        m, n = self.A.shape[0], self.n
        act = np.asarray(iact, dtype=int)
        act = act[act > 0] - 1
        gen = np.sort(act[act < m])
        up = act[(act >= m) & (act < m + n)] - m
        lo = act[act >= m + n] - m - n
        z = w.copy()
        z[up], z[lo] = self.u[up], 0.0
        free = np.ones(n, dtype=bool)
        free[up] = free[lo] = False
        Ag = self.A[gen][:, free]
        K = np.block([[H[np.ix_(free, free)], Ag.T], [Ag, np.zeros((len(gen), len(gen)))]])
        lam = lag[gen].copy()
        Hl, cl = H.astype(np.longdouble), c.astype(np.longdouble)
        Al, bl = self.A[gen].astype(np.longdouble), self.b[gen].astype(np.longdouble)
        nf = int(free.sum())
        for _ in range(steps):
            zl, ll = z.astype(np.longdouble), lam.astype(np.longdouble)
            r1 = -(Hl @ zl + cl + Al.T @ ll)[free]
            r2 = bl - Al @ zl
            try:
                dz = np.linalg.solve(K, np.concatenate([r1, r2]).astype(float))
            except np.linalg.LinAlgError:
                self.refine_reject += 1
                return w
            z[free] += dz[:nf]
            lam += dz[nf:]
        tol = 1e-9 * (1.0 + np.abs(w).max())
        if (np.all(self.A @ z <= self.b + tol) and np.all(z >= -tol) and np.all(z <= self.u + tol)
                and np.all(lam >= -tol)):
            return z
        self.refine_reject += 1
        return w

    def proj_X(self, v, count=True):
        return self._qp(sp.eye(self.n), -v, count)

    def best_response(self, x, gam):
        """Subproblem of BRF: argmin_{w in X} sum_i f_i(w_i, x_{-i}) + 1/(2 gam) ||w - x||^2."""
        self.count['F'] += 1
        return self._qp(self.D + np.eye(self.n) / gam, self.C @ x + self.q - x / gam)

    # ------------------------------------------------- lifted KKT inclusion
    def G(self, z):
        """Lifted operator (F(x) + A^T y, b - A x) on z = (x, y); one evaluation."""
        self.count['G'] += 1
        x, y = z[:self.n], z[self.n:]
        return np.concatenate([self.M @ x + self.q + self.A.T @ y, self.b - self.A @ x])

    def proj_lifted(self, z):
        """Projection onto [0, u] x R^m_+, not counted."""
        return np.concatenate([np.clip(z[:self.n], 0.0, self.u), np.maximum(z[self.n:], 0.0)])

    def residual(self, x):
        """Natural residual ||x - P_X(x - F(x))||, not counted."""
        return float(np.linalg.norm(x - self.proj_X(x - (self.M @ x + self.q), count=False)))
