"""
The subproblem of the best-response methods on the Cournot games, solved by IPOPT (A. Waechter and
L. T. Biegler, On the implementation of an interior-point filter line-search algorithm for
large-scale nonlinear programming, Math. Program., 106 (2006), pp. 25-57):

    min_w sum_i f_i(w_i, z_{-i}) + 1/(2 gam)||w - x||^2  s.t.  0 <= w <= ub, H w <= h.

With z = x it is the best response of BRF (best_response), and with general z the resolvent
J_{gam T_z}(x) of BR^2 and FastBR^2 (resolvent). Games with an exact solver P.subproblem (the
linear-demand games, where the subproblem is a weighted projection onto X) use it instead of IPOPT,
so cyipopt is needed only for the game with nonlinear demand. Each solve increments
P.count['subproblem'], and every gradient evaluation of IPOPT increments P.count['grad'] (one
evaluation of F).
"""

import numpy as np

# Lower bound on IPOPT's barrier parameter. IPOPT's default 1e-11 limits the natural residual of
# all best-response methods to about 2e-10 for N = 1000.
MU_MIN = 1e-16


class _BR:
    """min_w sum_i f_i(w_i, x_{-i}) + 1/(2 gam)||w - x||^2  s.t. w >= 0, H w <= h."""

    def __init__(self, P, x, gam):
        self.P, self.x, self.gam = P, x, gam
        self.c = P.rivals(x)

    def objective(self, w):
        P = self.P
        P.count['obj'] += 1
        s = w + self.c
        return np.sum(P.phi(w) - w * P.p(s)) + np.sum((w - self.x) ** 2) / (2 * self.gam)

    def gradient(self, w):
        P = self.P
        P.count['grad'] += 1
        s = w + self.c
        return P.dphi(w) - P.p(s) - w * P.dp(s) + (w - self.x) / self.gam

    def constraints(self, w):
        return self.P.H @ w

    def jacobian(self, w):
        return self.P.H.ravel()

    def hessianstructure(self):
        i = np.arange(self.P.N)
        return i, i

    def hessian(self, w, lagrange, obj_factor):
        P = self.P
        P.count['hess'] += 1
        s = w + self.c
        d = P.d2phi(np.maximum(w, 1e-300)) - 2 * P.dp(s) - w * P.d2p(s) + 1.0 / self.gam
        return obj_factor * d


class _BRz(_BR):
    """min_w sum_i f_i(w_i, z_{-i}) + 1/(2 gam)||w - x||^2  s.t. w >= 0, H w <= h."""

    def __init__(self, P, x, z, gam):
        super().__init__(P, x, gam)
        self.c = P.rivals(z)


def _solve(P, br, w0, tol, constrained=True):
    import cyipopt
    N = P.N
    if constrained:
        m, cl, cu = P.m, np.full(P.m, -1e20), P.h
    else:
        m, cl, cu = 0, np.zeros(0), np.zeros(0)
        br.constraints = lambda w: np.zeros(0)
        br.jacobian = lambda w: np.zeros(0)
    nlp = cyipopt.Problem(n=N, m=m, problem_obj=br, lb=np.zeros(N), ub=getattr(P, 'ub', np.full(N, 1e20)),
                          cl=cl, cu=cu)
    for k, v in [('print_level', 0), ('sb', 'yes'), ('tol', tol), ('max_iter', 1000),
                 ('mu_strategy', 'adaptive'), ('bound_relax_factor', 0.0)]:
        nlp.add_option(k, v)
    nlp.add_option('mu_min', MU_MIN)
    w, info = nlp.solve(np.maximum(w0, 1e-8))
    return np.maximum(w, 0.0), info['status']


def best_response(P, x, gam, w0, tol=1e-8, constrained=True):
    """The subproblem at x (z = x) from w0. With constrained=False, H w <= h is dropped (used to
    compute the equilibrium without shared constraints). Returns (w, ipopt status)."""
    P.count['subproblem'] += 1
    if constrained and getattr(P, 'subproblem', None) is not None:   # exact solver of the game (linear demand)
        return P.subproblem(x, x, gam), 0
    return _solve(P, _BR(P, x, gam), w0, tol, constrained)


def resolvent(P, x, z, gam, w0, tol=1e-12):
    """J_{gam T_z}(x) from w0, one convex program. Returns (w, ipopt status)."""
    P.count['subproblem'] += 1
    if getattr(P, 'subproblem', None) is not None:     # exact solver of the game (linear demand)
        return P.subproblem(x, z, gam), 0
    return _solve(P, _BRz(P, x, z, gam), w0, tol)
