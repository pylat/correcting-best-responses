"""
Linear-demand Cournot game with convex quadratic production costs of tunable stiffness.

Same data as linear.LinearCournot (demand m_i - d_i s, linear costs b_i, capacities T_i,
emission constraints H x <= h), except that the quadratic cost coefficients are positive,

    a_i = kappa * L * u_i / 2,   u_i ~ U(0, 1),

so that the own curvature 2(a_i + d_i) reaches about kappa * L while the coupling constant
L = ||diag(d)(1 1^T - I)|| is unchanged. Hence L_F / L grows like kappa for kappa >= 1.
"""

import numpy as np

from .linear import LinearCournot


class StiffCournot(LinearCournot):
    def __init__(self, N, kappa, m=3, seed=0):
        super().__init__(N, m=m, seed=seed)
        rng = np.random.default_rng(20_000 + seed)
        self.kappa = kappa
        self.ai = kappa * self.L * rng.uniform(0.0, 1.0, N) / 2
        A = self.jac()
        self.LF = float(np.linalg.norm(A, 2))
        self.mono = float(np.linalg.eigvalsh(0.5 * (A + A.T)).min())
        E = np.diag(self.ai) + 0.5 * (np.outer(self.d, np.ones(N)) + np.outer(np.ones(N), self.d))
        self.Emin = float(np.linalg.eigvalsh(E).min())          # >= 0: linearization condition holds

    def jac(self):
        return np.diag(2 * self.ai + self.d) + np.outer(self.d, np.ones(self.N))
