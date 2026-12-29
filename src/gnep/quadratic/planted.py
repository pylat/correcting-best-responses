"""
Quadratic games with a planted v-GNE and a controlled set of active shared constraints.

The players' costs are those of game.QuadraticGame (N = 10, ni = 10, own curvature with 2 zero eigenvalues and the rest in [1, kappa],
skew coupling with ||C|| = 1). The shared constraints H x <= h have m rows of norm one. We fix
x* = u / 2, inside the box, and multipliers y*_j ~ U(1, 10) for the first s constraints, and set
h_j = <H_j, x*> for j <= s, h_j = <H_j, x*> + U(0.1, 1) for j > s, and q = -(M x* + H^T y*).
Hence x* is the v-GNE, with exactly s active shared constraints.

    rows='random':      all rows Gaussian, normalized (test A, varying s).
    rows='correlated':  active rows g + delta xi_j with g, xi_j Gaussian, normalized; inactive rows
                        Gaussian, normalized (test B, varying delta; small delta: nearly parallel rows).
"""

import numpy as np

from .game import QuadraticGame


def planted(m, s, seed, rows='random', delta=None, kappa=10.0):
    P = QuadraticGame(kappa=kappa, m=m, seed=seed)
    rng = np.random.default_rng(7000 + seed)
    H = rng.standard_normal((m, P.n))
    if rows == 'correlated':
        g = rng.standard_normal(P.n)
        H[:s] = g[None, :] + delta * rng.standard_normal((s, P.n))
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    xs = P.u / 2
    ys = np.zeros(m)
    ys[:s] = rng.uniform(1.0, 10.0, s)
    h = H @ xs
    h[s:] += rng.uniform(0.1, 1.0, m - s)
    P.set_constraints(H, h)
    P.q = -(P.M @ xs + H.T @ ys)
    P.x_star, P.y_star = xs, ys
    sv = np.linalg.svd(H[:s], compute_uv=False)
    P.sv_active = (float(sv.min()), float(sv.max()))
    return P
