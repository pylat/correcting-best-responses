"""BRF, BR^2, and FastBR^2 on a small quadratic game with affine shared constraints."""

import numpy as np
import pytest

from gnep.quadratic.game import QuadraticGame
from gnep.quadratic import methods

TOL = 1e-8


@pytest.fixture(scope='module')
def game():
    return QuadraticGame(N=3, ni=4, m=2, kappa=10.0, seed=0)


@pytest.fixture(scope='module')
def solution(game):
    x, _ = methods.prox_rosen(game, np.zeros(game.n), tol=1e-12)
    return x


@pytest.mark.parametrize('run', [
    lambda P, x0: methods.prox_rosen(P, x0, tol=TOL),
    lambda P, x0: methods.korp(P, x0, variant='base', tol=TOL),
    lambda P, x0: methods.korp(P, x0, variant='IV', tol=TOL),
    lambda P, x0: methods.tseng(P, x0, tol=TOL),
], ids=['BRF', 'BR2', 'FastBR2', 'Tseng'])
def test_methods_reach_the_same_v_gne(game, solution, run):
    x, hist = run(game, np.zeros(game.n))
    assert hist[-1]['res'] <= TOL
    assert np.linalg.norm(x - solution) <= 1e-5 * (1 + np.linalg.norm(solution))


def test_brf_fejer_inequality(game, solution):
    """Theorem 2.3: ||x^{k+1} - x*||^2 <= ||x^k - x*||^2 - (1 - gam^2 L^2) ||x^k - xbar^k||^2."""
    gam = 0.99 / game.L
    x = np.zeros(game.n)
    for _ in range(30):
        xb = game.best_response(x, gam)
        x_new = xb - gam * (game.C @ (xb - x))
        lhs = np.linalg.norm(x_new - solution) ** 2
        rhs = np.linalg.norm(x - solution) ** 2 - (1 - (gam * game.L) ** 2) * np.linalg.norm(x - xb) ** 2
        assert lhs <= rhs + 1e-9
        x = x_new


def test_br2_decreases_the_gap(game):
    """Theorem 2.5: V_gamma decreases along BR^2 (the skew coupling satisfies the linearization condition)."""
    _, hist = methods.korp(game, np.zeros(game.n), variant='base', tol=1e-6)
    V = np.array([r['V'] for r in hist if 'V' in r])
    assert len(V) > 5
    assert np.all(np.diff(V) <= 1e-12 * (1 + V[:-1]))


def test_residual_vanishes_at_the_solution(game, solution):
    assert game.residual(solution) <= 1e-9
