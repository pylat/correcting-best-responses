"""
The bilinear game of the paper (Example 2.2): f_1(x) = x_1 x_2, f_2(x) = -x_1 x_2, X = R^2.
The regularized best response p_gamma(x) = (I - gamma C) x grows the norm by sqrt(1 + gamma^2) at every
step, so iterating it diverges, whereas the corrections BRF, BR^2, and FastBR^2 converge to the v-GNE 0.
"""

import numpy as np
import pytest

from gnep.quadratic import methods


class Bilinear:
    """Duck-typed game with the interface the methods of gnep.quadratic.methods use."""
    n = 2
    D = np.zeros((2, 2))
    C = np.array([[0.0, 1.0], [-1.0, 0.0]])
    q = np.zeros(2)
    L = LF = 1.0
    M = C

    def reset_counts(self):
        self.count = {'qp': 0, 'F': 0, 'G': 0}

    def _qp(self, H, c, count=True):
        self.count['qp'] += 1
        return np.linalg.solve(H, -c)       # X = R^2: no constraints

    def best_response(self, x, gam):
        self.count['F'] += 1
        return self._qp(self.D + np.eye(2) / gam, self.C @ x + self.q - x / gam)

    def F(self, x):
        self.count['F'] += 1
        return self.M @ x + self.q

    def residual(self, x):
        return float(np.linalg.norm(self.M @ x + self.q))


def test_iterated_best_response_diverges():
    P, gam = Bilinear(), 0.5
    P.reset_counts()
    x = np.array([1.0, 0.5])
    for _ in range(10):
        x_new = P.best_response(x, gam)
        assert np.linalg.norm(x_new) ** 2 == pytest.approx((1 + gam ** 2) * np.linalg.norm(x) ** 2)
        x = x_new


@pytest.mark.parametrize('run', [
    lambda P: methods.prox_rosen(P, np.array([1.0, 0.5]), tol=1e-8),
    lambda P: methods.korp(P, np.array([1.0, 0.5]), variant='base', tol=1e-8),
    lambda P: methods.korp(P, np.array([1.0, 0.5]), variant='IV', tol=1e-8),
], ids=['BRF', 'BR2', 'FastBR2'])
def test_corrections_converge(run):
    x, hist = run(Bilinear())
    assert hist[-1]['res'] <= 1e-8
    assert np.linalg.norm(x) <= 1e-7
