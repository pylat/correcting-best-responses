"""BRF, BR^2, and FastBR^2 on a small Cournot game with linear demand and shared emission constraints."""

import numpy as np
import pytest

from gnep.cournot import instance
from gnep.cournot.methods import prox_rosen
from gnep.cournot.br2 import korp_adaptive

TOL = 1e-8


@pytest.fixture(scope='module')
def game():
    return instance.linear(10, 0)


def run(name, P, x0):
    gam = 0.99 / P.L
    kw = dict(tol=TOL, max_units=10 ** 5, max_iter=10 ** 5, inner_tol=1e-12)
    if name == 'BRF':
        return prox_rosen(P, x0, init='const', gam_const=gam, nu=1e10, **kw)
    return korp_adaptive(P, x0, gam0=gam, variant='base' if name == 'BR2' else 'IV', fixed=True, **kw)


@pytest.mark.parametrize('name', ['BRF', 'BR2', 'FastBR2'])
def test_methods_reach_the_tolerance(game, name):
    P, x0 = game
    _, hist = run(name, P, x0)
    assert np.nanmin([r['res'] for r in hist]) <= TOL


def test_methods_agree(game):
    P, x0 = game
    sols = [run(name, P, x0)[0] for name in ('BRF', 'BR2', 'FastBR2')]
    for x in sols[1:]:
        assert np.linalg.norm(x - sols[0]) <= 1e-5 * (1 + np.linalg.norm(sols[0]))
