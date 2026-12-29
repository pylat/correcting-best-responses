"""
BR^2 (Algorithm II) and FastBR^2 (Algorithm III) on the Cournot games.

Every method records cumulative counts (as in methods.py), the natural residual of the current
iterate x^k (which lies in X), and V_gamma(x^k), which the methods compute anyway as a by-product of
the resolvent at x^k.
"""

import numpy as np

from ..anderson import AAII
from .methods import _snapshot
from .subproblem import resolvent


def V_of(P, y, ybar, gam):
    """V_gamma(y) = Psi(y, ybar) - ||y - ybar||^2/(2 gam) for y in X, ybar = J_{gam T_y}(y),
    clipped at 0 (its value in exact arithmetic is nonnegative)."""
    P.count['obj'] += 2
    if hasattr(P, 'psi'):
        return max(P.psi(y, ybar) - np.sum((y - ybar) ** 2) / (2 * gam), 0.0)
    c = P.rivals(y)
    fy = np.sum(P.phi(y) - y * P.p(y + c))
    fb = np.sum(P.phi(ybar) - ybar * P.p(ybar + c))
    return max(fy - fb - np.sum((y - ybar) ** 2) / (2 * gam), 0.0)


def _h(P, z, w):
    """sum_i f_i(w_i, z_{-i}) for the modified costs; Psi(z, w) = _h(z, z) - _h(z, w)."""
    P.count['obj'] += 1
    s = w + P.rivals(z)
    return np.sum(P.phi(w) - w * P.p(s))


def _accept(P, x, xb, xp, gam, nu):
    """The two inequalities of the linesearch of BR^2 with nu/gam in place of L:
       gam ||F(x+, xb) - F(x+, x+)|| <= nu ||x+ - xb||,
       delta(x+) - delta(xb) >= -(nu/gam) ||x - xb|| ||x+ - xb||, delta = Psi(x, .) - Psi(xb, .).
    Returns (accepted, Lest) with Lest the local constant that the two tests measure."""
    a, b = np.linalg.norm(x - xb), np.linalg.norm(xp - xb)
    n1 = np.linalg.norm(P.F2(xp, xb) - P.F2(xp, xp))
    t1 = gam * n1 <= nu * b + 1e-12
    dd = -_h(P, x, xp) - _h(P, xb, xb) + _h(P, xb, xp) + _h(P, x, xb)
    scale = 1e-11 * (1.0 + abs(_h(P, x, x)))
    t2 = dd >= -(nu / gam) * a * b - scale
    L1 = n1 / b if b > 1e-10 else 0.0
    L2 = max(0.0, -dd - scale) / (a * b) if a * b > 1e-12 else 0.0
    return (t1 and t2), max(L1, L2)


def korp_adaptive(P, x0, gam0, variant='base', nu=0.9, eta=0.5, mem=10, rho=0.99 ** 2, sigma=0.1,
                  beta=0.3, M=2, tol=1e-8, max_units=10 ** 5, max_iter=5000, fixed=False, warm=None,
                  gam_max=1e3, inner_tol=1e-12):
    """
    BR^2 (variant 'base') or FastBR^2 (variant 'IV', trial K(x + d) with the type-II Anderson
    directions of anderson.AAII for the residual x - xbar and the parameters of the experiments of
    Upadhyaya, Latafat, and Giselsson, see anderson.py).

    fixed=True: constant stepsize gam0, without any test.
    fixed=False: the linesearch of the paper. The stepsize starts at gam0 and is multiplied by eta
    whenever the base step K(x^k) fails _accept. With warm=t > 1, the next linesearch starts from
    min(t gamma_k, gam_max) (a heuristic not covered by the analysis); otherwise the stepsize is
    nonincreasing. Every change of the stepsize clears the Anderson memory.
    The budget max_units counts evaluations of F.
    """
    assert variant in ('base', 'IV')
    P.reset_counts()
    hist = []
    gam = gam0
    AA, kaa = AAII(P.N, min(mem, P.N), 'FB'), 0
    x = x0.copy()
    xb, st = resolvent(P, x, x, gam, x, inner_tol)
    V = V_of(P, x, xb, gam)
    acc, red, nblend = 0, 0, 0
    for k in range(1, max_iter + 1):
        _snapshot(P, hist, P.residual(x), V=V, gam=gam, accepted=acc, reductions=red, status=st)
        if hist[-1]['res'] <= tol or P.count['grad'] >= max_units:
            break
        # base step with stepsize test
        w = None          # with fixed=True, the nominal step is computed only if needed
        while True:
            if fixed and variant != 'base':
                break
            w, st = resolvent(P, x, xb, gam, xb, inner_tol)
            if fixed:
                break
            ok_g, _ = _accept(P, x, xb, w, gam, nu)
            if ok_g:
                break
            gam = eta * gam
            red += 1
            AA, kaa = AAII(P.N, min(mem, P.N), 'FB'), 0
            xb, st = resolvent(P, x, x, gam, xb, inner_tol)
            V = V_of(P, x, xb, gam)
        xnew = None
        if variant != 'base':
            kaa += 1
            d, ok = AA.compute_direction(x, xb, w, None, None, kaa)
            ok = ok and np.all(np.isfinite(d))
            if ok:
                y = x + d
                yb0, st = resolvent(P, y, y, gam, xb, inner_tol)
                yh, st = resolvent(P, y, yb0, gam, yb0, inner_tol)
                yhb, st = resolvent(P, yh, yh, gam, yb0, inner_tol)
                Vh = V_of(P, yh, yhb, gam)
                if Vh <= rho * V:
                    xnew, xbnew, Vnew, acc = yh, yhb, Vh, acc + 1
                else:
                    if w is None:
                        w, st = resolvent(P, x, xb, gam, xb, inner_tol)
                    thr = V - sigma * (1 - nu ** 2) / (2 * gam) * np.sum((w - xb) ** 2)
                    tau = beta
                    for i in range(M):
                        xt = (1 - tau) * w + tau * yh
                        xtb, st = resolvent(P, xt, xt, gam, xb, inner_tol)
                        Vt = V_of(P, xt, xtb, gam)
                        if Vt <= thr:
                            xnew, xbnew, Vnew = xt, xtb, Vt
                            nblend += 1
                            break
                        tau *= beta
            AA.post_step_update(x, None, xb, None, w, None, None, None, None, None, kaa)
        gnew = min(gam * warm, gam_max) if warm and not fixed else gam
        if xnew is None:
            if w is None:
                w, st = resolvent(P, x, xb, gam, xb, inner_tol)
            xnew = w
            if gnew > gam * 1.01:     # the next linesearch starts from gnew: compute xbar^{k+1} there
                gam = gnew
                AA, kaa = AAII(P.N, min(mem, P.N), 'FB'), 0
            xbnew, st = resolvent(P, xnew, xnew, gam, xb, inner_tol)
            Vnew = V_of(P, xnew, xbnew, gam)
        if gnew > gam * 1.01:         # the candidate or blend was evaluated at gamma_k
            gam = gnew
            AA, kaa = AAII(P.N, min(mem, P.N), 'FB'), 0
            xbnew, st = resolvent(P, xnew, xnew, gam, xbnew, inner_tol)
            Vnew = V_of(P, xnew, xbnew, gam)
        x, xb, V = xnew, xbnew, Vnew
    hist[-1]['nblend'] = nblend
    return x, hist
