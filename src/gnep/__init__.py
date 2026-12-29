"""
Best-response methods for jointly convex generalized Nash equilibrium problems: BRF, BR^2, and
FastBR^2, together with the baselines and test problems of the numerical experiments of

    P. Latafat, T. Tatarenko, and A. Bemporad, Correcting best responses: Decision-dependent
    proximal point methods for monotone games, arXiv:2612.21003 (2026).

Algorithms, theorems, and figures cited in this code refer to that paper.

    gnep.quadratic   quadratic games with affine or quadratic shared constraints
    gnep.cournot     Cournot games with nonlinear or linear demand and shared emission constraints
    gnep.inexact     quadratic game with a barrier Newton inner solver (inexact subproblems)
"""
