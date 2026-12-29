"""
Every setting of the numerical experiments of the paper. The experiment scripts read only this file.
"""

TOL = 1e-10                 # all runs stop once the natural residual r <= TOL (inexact runs: INEXACT['tol'])
MAX_ITER = 10 ** 7          # the budgets end the runs; this only lifts the iteration caps of the solvers
SEEDS = list(range(10))     # instances 0..9
WORKERS = 6                 # parallel runs; timed runs use one performance core each (src/gnep/timing.py)

# ------------------------------------------------- quadratic games (Figures 1, 2, and 3)
QUADRATIC = dict(
    kappas=[1e1, 1e2, 1e3, 1e4],    # sweep over kappa with m = m0
    m0=5,
    kappa_m=1e2,                    # sweep over m with kappa = kappa_m
    ms=[20, 50, 100],
    trace_seed=0,
)
AFFINE = dict(              # top rows of Figures 1 and 2
    budget=10 ** 5,         # iterations (one or more programs over X each)
    methods=['ours', 'korp', 'korp5', 'tseng', 'agraal', 'adafrb', 'relax'],
    extra=['ours_ls', 'korp_ls'],   # linesearch variants, not in the paper: run and plot with --extra
    trace_xmax=[500, 1500, 4000, 3000],     # x-limits of the trace panels, one per kappa
)
QC = dict(                  # bottom rows of Figures 1 and 2
    budget=10 ** 4,
    methods=['ours', 'korp', 'korp5', 'tseng', 'agraal', 'adafrb'],
    sparse_residual=['tseng', 'agraal', 'adafrb'],   # residual every 10th iteration (it costs a program over X)
    res_every=10,
    trace_xmax=1000,
)

BILINEAR = dict(            # Figure 3: Q_i = 0, affine coupling constraints
    kappa=1e1,              # scales q only, since Q_i = 0
    m=5,
    n_singular=10,          # all eigenvalues of every Q_i are zero
    budget=10 ** 5,         # as AFFINE
    methods=['ours', 'korp', 'korp5', 'tseng', 'agraal', 'adafrb', 'relax'],
    trace_xmax=[2000, 100000],      # the two ranges of the cost in Figure 3
    relax_iters=200,                # iterations of the relaxation method shown in lq_bilinear_relax.pdf (not in the paper)
)

# ----------------------------------------------------- Cournot games (Figures 4 and 5)
COURNOT_LINEAR = dict(      # data of Bigi and Passacantando: Figure 4 (top row), Figure 5
    Ns=[10, 50, 100],
    budget=2 * 10 ** 5,     # evaluations of F; no run exhausts it
    inner_tol=1e-12,        # unused: the subproblems are exact weighted projections (src/gnep/cournot/linear.py)
    stepsize=0.99,          # our methods: 0.99 / L; Tseng: 0.99 / L_F
    methods=['algI', 'korp', 'flex4', 'tseng-proj', 'agraal-proj', 'adafrb1-proj'],
    table_tols=[1e-6, 1e-10],
)
COURNOT_STIFF = dict(       # convex costs a_i = kappa L u_i / 2: Figure 4 (bottom row)
    kappas=[1, 10, 100, 1000],
    Ns=[10, 50, 100],
    trace_N=100,            # residual traces (cournot_stiff_traces.pdf, not in the paper)
    budget=2 * 10 ** 5,
    stepsize=0.99,
    methods=['algI', 'korp', 'flex4', 'tseng-proj', 'agraal-proj', 'adafrb1-proj'],
)
COURNOT_NONLINEAR = dict(   # not in the paper (python cournot/runme.py run --games nonlinear)
    Ns=[10, 100, 1000],
    budget=10 ** 5,         # evaluations of F
    inner_tol=1e-12,        # IPOPT tolerance of the subproblems (mu_min: src/gnep/cournot/subproblem.py)
    methods=['ours-warm', 'korp-warm', 'flex4-ls',            # BRF, BR^2, FastBR^2 (figure and table)
             'ours-rho', 'ours-dir', 'ours-const',             # BRF initializations (table only)
             'relaxation', 'tseng-proj', 'agraal-proj', 'adafrb1-proj'],
    table_tols=[1e-6, 1e-8],
)

# -------------------------------------- inner stopping criteria (not in the paper)
INEXACT = dict(
    tol=1e-7,
    report_tol=1e-6,
    variants=['alg2', 'fix1e-2', 'fix1e-4', 'fix1e-6', 'sum1', 'sum1e-2'],
    trace_seed=0,
)

# ------------------------- KKT reformulation, planted v-GNE (Figure 6); timed runs
LIFTED = dict(
    kappa=10.0,
    m=100,
    s_values=[10, 25, 50, 75, 90, 100], # test A: Gaussian rows, s active
    s_b=25,                             # test B: s_b active rows g + delta xi_j
    deltas=[10, 1, 0.3, 0.1, 0.03],
    budget_ours=10 ** 5,                # QPs
    budget_lifted=10 ** 6,              # evaluations of G
)
