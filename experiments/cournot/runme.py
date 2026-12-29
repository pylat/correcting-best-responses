"""
Cournot-Nash equilibrium problem (Figures 4 and 5).

    python runme.py run [--seeds 2] [--games linear stiff]     runs in results/
    python runme.py plot            cournot_linear.pdf          Figure 4, top row
                                    cournot_stiff_kappa.pdf     Figure 4, bottom row
                                    cournot_linear_N.pdf        Figure 5 (arXiv version)
                                    cournot_stiff_traces.pdf    (not in the paper)
                                    cournot_linear_table.tex    (not in the paper)

The figures are written to this folder.

'linear' is the game with the data of Bigi and Passacantando, 'stiff' the same game with the convex
production costs a_i = kappa L u_i / 2. The game with nonlinear demand is not in the paper; '--games nonlinear'
runs it, and plot then also writes cournot_all.pdf and cournot_table.tex.

Cost is the number of programs over X: subproblems for our methods and the relaxation method,
projections onto X for Tseng's method, aGRAAL, and adaFRB_1. Budgets count evaluations of F.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import common
import config
import runners

import numpy as np
import matplotlib.pyplot as plt

from gnep.cournot import instance

EXP = 'cournot'
NL, LIN, ST = config.COURNOT_NONLINEAR, config.COURNOT_LINEAR, config.COURNOT_STIFF

# key: table label, style
OURS_LIN = [('algI', 'BRF', common.BRF), ('korp', r'BR\(^2\)', common.BR2), ('flex4', r'FastBR\(^2\)', common.FASTBR2)]
PROJ = [('tseng-proj', 'Tseng', common.TSENG), ('agraal-proj', 'aGRAAL', common.AGRAAL),
        ('adafrb1-proj', r'adaFRB\(_1\)', common.ADAFRB)]
OURS_NL = [('ours-warm', 'BRF', common.BRF), ('korp-warm', r'BR\(^2\)', common.BR2),
           ('flex4-ls', r'FastBR\(^2\)', common.FASTBR2)]
BRF_ALT = [('ours-rho', r'BRF, \(\gamma_{k,0}\) from \(\|\mathrm{Jac}_2\,\mathcal F(x^k,x^k)\|\)'),
           ('ours-dir', r'BRF, \(\gamma_{k,0}\) from a directional estimate'),
           ('ours-const', r'BRF, \(\gamma_{k,0}=1\)')]
RELAX = [('relaxation', 'relaxation', common.RELAX)]


def name(game, N, seed, key, kappa=None):
    return f'{game}_N{N}_s{seed}_{key}' if kappa is None else f'{game}_k{kappa}_N{N}_s{seed}_{key}'


def load(game, N, seed, key, kappa=None):
    return common.load(common.result_path(EXP, name(game, N, seed, key, kappa)))


def unit(key):
    return 'proj' if key.endswith('-proj') else 'subproblem'


def task(job):
    game, kappa, N, seed, key = job
    path = common.result_path(EXP, name(game, N, seed, key, kappa))
    if os.path.exists(path):
        return None
    info = {}
    if game == 'nonlinear':
        from gnep.cournot.subproblem import MU_MIN
        P, x0 = instance.nonlinear(N, seed, cache_dir=os.path.join(common.results_dir(EXP), 'calibration'))
        _, hist = runners.cournot_nonlinear(key, P, x0, NL['budget'], NL['inner_tol'], config.TOL, config.MAX_ITER)
        info = dict(budget=NL['budget'], inner_tol=NL['inner_tol'], mu_min=MU_MIN)
    elif game == 'linear':
        P, x0 = instance.linear(N, seed)
        _, hist = runners.cournot_linear(key, P, x0, LIN['budget'], LIN['inner_tol'], config.TOL, LIN['stepsize'],
                                         max_iter=config.MAX_ITER)
        info = dict(budget=LIN['budget'], L=P.L, mono=P.mono)
    else:
        P, x0 = instance.stiff(N, kappa, seed)
        _, hist = runners.cournot_linear(key, P, x0, ST['budget'], LIN['inner_tol'], config.TOL, ST['stepsize'],
                                         max_iter=config.MAX_ITER)
        info = dict(budget=ST['budget'], L=P.L, LF=P.LF, mono=P.mono, Emin=P.Emin)
    common.save(path, hist, game=game, kappa=kappa, N=N, seed=seed, method=key, tol=config.TOL,
                max_iter=config.MAX_ITER, **info)
    h = hist[-1]
    return f"res {np.nanmin([r['res'] for r in hist]):.1e} grad {h['grad']} sub {h['subproblem']} proj {h.get('proj', 0)}"


def fig_residuals(game, Ns, methods, path, legend=True):
    """Natural residual of the first instance against programs over X, cut at config.TOL."""
    common.plot_style()
    tol = config.TOL
    fig, axs = plt.subplots(1, len(Ns), figsize=(6.0, 1.85), sharey=True)
    for ax, N in zip(axs, Ns):
        reached = []
        for key, _, (lab, col, mk, ls) in methods:
            h = load(game, N, config.SEEDS[0], key)
            if h is None:
                continue
            x = np.array([r[unit(key)] for r in h['hist']], float)
            y = np.array([r['res'] for r in h['hist']], float)
            keep = np.isfinite(y)
            x, y = x[keep], y[keep]
            if np.any(y <= tol):
                k = int(np.argmax(y <= tol)) + 1
                x, y = x[:k], y[:k]
                reached.append(x[-1])
            ax.semilogy(x, y, color=col, ls=ls, lw=1.2, marker=mk, ms=3.5, markevery=max(1, len(x) // 6), label=lab)
        if reached:
            ax.set_xlim(0, 1.25 * max(reached))
        ax.axhline(tol, color=common.INK2, lw=0.5, ls=':')
        ax.set_ylim(bottom=tol / 10)
        ax.set_title(f'$N={N}$', fontsize=8, color=common.INK)
        ax.set_xlabel(r'programs over $X$')
        common.style_ax(ax)
    axs[0].set_ylabel('natural residual')
    if legend:
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 1.02), fontsize=7, handlelength=2.6,
                   columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88 if legend else 1))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def fig_stiff_traces(methods, path):
    """Natural residual of the first instance with N = trace_N against programs over X, one panel per
    kappa. No legend: not in the paper."""
    common.plot_style()
    N = ST['trace_N']
    fig, axs = plt.subplots(1, len(ST['kappas']), figsize=(6.0, 1.7), sharey=True)
    for ax, k in zip(axs, ST['kappas']):
        xm = 0
        for key, _, (lab, col, mk, ls) in methods:
            h = load('stiff', N, config.SEEDS[0], key, k)
            if h is None:
                continue
            x = np.array([r[unit(key)] for r in h['hist']], float)
            y = np.array([r['res'] for r in h['hist']], float)
            ax.semilogy(x, y, color=col, ls=ls, lw=1.1, marker=mk, ms=3, markevery=max(1, len(x) // 6))
            xm = max(xm, x[-1])
        ax.axhline(config.TOL, color=common.INK2, lw=0.5, ls=':')
        ax.set_xlim(-0.03 * xm, xm)
        ax.set_title(rf'$\kappa={k}$, $N={N}$', fontsize=8, color=common.INK)
        ax.set_xlabel(r'programs over $X$')
        common.style_ax(ax)
    axs[0].set_ylabel('natural residual')
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def fig_stiff_kappa(methods, seeds, path):
    """Programs over X to reach config.TOL against kappa, one panel per N, median and range over the
    instances (a failed run counting as infinite; range over the successful runs). An x at the top marks
    an infinite median. No legend: this is the bottom row of Figure 4, whose top row (cournot_linear.pdf)
    has one."""
    common.plot_style()
    fig, axs = plt.subplots(1, len(ST['Ns']), figsize=(6.0, 1.95))
    xs = np.array(ST['kappas'], float)
    for ax, N in zip(axs, ST['Ns']):
        for j, (key, _, (lab, col, mk, ls)) in enumerate(methods):
            med, lo, hi = [], [], []
            for k in ST['kappas']:
                hs = [h for h in (load('stiff', N, s, key, k) for s in seeds) if h is not None]
                v = [common.first_hit(h, unit(key), config.TOL) for h in hs]
                if len(hs) and None in v:
                    print(f'stiff N={N} kappa={k} {key}: {v.count(None)}/{len(hs)} runs miss r<={config.TOL:g}')
                nf = v.count(None)
                v = [x for x in v if x is not None]
                allv = sorted(v) + [np.inf] * nf      # a failed run counts as infinite in the median
                med.append(np.median(allv) if allv else np.nan)
                lo.append(min(v) if v else np.nan)
                hi.append(max(v) if v else np.nan)
            med, lo, hi = map(np.array, (med, lo, hi))
            ok = np.isfinite(med)
            ax.errorbar(xs[ok], med[ok], yerr=[(med - lo)[ok], (hi - med)[ok]], color=col, ls=ls, lw=1.1, marker=mk,
                        ms=3.8, capsize=2, elinewidth=0.6, label=lab)
            if (~ok).any():
                ax.plot(xs[~ok] * 1.06 ** (j - 2.5), np.full((~ok).sum(), 0.97), ls='none', marker='x', ms=5,
                        color=col, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f'$N={N}$', fontsize=8, color=common.INK)
        ax.set_xlabel(r'$\kappa$')
        common.style_ax(ax)
    axs[0].set_ylabel(r'programs over $X$ to $r\leq10^{-10}$')
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def fig_linear_N(methods, seeds, path):
    """Programs over X to reach config.TOL against N for the data of Bigi and Passacantando, median and
    range over the instances, in the style of fig_stiff_kappa. Legend to the right of the panel."""
    common.plot_style()
    fig, ax = plt.subplots(figsize=(3.6, 1.95))
    xs = np.array(LIN['Ns'], float)
    for j, (key, _, (lab, col, mk, ls)) in enumerate(methods):
        med, lo, hi = [], [], []
        for N in LIN['Ns']:
            hs = [h for h in (load('linear', N, s, key) for s in seeds) if h is not None]
            v = [common.first_hit(h, unit(key), config.TOL) for h in hs]
            if len(hs) and None in v:
                print(f'linear N={N} {key}: {v.count(None)}/{len(hs)} runs miss r<={config.TOL:g}')
            nf = v.count(None)
            v = [x for x in v if x is not None]
            allv = sorted(v) + [np.inf] * nf      # a failed run counts as infinite in the median
            med.append(np.median(allv) if allv else np.nan)
            lo.append(min(v) if v else np.nan)
            hi.append(max(v) if v else np.nan)
        med, lo, hi = map(np.array, (med, lo, hi))
        ok = np.isfinite(med)
        ax.errorbar(xs[ok], med[ok], yerr=[(med - lo)[ok], (hi - med)[ok]], color=col, ls=ls, lw=1.1, marker=mk,
                    ms=3.8, capsize=2, elinewidth=0.6, label=lab)
        if (~ok).any():
            ax.plot(xs[~ok] * 1.06 ** (j - 2.5), np.full((~ok).sum(), 0.97), ls='none', marker='x', ms=5,
                    color=col, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(LIN['Ns'])
    ax.set_xticklabels([str(N) for N in LIN['Ns']])
    ax.minorticks_off()
    ax.set_xlabel(r'$N$')
    ax.set_ylabel(r'programs over $X$ to $r\leq10^{-10}$')
    common.style_ax(ax)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7, handlelength=2.6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def table(game, Ns, rows, tols, seeds, path):
    """For each tolerance and method: number of runs that reach it within the budget, out of all
    runs, with the median number of programs over X of these runs."""
    lines = [r'\begin{tabular}{l' + 'c' * len(Ns) + '}', r'\toprule',
             'method & ' + ' & '.join(f'\\(N={N}\\)' for N in Ns) + r' \\']
    for tol in tols:
        lines += [r'\midrule', r'\multicolumn{' + str(len(Ns) + 1) + r'}{l}{\(r\leq10^{' + str(int(np.log10(tol)))
                  + r'}\)} \\']
        for key, lab in rows:
            cells = []
            for N in Ns:
                hs = [h for h in (load(game, N, s, key) for s in seeds) if h is not None]
                ok = [v for v in (common.first_hit(h, unit(key), tol) for h in hs) if v is not None]
                cells.append(f'\\({len(ok)}/{len(hs)}\\) (\\({int(round(np.median(ok)))}\\))' if ok
                             else f'\\(0/{len(hs)}\\)')
                print(f'{game} tol={tol:.0e} {key:13s} N={N:5d} {cells[-1]}')
            lines.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def plot(seeds, out):
    os.makedirs(out, exist_ok=True)
    lin = OURS_LIN + PROJ
    fig_residuals('linear', LIN['Ns'], lin, os.path.join(out, 'cournot_linear.pdf'))
    table('linear', LIN['Ns'], [(k, t) for k, t, _ in lin], LIN['table_tols'], seeds,
          os.path.join(out, 'cournot_linear_table.tex'))
    fig_stiff_traces(lin, os.path.join(out, 'cournot_stiff_traces.pdf'))
    fig_stiff_kappa(lin, seeds, os.path.join(out, 'cournot_stiff_kappa.pdf'))
    fig_linear_N(lin, seeds, os.path.join(out, 'cournot_linear_N.pdf'))
    if load('nonlinear', NL['Ns'][0], config.SEEDS[0], OURS_NL[0][0]) is not None:
        nl = OURS_NL + RELAX + PROJ
        fig_residuals('nonlinear', NL['Ns'], nl, os.path.join(out, 'cournot_all.pdf'))
        rows = [(k, t) for k, t, _ in OURS_NL] + BRF_ALT + [(k, t) for k, t, _ in RELAX + PROJ]
        table('nonlinear', NL['Ns'], rows, NL['table_tols'], seeds, os.path.join(out, 'cournot_table.tex'))


def jobs(games, seeds):
    """All runs of the given games, largest N first so that the longest runs start early."""
    js = []
    if 'nonlinear' in games:
        js += [('nonlinear', None, N, s, key) for N in sorted(NL['Ns'], reverse=True) for s in seeds
               for key in NL['methods']]
    if 'linear' in games:
        js += [('linear', None, N, s, key) for N in sorted(LIN['Ns'], reverse=True) for s in seeds
               for key in LIN['methods']]
    if 'stiff' in games:
        js += [('stiff', k, N, s, key) for N in sorted(ST['Ns'], reverse=True) for k in ST['kappas'] for s in seeds
               for key in ST['methods']]
    return js


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'plot'])
    ap.add_argument('--seeds', type=int, default=len(config.SEEDS), help='number of instances')
    ap.add_argument('--games', nargs='+', default=['linear', 'stiff'], choices=['linear', 'stiff', 'nonlinear'])
    ap.add_argument('--out', default=common.figure_dir(EXP))
    a = ap.parse_args()
    seeds = config.SEEDS[:a.seeds]
    if a.action == 'run':
        common.run_jobs(task, jobs(a.games, seeds), config.WORKERS)
    else:
        plot(seeds, a.out)
