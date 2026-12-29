"""
Inner stopping criteria (not in the paper). BRF with absolute inner tolerances
tol_k against its inexact version with the relative criterion, both with the barrier Newton solver
of src/gnep/inexact/game.py.

    python runme.py run [--seeds 2]     runs in results/
    python runme.py plot                inexact.pdf, inexact_table.tex

The figures are written to this folder.
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import common
import config

import numpy as np
import matplotlib.pyplot as plt

from gnep.inexact.game import QCGame
from gnep.inexact.methods import alg1, alg2

EXP = 'inexact'
S = config.INEXACT

VARIANTS = {   # key: run, figure label, table label, color, linestyle
    'alg2':    (lambda P, tol: alg2(P, np.zeros(P.n), tol=tol),
                'inexact BRF', 'inexact BRF', '#2a78d6', '-'),
    'fix1e-2': (lambda P, tol: alg1(P, np.zeros(P.n), lambda k: 1e-2, tol=tol),
                r'BRF, $\mathrm{tol}_k=10^{-2}$', r'BRF, $\mathrm{tol}_k=10^{-2}$', '#c9a227', ':'),
    'fix1e-4': (lambda P, tol: alg1(P, np.zeros(P.n), lambda k: 1e-4, tol=tol),
                r'BRF, $\mathrm{tol}_k=10^{-4}$', r'BRF, $\mathrm{tol}_k=10^{-4}$', '#eb6834', ':'),
    'fix1e-6': (lambda P, tol: alg1(P, np.zeros(P.n), lambda k: 1e-6, tol=tol),
                r'BRF, $\mathrm{tol}_k=10^{-6}$', r'BRF, $\mathrm{tol}_k=10^{-6}$', '#b0302a', ':'),
    'sum1':    (lambda P, tol: alg1(P, np.zeros(P.n), lambda k: 1.0 / (k + 1) ** 2, tol=tol),
                r'BRF, $\mathrm{tol}_k=(k+1)^{-2}$', r'BRF, $\mathrm{tol}_k=(k+1)^{-2}$', '#1baf7a', '--'),
    'sum1e-2': (lambda P, tol: alg1(P, np.zeros(P.n), lambda k: 1e-2 / (k + 1) ** 2, tol=tol),
                r'BRF, $\mathrm{tol}_k=10^{-2}(k+1)^{-2}$', r'BRF, $\mathrm{tol}_k=10^{-2}(k+1)^{-2}$',
                '#6250d6', '--'),
}


def task(job):
    seed, key = job
    path = common.result_path(EXP, f's{seed}_{key}')
    if os.path.exists(path):
        return None
    warnings.simplefilter('ignore')
    P = QCGame(seed=seed)
    _, hist = VARIANTS[key][0](P, S['tol'])
    common.save(path, hist, proj_failures=P.proj_failures, seed=seed, method=key, tol=S['tol'])
    return f"outer {len(hist)} newton {hist[-1]['newton']} res {hist[-1]['res']:.1e} {hist[-1].get('stop', '')}"


def hit(h):
    for k, r in enumerate(h['hist']):
        if r['res'] <= S['report_tol']:
            return r['newton'], r['F'], k + 1
    return None


def table(seeds, path):
    rows = []
    for key in S['variants']:
        tlab = VARIANTS[key][2]
        hits = [hit(h) for h in (common.load(common.result_path(EXP, f's{s}_{key}')) for s in seeds) if h is not None]
        ok = [h for h in hits if h is not None]
        nf = len(hits) - len(ok)

        def cell(v):
            if not v:
                return rf'fail\,{{\scriptsize({nf}/{len(hits)})}}'
            return rf'{np.median(v):.0f}\,{{\scriptsize[{min(v)}, {max(v)}]}}'
        fail = rf'\,{{\scriptsize({nf} fail)}}' if 0 < nf < len(hits) else ''
        rows.append(f'{tlab} & {cell([h[1] for h in ok])}{fail} & {cell([h[0] for h in ok])} & {cell([h[2] for h in ok])} \\\\')
        print(f'{key:8s} newton {cell([h[0] for h in ok])}  F {cell([h[1] for h in ok])}  outer {cell([h[2] for h in ok])}  fails {nf}/{len(hits)}')
    with open(path, 'w') as fh:
        fh.write('\\begin{tabular}{lrrr}\n\\toprule\n')
        fh.write('method & evaluations of $F$ & Newton steps & outer iterations \\\\\n\\midrule\n')
        fh.write('\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')


def figure(seed, path):
    common.plot_style()
    tol = S['report_tol']
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.3), sharey=True)
    ends = [[], [], []]
    for key in S['variants']:
        _, lab, _, col, ls = VARIANTS[key]
        h = common.load(common.result_path(EXP, f's{seed}_{key}'))['hist']
        res = np.array([r['res'] for r in h])
        xs = [np.array([r['F'] for r in h]), np.array([r['newton'] for r in h]), np.arange(1, len(h) + 1)]
        for ax, x, e in zip(axs, xs, ends):
            ax.semilogy(x, res, color=col, ls=ls, lw=1.1, label=lab)
            if np.any(res <= tol):
                e.append(x[np.argmax(res <= tol)])
    for ax, e in zip(axs, ends):      # linear x-axis limited to the runs that reach tol
        if e:
            ax.set_xlim(0, 1.15 * max(e))
        ax.axhline(tol, color=common.INK2, lw=0.5, ls=':')
        common.style_ax(ax)
    axs[0].set_xlabel(r'total evaluations of $F$')
    axs[1].set_xlabel('total Newton steps')
    axs[2].set_xlabel('outer iterations')
    axs[0].set_ylabel('natural residual')
    hdl, lab = axs[0].get_legend_handles_labels()
    fig.legend(hdl, lab, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize=7,
               handlelength=2.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'plot'])
    ap.add_argument('--seeds', type=int, default=len(config.SEEDS), help='number of instances')
    ap.add_argument('--out', default=common.figure_dir(EXP))
    a = ap.parse_args()
    seeds = config.SEEDS[:a.seeds]
    if a.action == 'run':
        common.run_jobs(task, [(s, k) for s in seeds for k in S['variants']], config.WORKERS)
    else:
        os.makedirs(a.out, exist_ok=True)
        table(seeds, os.path.join(a.out, 'inexact_table.tex'))
        figure(S['trace_seed'], os.path.join(a.out, 'inexact.pdf'))
