"""
Figure 6 (arXiv version): BRF, BR^2, and FastBR^2 against Tseng's method applied to the KKT reformulation (lifted Tseng) on
the quadratic games with a planted v-GNE (src/gnep/quadratic/planted.py).

Test A: Gaussian rows, s active constraints out of m. Test B: s_b active rows g + delta xi_j, nearly
parallel for small delta. Timed runs: each worker is pinned to its own performance core and runs
single-threaded, and the time spent evaluating the natural residual is excluded (src/gnep/timing.py).
Run nothing else on the machine meanwhile.

    python runme.py run [--seeds 2]     runs in results/
    python runme.py plot                lq_planted.pdf (Figure 6), lq_planted_table.tex (not in the paper)

The figures are written to this folder.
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
from matplotlib.lines import Line2D

from gnep.timing import instrument
from gnep.quadratic.planted import planted

EXP = 'planted'
S = config.LIFTED
KEYS = [('ours', 'qp'), ('korp', 'qp'), ('korp5', 'qp'), ('tseng_l', 'G')]          # method key, cost field
LABEL = {'ours': 'BRF', 'korp': r'BR$^2$', 'korp5': r'FastBR$^2$', 'tseng_l': 'Tseng (lifted)'}
TEX = {'ours': 'BRF', 'korp': r'BR\(^2\)', 'korp5': r'FastBR\(^2\)', 'tseng_l': 'lifted Tseng'}


def tag(test, v):
    return f'A_s{v}' if test == 'A' else f'B_d{v:g}'


def path(test, v, seed, key):
    return common.result_path(EXP, f'{tag(test, v)}_s{seed}_{key}')


# --------------------------------------------------------------------------------------- runs
def task(job):
    test, v, seed, key = job
    out = path(test, v, seed, key)
    if os.path.exists(out):
        return None
    P = planted(S['m'], v, seed, kappa=S['kappa']) if test == 'A' else \
        planted(S['m'], S['s_b'], seed, rows='correlated', delta=v, kappa=S['kappa'])
    instrument(P)
    budget = S['budget_lifted'] if key == 'tseng_l' else S['budget_ours']
    fn, kw = runners.QUADRATIC[key]
    x, hist = fn(P, np.zeros(P.n), tol=config.TOL, max_iter=budget, **kw)
    common.save(out, hist, test=test, value=v, seed=seed, method=key, m=S['m'], kappa=S['kappa'],
                s=v if test == 'A' else S['s_b'], sv_active=P.sv_active, L=P.L, LF=P.LF,
                err=float(np.linalg.norm(x - P.x_star)), budget=budget, tol=config.TOL, cpu=os.sched_getaffinity(0))
    return f"res {np.nanmin([r['res'] for r in hist]):.1e} time {hist[-1]['time']:.1f}s"


# --------------------------------------------------------------------------------------- plots
def runs(test, v, key, seeds):
    return [h for h in (common.load(path(test, v, s, key)) for s in seeds) if h is not None]


def stats(test, vals, key, field, seeds):
    """Median over all instances, a failed run counting as +inf, and range over those that reach TOL."""
    med, lo, hi = [], [], []
    for v in vals:
        x = [common.first_hit(h, field, config.TOL) for h in runs(test, v, key, seeds)]
        ok = [a for a in x if a is not None]
        allv = sorted(ok) + [np.inf] * (len(x) - len(ok))
        med.append(np.median(allv) if allv else np.nan)
        lo.append(min(ok) if ok else np.nan)
        hi.append(max(ok) if ok else np.nan)
    return np.array(med), np.array(lo), np.array(hi)


def figure(seeds, out):
    """Left: test A against s. Right: test B against delta, decreasing to the right. Top: cost to
    reach TOL. Bottom: time. A cross marks a setting where at least half of the instances fail."""
    common.plot_style()
    style = {'ours': common.BRF, 'korp': common.BR2, 'korp5': common.FASTBR2,
             'tseng_l': (None,) + tuple(common.TSENG[1:3]) + ('--',)}
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.4), sharex='col', sharey='row')
    panels = [('A', S['s_values']), ('B', S['deltas'])]
    for col, (test, vals) in enumerate(panels):
        xs = np.array(vals, float)
        for row, which in enumerate(('cost', 'time')):
            ax = axs[row, col]
            for key, field in KEYS:
                _, c, mk, ls = style[key]
                med, lo, hi = stats(test, vals, key, field if which == 'cost' else 'time', seeds)
                fin = np.isfinite(med)
                ax.errorbar(xs[fin], med[fin], yerr=[(med - lo)[fin], (hi - med)[fin]], color=c, ls=ls, lw=1.1,
                            marker=mk, ms=3.8, mfc='white' if key == 'tseng_l' else c, capsize=2, elinewidth=0.6,
                            label=LABEL[key])
                if (~fin).any():
                    ax.plot(xs[~fin], np.full((~fin).sum(), 0.97), ls='none', marker='x', ms=5, mew=1.0, color=c,
                            transform=ax.get_xaxis_transform(), clip_on=False)
            ax.set_yscale('log')
            if test == 'B':
                ax.set_xscale('log')
                if row == 0:
                    ax.invert_xaxis()
            common.style_ax(ax)
    axs[0, 0].set_ylabel('programs over $X$ (our methods)\nor evaluations of $\\mathcal{G}$')
    axs[1, 0].set_ylabel('time (s)')
    axs[1, 0].set_xlabel('active constraints $s$')
    axs[1, 0].set_xticks(S['s_values'])
    axs[1, 1].set_xlabel(rf'$\delta$  ($s={S["s_b"]}$)')
    hdl, lab = axs[0, 0].get_legend_handles_labels()
    hdl += [Line2D([], [], color='0.3', ls='none', marker='x', ms=5)]
    lab += ['fails on at least half of the instances']
    fig.legend(hdl, lab, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.01), fontsize=7, handlelength=2.6,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def table(seeds, out):
    """Mean smallest singular value of the active rows, and instances that reach TOL, with the median
    over these of the cost and the time."""
    fmt_t = lambda t: f'{t:.2g}' if t < 10 else f'{t:.0f}'
    lines = [r'\begin{tabular}{lr' + 'c' * len(KEYS) + '}', r'\toprule',
             r'setting & \(\sigma_{\protect\min}\) & ' + ' & '.join(TEX[k] for k, _ in KEYS) + r' \\']
    for test, vals in (('A', S['s_values']), ('B', S['deltas'])):
        lines.append(r'\midrule')
        for v in vals:
            cells, sig = [], []
            for key, field in KEYS:
                hs = runs(test, v, key, seeds)
                sig += [h['sv_active'][0] for h in hs]
                ok = [(common.first_hit(h, field, config.TOL), common.first_hit(h, 'time', config.TOL)) for h in hs]
                ok = [a for a in ok if a[0] is not None]
                if ok:
                    c, t = np.median([a[0] for a in ok]), np.median([a[1] for a in ok])
                    cells.append(f'\\({len(ok)}/{len(hs)}\\) (\\({int(round(c))}\\), \\({fmt_t(t)}\\,\\)s)')
                else:
                    cells.append(f'\\(0/{len(hs)}\\)')
            name = f'\\(s={v}\\)' if test == 'A' else f'\\(\\delta={v:g}\\)'
            lines.append(f'{name} & \\({np.mean(sig):.2g}\\) & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'plot'])
    ap.add_argument('--seeds', type=int, default=len(config.SEEDS), help='number of instances')
    ap.add_argument('--out', default=common.figure_dir(EXP))
    a = ap.parse_args()
    seeds = config.SEEDS[:a.seeds]
    if a.action == 'run':     # test B first: its lifted runs are the longest
        js = [('B', v, s, key) for v in S['deltas'] for s in seeds for key, _ in KEYS[::-1]]
        js += [('A', v, s, key) for v in S['s_values'] for s in seeds for key, _ in KEYS[::-1]]
        common.run_jobs(task, js, config.WORKERS, pin=True)
    else:
        os.makedirs(a.out, exist_ok=True)
        figure(seeds, os.path.join(a.out, 'lq_planted.pdf'))
        table(seeds, os.path.join(a.out, 'lq_planted_table.tex'))
