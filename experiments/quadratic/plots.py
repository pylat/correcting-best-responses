"""
Plots of the quadratic games: the cost to reach the tolerance against kappa and against m, and the
natural residual of the first instance against the cost.

main_traces, main_costs, and bilinear_traces write Figures 1, 2, and 3 of the paper.
bilinear_relax, sweeps, and traces write figures that the paper does not show.
"""

import common
from common import style_ax, INK, INK2

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

STYLE = {
    'ours': common.BRF, 'korp': common.BR2, 'korp5': common.FASTBR2, 'relax': common.RELAX,
    'tseng': common.TSENG, 'agraal': common.AGRAAL, 'adafrb': common.ADAFRB,
    # linesearch variants: same color and marker as the constant-stepsize method, dotted, hollow
    'ours_ls': ('BRF (linesearch)', common.BRF[1], common.BRF[2], ':'),
    'korp_ls': (r'BR$^2$ (linesearch)', common.BR2[1], common.BR2[2], ':'),
}
HOLLOW = ['ours_ls', 'korp_ls']


def name(kappa, m, seed, key, n_singular=2):
    tag = '' if n_singular == 2 else f'_ns{n_singular}'
    return f'k{kappa:.0e}_m{m}{tag}_s{seed}_{key}'


def stats(experiment, grid, key, tol, seeds):
    """Median (a failed run counting as infinite), range over the successful seeds, and number of
    failures over the seeds of the cost (programs over X) to reach tol."""
    med, lo, hi, fails = [], [], [], []
    for kappa, m in grid:
        vals, nf = [], 0
        for s in seeds:
            h = common.load(common.result_path(experiment, name(kappa, m, s, key)))
            if h is None:
                continue
            v = common.first_hit(h, 'qp', tol)
            nf += v is None
            if v is not None:
                vals.append(v)
        allv = sorted(vals) + [np.inf] * nf
        med.append(np.median(allv) if allv else np.nan)
        lo.append(min(vals) if vals else np.nan)
        hi.append(max(vals) if vals else np.nan)
        fails.append(nf)
    return np.array(med), np.array(lo), np.array(hi), fails


def sweeps(experiment, keys, Q, tol, seeds, path):
    """Cost to reach tol against kappa (m = m0) and against m (kappa = kappa_m)."""
    common.plot_style()
    kappas, ms = np.array(Q['kappas']), [Q['m0']] + Q['ms']
    grids = [([(k, Q['m0']) for k in kappas], kappas), ([(Q['kappa_m'], m) for m in ms], np.array(ms))]
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 1.85), sharey=True)
    crosses = False
    for key in keys:
        lab, col, mk, ls = STYLE[key]
        for ax, (grid, xs) in zip(axs, grids):
            med, lo, hi, fails = stats(experiment, grid, key, tol, seeds)
            ok = np.isfinite(med)
            ax.errorbar(xs[ok], med[ok], yerr=[(med - lo)[ok], (hi - med)[ok]], color=col, ls=ls, lw=1.1,
                        marker=mk, ms=3.8, mfc='white' if key in HOLLOW else col, capsize=2, elinewidth=0.6,
                        label=lab)
            if (~ok).any():      # median infinite: the method fails on at least half of the instances
                ax.plot(xs[~ok], np.full((~ok).sum(), 0.97), ls='none', marker='x', ms=5, mew=1.0, color=col,
                        transform=ax.get_xaxis_transform(), clip_on=False)
                crosses = True
            for x, nf in zip(xs, fails):
                if nf:
                    print(f'{path}: {key} fails on {nf} instances at {x:g}')
    axs[0].set_xscale('log')
    axs[0].set_xlabel(rf'$\kappa$  ($m={Q["m0"]}$)')
    axs[1].set_xscale('log')
    axs[1].set_xticks(ms)
    axs[1].set_xticklabels([str(m) for m in ms])
    axs[1].minorticks_off()
    axs[1].set_xlabel(rf'$m$  ($\kappa=10^{{{int(np.log10(Q["kappa_m"]))}}}$)')
    axs[0].set_yscale('log')
    axs[0].set_ylabel(rf'programs over $X$ to $r\leq10^{{{int(np.log10(tol))}}}$')
    for ax in axs:
        style_ax(ax)
    hdl, lab = axs[0].get_legend_handles_labels()
    if crosses:
        hdl += [Line2D([], [], color='0.3', ls='none', marker='x', ms=5)]
        lab += ['fails on at least half of the instances']
    fig.legend(hdl, lab, loc='upper center', ncol=4 if crosses else len(hdl),
               bbox_to_anchor=(0.5, 1.12 if crosses else 1.08), fontsize=7,
               handlelength=2.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def traces(experiment, keys, Q, tol, xmax, path):
    """Natural residual against programs over X for the first instance, one panel per kappa (m = m0).
    Each run is cut once it reaches tol; xmax gives the x-limit of each panel."""
    common.plot_style()
    kappas = Q['kappas']
    fig, axs = plt.subplots(1, len(kappas), figsize=(6.0, 1.75), sharey=True)
    for ax, kappa, xm in zip(axs, kappas, xmax):
        for key in keys:
            lab, col, mk, ls = STYLE[key]
            h = common.load(common.result_path(experiment, name(kappa, Q['m0'], Q['trace_seed'], key)))
            if h is None:
                continue
            x = np.array([r['qp'] for r in h['hist']], float)
            y = np.array([r['res'] for r in h['hist']], float)
            ok = np.isfinite(y)
            x, y = x[ok], y[ok]
            if np.any(y <= tol):
                k = int(np.argmax(y <= tol)) + 1
                x, y = x[:k], y[:k]
            nvis = int(np.sum(x <= xm))          # markers spread over the visible part
            ax.semilogy(x, y, color=col, ls=ls, lw=1.1, marker=mk, ms=3.2,
                        mfc='white' if key in HOLLOW else col, markevery=max(1, nvis // 6), label=lab)
        ax.axhline(tol, color=INK2, lw=0.5, ls=':')
        ax.set_xlim(-0.03 * xm, xm)              # small margin so curves near 0 stay visible
        ax.set_ylim(bottom=tol / 10)
        ax.set_title(rf'$\kappa=10^{{{int(np.log10(kappa))}}}$', fontsize=8, color=INK)
        ax.set_xlabel('programs over $X$')
        style_ax(ax)
    axs[0].set_ylabel('natural residual')
    fig.tight_layout()                          # the legend is on the sweep figure above
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------- figures of the paper (Figures 1, 2, 3)
def _trace(ax, h, key, tol, xm):
    lab, col, mk, ls = STYLE[key]
    x = np.array([r['qp'] for r in h['hist']], float)
    y = np.array([r['res'] for r in h['hist']], float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if np.any(y <= tol):
        k = int(np.argmax(y <= tol)) + 1
        x, y = x[:k], y[:k]
    nvis = max(1, int(np.sum(x <= xm)))
    ax.semilogy(x, y, color=col, ls=ls, lw=1.1, marker=mk, ms=3.0, mfc=col,
                markevery=max(1, nvis // 6), label=lab)


def _finish(ax, tol, xm, title=None, xlabel=True):
    ax.axhline(tol, color=INK2, lw=0.5, ls=':')
    ax.set_xlim(-0.03 * xm, xm)        # small margin so curves near 0 stay visible
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_ylim(tol / 10, 1e3)
    if xlabel:
        ax.set_xlabel('programs over $X$', labelpad=1)
    if title:
        ax.set_title(title, fontsize=8, color=INK, pad=3)
    style_ax(ax)


def _legend(fig, ax, y=1.0):
    hdl, lab = ax.get_legend_handles_labels()
    fig.legend(hdl, lab, loc='upper center', ncol=len(hdl), bbox_to_anchor=(0.5, y), fontsize=7,
               handlelength=2.4, columnspacing=1.0)


def main_traces(games, keys, Q, tol, path):
    """Figure 1: natural residual against programs over X for the first instance, one panel per kappa
    (m = m0), one row per game. games is a list of (experiment, x-limits of the panels). The rows share
    the panel titles (top row) and the x-axis label (bottom row)."""
    common.plot_style()
    kappas = Q['kappas']
    fig, axs = plt.subplots(len(games), len(kappas), figsize=(6.0, 3.5), squeeze=False)
    for i, (row, (experiment, xmax)) in enumerate(zip(axs, games)):
        for ax, kappa, xm in zip(row, kappas, xmax):
            for key in keys:
                h = common.load(common.result_path(experiment, name(kappa, Q['m0'], Q['trace_seed'], key)))
                if h is not None:
                    _trace(ax, h, key, tol, xm)
            _finish(ax, tol, xm, rf'$\kappa=10^{{{int(np.log10(kappa))}}}$' if i == 0 else None,
                    xlabel=(i == len(games) - 1))
        for ax in row[1:]:
            ax.tick_params(labelleft=False)
        row[0].set_ylabel('natural residual')
    _legend(fig, axs[0, 0])
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.09, hspace=0.22, wspace=0.22)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main_costs(experiments, keys, Q, tol, seeds, path):
    """Figure 2: programs over X to reach tol against kappa (m = m0) and against m (kappa = kappa_m),
    one row per game. Median over the instances, a failed run counting as infinite, and range over the
    instances that reach tol; a cross marks an infinite median. The rows share the x-axis, so only the
    bottom row carries its labels."""
    common.plot_style()
    kappas, ms = np.array(Q['kappas']), [Q['m0']] + Q['ms']
    grids = [([(k, Q['m0']) for k in kappas], kappas), ([(Q['kappa_m'], m) for m in ms], np.array(ms))]
    fig, axs = plt.subplots(len(experiments), 2, figsize=(6.0, 3.3), sharex='col', sharey='row', squeeze=False)
    crosses = False
    for row, experiment in enumerate(experiments):
        for key in keys:
            lab, col, mk, ls = STYLE[key]
            for ax, (grid, xs) in zip(axs[row], grids):
                med, lo, hi, fails = stats(experiment, grid, key, tol, seeds)
                if np.all(np.isnan(med)):
                    continue      # not run on this game
                ok = np.isfinite(med)
                ax.errorbar(xs[ok], med[ok], yerr=[(med - lo)[ok], (hi - med)[ok]], color=col, ls=ls,
                            lw=1.1, marker=mk, ms=3.6, mfc=col, capsize=2, elinewidth=0.6, label=lab)
                if (~ok).any():   # median infinite: the method fails on at least half of the instances
                    ax.plot(xs[~ok], np.full((~ok).sum(), 0.97), ls='none', marker='x', ms=5, mew=1.0,
                            color=col, transform=ax.get_xaxis_transform(), clip_on=False)
                    crosses = True
                for x, nf in zip(xs, fails):
                    if nf:
                        print(f'{experiment}: {key} fails on {nf} instances at {x:g}')
        axs[row, 0].set_ylabel('programs over $X$\n' + rf'to $r\leq10^{{{int(np.log10(tol))}}}$')
        for ax in axs[row]:
            ax.set_xscale('log')
            ax.set_yscale('log')
            style_ax(ax)
        axs[row, 1].set_xticks(ms)
        axs[row, 1].set_xticklabels([str(m) for m in ms])
        axs[row, 1].minorticks_off()
    axs[-1, 0].set_xlabel(rf'$\kappa$  ($m={Q["m0"]}$)', labelpad=1)
    axs[-1, 1].set_xlabel(rf'$m$  ($\kappa=10^{{{int(np.log10(Q["kappa_m"]))}}}$)', labelpad=1)
    hdl, lab = axs[0, 0].get_legend_handles_labels()
    if crosses:
        hdl += [Line2D([], [], color='0.3', ls='none', marker='x', ms=5)]
        lab += ['fails on at least half of the instances']
    fig.legend(hdl, lab, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7,
               handlelength=2.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.86, bottom=0.09, hspace=0.12, wspace=0.08)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def bilinear_traces(experiment, keys, B, seed, tol, path):
    """Figure 3: natural residual against programs over X for one bilinear game, on two ranges of the cost."""
    common.plot_style()
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.6))
    for ax, xm in zip(axs, B['trace_xmax']):
        for key in keys:
            h = common.load(common.result_path(experiment, name(B['kappa'], B['m'], seed, key, B['n_singular'])))
            if h is not None:
                _trace(ax, h, key, tol, xm)
        _finish(ax, tol, xm)
    axs[1].tick_params(labelleft=False)
    axs[0].set_ylabel('natural residual')
    _legend(fig, axs[0])
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.15, wspace=0.08)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def bilinear_relax(experiment, B, seed, path):
    """Not in the paper: natural residual and V_gamma(x^k), and the accepted step t_k, along the
    relaxation method on one bilinear game."""
    common.plot_style()
    h = common.load(common.result_path(experiment, name(B['kappa'], B['m'], seed, 'relax', B['n_singular'])))
    if h is None:
        return
    hist, iters = h['hist'], B['relax_iters']
    k = np.arange(len(hist))[:iters]
    V = np.array([r.get('V', np.nan) for r in hist], float)[:iters]
    t = np.array([r.get('t', np.nan) for r in hist], float)[:iters]
    r = np.array([r['res'] for r in hist], float)[:iters]
    col = STYLE['relax'][1]
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 1.75))
    axs[0].semilogy(k, r, color=col, lw=1.1, label='natural residual')
    axs[0].semilogy(k, V, color=INK2, lw=1.1, ls='--', label=r'$V_\gamma(x^k)$')
    axs[0].legend(fontsize=7)
    axs[1].semilogy(k[1:], t[1:], color=col, lw=0, marker='.', ms=3)
    axs[1].set_ylabel(r'accepted step $t_k$')
    for ax in axs:
        ax.set_xlabel('iteration $k$')
        style_ax(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def summary(experiment, keys, B, seeds, tol):
    """Per method, the number of bilinear games that reach tol and the programs over X they need."""
    for key in keys:
        costs, ends = [], []
        for s in seeds:
            h = common.load(common.result_path(experiment, name(B['kappa'], B['m'], s, key, B['n_singular'])))
            if h is None:
                continue
            hit = common.first_hit(h, 'qp', tol)
            if hit is None:
                ends.append(h['hist'][-1]['res'])
            else:
                costs.append(hit)
        msg = f'{STYLE[key][0]:12s} reach {len(costs)}/{len(costs) + len(ends)}'
        if costs:
            msg += f'  programs median {np.median(costs):.0f} range [{min(costs)}, {max(costs)}]'
        if ends:
            msg += f'  final r of failed runs [{min(ends):.1e}, {max(ends):.1e}]'
        print(msg)
