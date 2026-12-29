"""
Quadratic games (Figures 1, 2, and 3): affine and quadratic coupling constraints, and bilinear games.

    python runme.py run [--seeds 2] [--only affine qc bilinear]     runs in results/
    python runme.py plot [--extra]                                  sims_traces.pdf     Figure 1
                                                                    sims_costs.pdf      Figure 2
                                                                    sims_bilinear.pdf   Figure 3

The figures are written to this folder. plot also prints, per method, the number of bilinear
instances that reach the accuracy and the programs over X they need. With --extra, plot also writes
the figures of the single games (lq_*.pdf, qc_*.pdf) and lq_bilinear_relax.pdf (the relaxation method
on the first bilinear game), which the paper does not show, and run also includes the linesearch
variants of BRF and BR^2 on the games with affine constraints.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import common
import config
import plots as qp
import affine
import qc
import bilinear

Q, A, C, B = config.QUADRATIC, config.AFFINE, config.QC, config.BILINEAR
GAMES = {'affine': affine, 'qc': qc, 'bilinear': bilinear}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'plot'])
    ap.add_argument('--seeds', type=int, default=len(config.SEEDS), help='number of instances')
    ap.add_argument('--only', nargs='+', default=list(GAMES), choices=list(GAMES), help='games to run')
    ap.add_argument('--out', default=common.figure_dir('quadratic'))
    ap.add_argument('--extra', action='store_true', help='figures and runs the paper does not show')
    a = ap.parse_args()
    seeds = config.SEEDS[:a.seeds]
    if a.action == 'run':
        for game in a.only:
            mod = GAMES[game]
            js = mod.jobs(seeds, a.extra) if game == 'affine' else mod.jobs(seeds)
            common.run_jobs(mod.task, js, config.WORKERS)
    else:
        os.makedirs(a.out, exist_ok=True)
        qp.main_traces([(affine.EXP, A['trace_xmax']), (qc.EXP, [C['trace_xmax']] * len(Q['kappas']))],
                       A['methods'], Q, config.TOL, os.path.join(a.out, 'sims_traces.pdf'))
        qp.main_costs([affine.EXP, qc.EXP], A['methods'], Q, config.TOL, seeds,
                      os.path.join(a.out, 'sims_costs.pdf'))
        qp.bilinear_traces(bilinear.EXP, B['methods'], B, Q['trace_seed'], config.TOL,
                           os.path.join(a.out, 'sims_bilinear.pdf'))
        qp.summary(bilinear.EXP, B['methods'], B, seeds, config.TOL)
        if a.extra:
            affine.plot_extra(seeds, a.out, extra=True)
            qc.plot_extra(seeds, a.out)
            qp.bilinear_relax(bilinear.EXP, B, Q['trace_seed'], os.path.join(a.out, 'lq_bilinear_relax.pdf'))
