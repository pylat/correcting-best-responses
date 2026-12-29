"""
Shared helpers of the experiment scripts: paths, the parallel runner, result files, and the plot style.

Every result file is a pickle with the per-iteration history 'hist' of the run (cumulative counts,
natural residual 'res', and method-specific fields) and the settings that produced it.
"""

import os
import pickle
import time
from multiprocessing import Pool

from gnep.timing import single_thread_env, pin_to_pcore, PCORES

single_thread_env()     # before numpy is imported: single-threaded linear algebra in every run

EXPERIMENTS = os.path.dirname(os.path.abspath(__file__))


def results_dir(experiment):
    """Folder of the runs of an experiment, experiments/<folder>/results/<sub>, where experiment is
    'folder' or 'folder/sub'."""
    folder, _, sub = experiment.partition('/')
    return os.path.join(EXPERIMENTS, folder, 'results', sub)


def figure_dir(experiment):
    """Folder the plots of an experiment are written to: its own folder."""
    return os.path.join(EXPERIMENTS, experiment.partition('/')[0])


def result_path(experiment, name):
    return os.path.join(results_dir(experiment), name + '.pkl')


def save(path, hist, **info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump({'hist': hist, **info}, fh)
    os.replace(tmp, path)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def run_jobs(task, jobs, workers, pin=False):
    """Run task(job) for all jobs on a pool of workers; with pin=True, each worker is pinned to its
    own performance core (timed runs). task returns a short message, or None if the result exists."""
    workers = min(workers, len(PCORES)) if pin else workers
    with Pool(workers, initializer=pin_to_pcore if pin else None) as pool:
        for job, msg in pool.imap_unordered(_call, [(task, j) for j in jobs], chunksize=1):
            print(job, msg or 'cached', flush=True)


def _call(args):
    task, job = args
    t = time.time()
    msg = task(job)
    return job, msg if msg is None else f'{msg} ({time.time() - t:.0f}s)'


def first_hit(h, field, tol, cap=None):
    """Value of field at the first iteration with r <= tol (None if not reached, or if the run
    exceeds cap evaluations of F before)."""
    for r in h['hist']:
        if cap is not None and r['grad'] > cap:
            return None
        if r['res'] <= tol:
            return r[field]
    return None


# ------------------------------------------------------------------------------ plot style
def plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
        'pdf.fonttype': 42,
    })


def style_ax(ax):
    ax.grid(True, which='major', color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

# label, color, marker, linestyle; the same encoding in all figures
BRF = ('BRF', '#2a78d6', 'o', '-')
BR2 = (r'BR$^2$', '#8c564b', 's', '-')
FASTBR2 = (r'FastBR$^2$', '#e34948', 'X', '-')
RELAX = ('relaxation', '#6a3d9a', 'h', (0, (4, 1.5)))
TSENG = ('Tseng', '#1baf7a', '^', '-.')
AGRAAL = ('aGRAAL', '#eda100', 'D', ':')
ADAFRB = (r'adaFRB$_1$', '#e87ba4', 'v', (0, (5, 1, 1, 1)))
