"""
Wall-clock instrumentation for the timing experiments.

instrument(P) adds P.clock(), the time since the last P.reset_counts() minus the time spent in
P.residual, so that the residual (a certificate, not part of any method) is excluded. The history
hooks of the methods record row['time'] = P.clock() when available.

pin_to_pcore() pins the calling worker process to one core in PCORES. The default is the six
performance cores of the Intel Core Ultra 7 155H used for the paper (logical CPUs 0-11 are the six
hyperthreaded P-cores; one logical CPU per physical core is used). Adapt PCORES to the machine.
"""

import os
import time
from multiprocessing import current_process

PCORES = [0, 1, 3, 6, 8, 10]          # one logical CPU on each of the six P-cores


def single_thread_env():
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
              'RAYON_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[v] = '1'


def pin_to_pcore():
    if not hasattr(os, 'sched_setaffinity'):    # Linux only
        return
    ident = current_process()._identity
    i = (ident[0] - 1) if ident else 0
    os.sched_setaffinity(0, {PCORES[i % len(PCORES)]})


def instrument(P):
    residual, reset = P.residual, P.reset_counts

    def timed_residual(*a, **k):
        t = time.perf_counter()
        r = residual(*a, **k)
        P._tres += time.perf_counter() - t
        return r

    def timed_reset():
        reset()
        P._tres = 0.0
        P._t0 = time.perf_counter()

    P.residual, P.reset_counts = timed_residual, timed_reset
    P.clock = lambda: time.perf_counter() - P._t0 - P._tres
    P._tres, P._t0 = 0.0, time.perf_counter()
    return P
