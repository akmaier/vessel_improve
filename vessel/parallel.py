"""Per-image parallel map for the CPU scripts (stats, classic Frangi).

The per-image work of these scripts is independent, so it runs in a process pool over the cores the task may use;
results come back in input order, so every sum, mean and median is the same as in the serial loop. The workers run
at nice +5 so GPU tasks sharing a node keep their cores. VESSEL_PROCS overrides the number of processes.
"""
import multiprocessing as mp
import os


def _init():
    os.nice(5)


def procs():
    return int(os.environ.get("VESSEL_PROCS", 0)) or len(os.sched_getaffinity(0))


def pmap(fn, items):
    """Ordered map of fn over items (fn must be a module-level function); yields results as they become ready."""
    items = list(items)
    n = min(procs(), len(items))
    if n <= 1:
        yield from map(fn, items)
        return
    with mp.get_context("fork").Pool(n, initializer=_init) as pool:
        yield from pool.imap(fn, items)
