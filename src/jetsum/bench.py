"""Benchmarks: ESAM plans against brute force and against the textbook tree."""
from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .bank import MaskBank
from .frb import DMPlan, frb_preset
from .gpu import cp, require_cupy
from .narrowband import NarrowbandConfig, NarrowbandSearch, narrowband_preset
from .plan import RAW, plan_masks


@dataclass
class Case:
    """A benchmark problem.

    Args:
        title (str): Description for tables.
        bank (callable): Builds the mask bank.
        n_shift (int): Samples along the shift axis.
        output (str): 'plane' or 'max'.
        widths (tuple of int): Boxcar widths, for 'max'.
    """
    title: str
    bank: Callable[[], MaskBank]
    n_shift: int
    output: str = 'max'
    widths: tuple[int, ...] = (1,)


def _frb(n_dm: int | None = None, **kw) -> MaskBank:
    bank = DMPlan(frb_preset(**kw)).stages[0].bank
    return bank if n_dm is None else bank.subset(np.arange(min(n_dm, bank.n_mask)))


# ESAM(1, 1) of the paper: 1000 trials spaced by one sample of delay, over the band of its Table 1
_PAPER = dict(band='askap_low', max_delay=0.9995, method='delay', delay_step=1.0, quantise='all', downsample=False)
_BL = dict(tsamp=18.253611, foff=-2.7939677, n_time=16)

CASES: dict[str, Case] = {
    'frb_paper': Case('FRB, ESAM(1,1) of the paper, 256 chan', lambda: _frb(**_PAPER), 2**16),
    'frb_paper_plane': Case('FRB, as above, full DM-time plane', lambda: _frb(**_PAPER), 2**16, 'plane'),
    'frb_boxcar': Case('FRB, as above, 6 boxcar widths', lambda: _frb(**_PAPER), 2**16, widths=(1, 2, 4, 8, 16, 32)),
    'frb_chime': Case('FRB, 400-800 MHz, 1024 chan', lambda: _frb(band='chime', dm_max=100.0, downsample=False), 2**16),
    'drift_linear': Case('Drift, 16 int., unsmeared',
                         lambda: NarrowbandSearch(narrowband_preset('unsmeared', max_drift=4.0, **_BL)).bank, 2**20),
    'drift_smeared': Case('Drift, 16 int., smeared, thinned',
                          lambda: NarrowbandSearch(narrowband_preset('smeared', max_drift=4.0, **_BL)).bank, 2**20),
    'drift_128': Case('Drift, 128 int., unsmeared', lambda: NarrowbandSearch(
        NarrowbandConfig(n_time=128, tsamp=2.0, foff=-2.7939677, max_drift=8.0, smearing=False)).bank, 2**20),
    'drift_accel': Case('Drift and acceleration, 128 int.', lambda: NarrowbandSearch(
        NarrowbandConfig(n_time=128, tsamp=2.0, foff=-2.7939677, max_drift=1.0, max_accel=2e-3, step=1.0,
                         threshold=0.9)).bank, 2**19),
}


def time_plan(plan, x: cp.ndarray, n_repeat: int = 7) -> float:
    """Fastest of several executions, s, waiting for the GPU to finish each time."""
    out = plan._empty_output() if plan.output == 'plane' else None
    best = np.inf
    for i in range(n_repeat + 1):
        cp.cuda.Device().synchronize()
        tic = time.perf_counter()
        plan(x, out=out) if out is not None else plan(x)
        cp.cuda.Device().synchronize()
        if i:                                            # the first run compiles and allocates
            best = min(best, time.perf_counter() - tic)
    return best


def run_case(name: str, flags: str = 'measure', dtype: str = 'float32') -> dict:
    """Time one case with the planner's steps, the textbook tree, and brute force.

    Returns:
        dict: Problem size, operation counts, and for each method its time in s and steps.
    """
    require_cupy('run_case')
    case = CASES[name]
    bank = case.bank()
    x = cp.random.default_rng(1).standard_normal((bank.n_row, case.n_shift), dtype=cp.float32)
    x = (x * 16 + 96).astype(dtype) if dtype != 'float32' else x
    kw = dict(output=case.output, widths=case.widths, dtype=dtype)
    result = {'case': name, 'title': case.title, 'n_mask': bank.n_mask, 'n_slice': bank.n_slice,
              'n_shift': case.n_shift, 'output': case.output, 'n_width': len(case.widths), 'dtype': dtype, 'methods': {}}
    tic = time.perf_counter()
    plan = plan_masks(bank, case.n_shift, flags=flags, **kw)
    result['plan_s'] = time.perf_counter() - tic
    tree = plan.tree
    result.update(ops=tree.op_count(), brute_ops=tree.brute_force_op_count())
    # The other methods get tuned tiles as well, so that the comparison shows the choice of steps
    chains = {'planned': None, 'textbook': [RAW, *range(max(tree.depth, 1)), tree.out_level], 'brute': [RAW, tree.out_level]}
    for method, steps in chains.items():
        if steps is not None:
            plan = plan_masks(bank, case.n_shift, steps=steps, **kw)
        t = time_plan(plan, x)
        result['methods'][method] = {
            'time_s': t, 'steps': [int(s) for s in plan.steps], 'workspace_mib': plan.workspace_bytes / 2**20,
            'tile': plan.tile, 'gsamp_per_s': bank.n_mask * case.n_shift / t / 1e9,
            'variants': [plan.tunings[e].variant for e in plan._pairs()]}
        plan.destroy()
        cp.get_default_memory_pool().free_all_blocks()
    return result


def environment() -> dict:
    """Hardware and software that the timings refer to."""
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.device.get_device_id())
    return {'gpu': props['name'].decode(), 'driver': cp.cuda.runtime.driverGetVersion(),
            'cuda': cp.cuda.runtime.runtimeGetVersion(), 'cupy': cp.__version__, 'python': platform.python_version()}


def format_results(results: list[dict]) -> str:
    """Table of benchmark results."""
    lines = [f"{'case':<16} {'masks':>6} {'slices':>6} {'samples':>8} {'op ratio':>8} | {'planned':>9} {'textbook':>9} "
             f"{'brute':>9} | {'vs brute':>8} {'vs textb.':>9}  steps"]
    for r in results:
        t = {k: m['time_s'] * 1e3 for k, m in r['methods'].items()}
        lines.append(f"{r['case']:<16} {r['n_mask']:>6} {r['n_slice']:>6} {r['n_shift']:>8} {r['brute_ops'] / r['ops']:>8.1f} | "
                     f"{t['planned']:>6.2f} ms {t['textbook']:>6.2f} ms {t['brute']:>6.1f} ms | "
                     f"{t['brute'] / t['planned']:>7.1f}x {t['textbook'] / t['planned']:>8.1f}x  {r['methods']['planned']['steps']}")
    return "\n".join(lines)


def save_results(results: list[dict], path) -> None:
    """Write results and a description of the machine to a JSON file."""
    with open(path, 'w') as fh:
        json.dump({'environment': environment(), 'results': results}, fh, indent=1)
