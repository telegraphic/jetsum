"""Compare ESAM with hyperseti's own dedoppler kernel on the same drift trials.

Needs an environment that holds hyperseti as well as CuPy:

    PYTHONPATH=src python benchmarks/compare_hyperseti.py [--json FILE]

Both evaluate the full drift-frequency plane, since that is what hyperseti's kernel does. ESAM
is also timed with ``output='max'``, which finds the best trial without writing the plane.
"""
import argparse
import json
import time

import cupy as cp
from astropy import units as u
from hyperseti.dedoppler import dedoppler
from hyperseti.injection import make_background
from hyperseti.kernels.dedoppler import DedopplerMan

import cuesam.hyperseti as adapter
from cuesam import NarrowbandSearch


def fastest(run, n: int = 7) -> float:
    """Shortest of ``n`` runs, s, after one run that is not counted."""
    best = float('inf')
    for i in range(n + 1):
        cp.cuda.Device().synchronize()
        tic = time.perf_counter()
        run()
        cp.cuda.Device().synchronize()
        if i:
            best = min(best, time.perf_counter() - tic)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--json')
    args = ap.parse_args()
    rows = []
    for n_time, tsamp, max_dd in ((16, 18.253611, 4.0), (64, 4.0, 4.0), (128, 2.0, 4.0)):
        # The time resolution sets only the drift rates of the trials, not the work per trial
        d = make_background(n_chan=2**19, n_time=n_time, tsamp=tsamp * u.s, seed=1)
        d.data = cp.asarray(d.data, dtype=cp.float32)
        config = {'dedoppler': {'max_dd': max_dd, 'plan': 'optimal', 'apply_smearing_corr': False}}
        search = NarrowbandSearch(adapter.config_from_hyperseti(d, config))
        man = DedopplerMan()
        row = {'n_time': n_time, 'n_trial': search.bank.n_mask, 'n_chan': 2**19}
        row['hyperseti_plane_s'] = fastest(lambda: dedoppler(d, max_dd, plan='optimal', mm=man))   # noqa: B023
        man = None
        cp.get_default_memory_pool().free_all_blocks()
        for output in ('plane', 'max'):
            with search.plan(2**19, 1, output=output) as plan:
                out = plan._empty_output() if output == 'plane' else None
                row[f'esam_{output}_s'] = fastest(lambda: plan(d.data, out=out) if out is not None else plan(d.data))  # noqa: B023
                row[f'esam_{output}_steps'] = [int(s) for s in plan.steps]
                del out
            cp.get_default_memory_pool().free_all_blocks()
        rows.append(row)
        print(f"{n_time:4d} integrations, {row['n_trial']:5d} trials: hyperseti plane {row['hyperseti_plane_s'] * 1e3:7.2f} ms | "
              f"ESAM plane {row['esam_plane_s'] * 1e3:7.2f} ms {row['esam_plane_steps']} | "
              f"ESAM max {row['esam_max_s'] * 1e3:7.2f} ms {row['esam_max_steps']}")
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(rows, fh, indent=1)


if __name__ == '__main__':
    main()
