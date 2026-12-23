"""Compare ESAM with hyperseti's own dedoppler kernel on the same drift trials.

Needs an environment that holds hyperseti as well as CuPy:

    PYTHONPATH=src python benchmarks/compare_hyperseti.py [--json FILE]

Two comparisons are made for each observation:

- the drift-frequency plane alone, and with the spectral kurtosis of every trial (``ddsk``).
  ESAM is also timed with ``output='max'``, which finds the best trial without writing the plane;
- the matched filter: smearing correction combined with boxcars of 1 to 32 channels, the best
  trial of each channel, and ``ddsk``. hyperseti computes the plane once and filters it once per
  boxcar width. ESAM does everything in one pass and then follows the best tracks.
"""
import argparse
import json
import time

import cupy as cp
from astropy import units as u
from hyperseti.dedoppler import dedoppler
from hyperseti.injection import make_background
from hyperseti.kernels.dedoppler import DedopplerMan
from hyperseti.kernels.smear_corr import SmearCorrMan
from hyperseti.normalize import normalize

import jetsum.hyperseti as adapter
from jetsum import NarrowbandSearch

N_BOXCAR = 6          # widths of 1 to 32 channels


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


def matched_filter(d, max_dd: float) -> dict:
    """Times of the combined boxcar and smearing search with ddsk, s."""
    config = {'dedoppler': {'max_dd': max_dd, 'plan': 'optimal'},
              'hitsearch': {'boxcar_search': {'enabled': True, 'n_trials': N_BOXCAR}}}
    # hyperseti's own smearing correction, for a like-for-like comparison, and the exact one
    searches = {'matched': NarrowbandSearch(adapter.config_from_hyperseti(d, config, smearing='boxcar')),
                'exact': NarrowbandSearch(adapter.config_from_hyperseti(d, config))}
    dedopp, filters = DedopplerMan(), SmearCorrMan()

    def theirs():
        plane, _ = dedoppler(d, max_dd, plan='optimal', kernel='ddsk', mm=dedopp)
        for width in searches['matched'].widths:
            filters.reduce_max(plane, width, True, 10.0)

    row = {'hyperseti_matched_s': fastest(theirs, 3)}
    dedopp = filters = None
    cp.get_default_memory_pool().free_all_blocks()
    offsets = adapter.power_offsets(d)
    for name, search in searches.items():
        with search.plan(d.shape[2], 1) as plan:
            row[f'esam_{name}_s'] = fastest(lambda: plan(d.data))                                         # noqa: B023
            result = plan(d.data)
            row[f'esam_{name}_ddsk_s'] = fastest(lambda: plan.kurtosis(d.data, result, **offsets))        # noqa: B023
            row[f'esam_{name}_steps'] = [int(s) for s in plan.steps]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--json')
    args = ap.parse_args()
    rows = []
    for n_time, tsamp, max_dd in ((16, 18.253611, 4.0), (64, 4.0, 4.0), (128, 2.0, 4.0)):
        # The time resolution sets only the drift rates of the trials, not the work per trial
        d = make_background(n_chan=2**19, n_time=n_time, tsamp=tsamp * u.s, seed=1)
        d.data = cp.asarray(d.data, dtype=cp.float32)
        d = normalize(d, bandpass='moving_average')          # leaves the offsets that ddsk needs
        config = {'dedoppler': {'max_dd': max_dd, 'plan': 'optimal', 'apply_smearing_corr': False}}
        search = NarrowbandSearch(adapter.config_from_hyperseti(d, config))
        man = DedopplerMan()
        row = {'n_time': n_time, 'n_trial': search.bank.n_mask, 'n_chan': 2**19}
        row['hyperseti_plane_s'] = fastest(lambda: dedoppler(d, max_dd, plan='optimal', mm=man))   # noqa: B023
        row['hyperseti_ddsk_s'] = fastest(lambda: dedoppler(d, max_dd, plan='optimal', kernel='ddsk', mm=man))   # noqa: B023
        man = None
        cp.get_default_memory_pool().free_all_blocks()
        for output in ('plane', 'max'):
            with search.plan(2**19, 1, output=output) as plan:
                out = plan._empty_output() if output == 'plane' else None
                row[f'esam_{output}_s'] = fastest(lambda: plan(d.data, out=out) if out is not None else plan(d.data))  # noqa: B023
                row[f'esam_{output}_steps'] = [int(s) for s in plan.steps]
                if output == 'plane':
                    offsets = adapter.power_offsets(d)
                    row['esam_ddsk_s'] = row['esam_plane_s'] + fastest(lambda: plan.kurtosis(d.data, **offsets))  # noqa: B023
                del out
            cp.get_default_memory_pool().free_all_blocks()
        row |= matched_filter(d, max_dd)
        cp.get_default_memory_pool().free_all_blocks()
        rows.append(row)
        print(f"{n_time:4d} integrations, {row['n_trial']:5d} trials: hyperseti plane {row['hyperseti_plane_s'] * 1e3:7.2f} ms | "
              f"ESAM plane {row['esam_plane_s'] * 1e3:7.2f} ms {row['esam_plane_steps']} | "
              f"ESAM max {row['esam_max_s'] * 1e3:7.2f} ms {row['esam_max_steps']}")
        print(f"     with ddsk: hyperseti {row['hyperseti_ddsk_s'] * 1e3:7.2f} ms | ESAM {row['esam_ddsk_s'] * 1e3:7.2f} ms\n"
              f"     matched filter with ddsk: hyperseti {row['hyperseti_matched_s'] * 1e3:7.2f} ms | ESAM "
              f"{row['esam_matched_s'] * 1e3:7.2f} + {row['esam_matched_ddsk_s'] * 1e3:.2f} ms {row['esam_matched_steps']} | exact smearing "
              f"{row['esam_exact_s'] * 1e3:7.2f} + {row['esam_exact_ddsk_s'] * 1e3:.2f} ms {row['esam_exact_steps']}")
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(rows, fh, indent=1)


if __name__ == '__main__':
    main()
