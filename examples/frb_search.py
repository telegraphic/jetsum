"""Plan and run a single-pulse search on simulated 8-bit data, block by block.

Run with:  pixi run -e gpu python examples/frb_search.py
"""
import cupy as cp
import numpy as np

from jetsum import DMPlan, frb_preset, normalize_channels
from jetsum.testvectors import frb_vector


def main() -> None:
    # 1. Choose the trials: give the band, and limit either the DM or the delay
    cfg = frb_preset('askap_low', dm_max=600.0, threshold=0.9, n_boxcar=6)
    dm_plan = DMPlan(cfg)
    print(dm_plan.summary())

    # 2. Simulate 60 s of 8-bit data with three bursts
    n_total = 60_000
    pulses = [dict(dm=56.8, time=7.0, snr=15), dict(dm=348.8, time=24.5, snr=18, width=4),
              dict(dm=557.0, time=41.0, snr=20, width=12)]
    data = frb_vector(cfg, n_total, pulses, seed=1, dtype='uint8')

    # 3. Search in blocks that overlap, so that a burst near the end of one block is whole in the next
    n_block = 16_384
    starts = [*range(0, n_total - n_block, n_block - dm_plan.overlap), n_total - n_block]   # the last block ends the data
    found = []
    with dm_plan.plan(n_block) as search:
        for start, following in zip(starts, [*starts[1:], n_total]):
            block = normalize_channels(cp.asarray(np.ascontiguousarray(data[:, start:start + n_block])))
            cands = search.candidates(search(block), threshold=10.0, t0=start * cfg.tsamp)
            # Each block reports only the pulses that arrive before the next one starts
            found.append(cands[cands['time'] < following * cfg.tsamp])

    print("\n     time (s)      DM    S/N  width (ms)")
    for c in np.sort(np.concatenate(found), order='time'):
        print(f"  {c['time']:10.3f} {c['dm']:7.1f} {c['snr']:6.1f} {c['width'] * 1e3:8.1f}")


if __name__ == '__main__':
    main()
