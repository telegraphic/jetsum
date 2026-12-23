"""Search simulated spectrograms for drifting, accelerating and multi-line tones.

Run with:  pixi run -e gpu python examples/narrowband_search.py
"""
import cupy as cp

from jetsam import NarrowbandConfig, NarrowbandSearch, find_hits, narrowband_preset
from jetsam.testvectors import narrowband_vector

N_CHAN = 2**18


def show(title: str, search: NarrowbandSearch, x) -> None:
    """Plan and run a search, and print its hits."""
    print(f"\n=== {title}\n{search.summary()}")
    with search.plan(N_CHAN) as plan:
        print(plan.describe())
        hits = find_hits(plan(x), threshold=15.0, min_distance=1000, widths=plan.widths)
    for ch, snr, m in zip(hits['channel'], hits['snr'], hits['mask']):
        t = search.trials
        print(f"  channel {ch:7d}  S/N {snr:5.1f}  drift {t['drift_rate'][m]:+.3f} Hz/s  accel {t['accel'][m]:+.2e} Hz/s^2")


def main() -> None:
    # 1. Straight drift at Green Bank resolution: 16 integrations of 18.25 s, 2.79 Hz channels.
    #    The tones cross several channels per integration, and the masks follow them.
    cfg = narrowband_preset('smeared', n_time=16, tsamp=18.253611, foff=-2.7939677, max_drift=4.0)
    x = narrowband_vector(cfg, N_CHAN, [dict(channel=50_000, drift=-0.367, snr=40), dict(channel=150_000, drift=3.1, snr=40)])
    show('Drifting tones', NarrowbandSearch(cfg), cp.asarray(x))

    # 2. Curved tracks: 64 integrations of 4 s, from a transmitter whose drift rate changes
    cfg = narrowband_preset('accelerated', n_time=64, tsamp=4.0, foff=-2.7939677, max_drift=1.0, max_accel=3e-3, step=1.0)
    x = narrowband_vector(cfg, N_CHAN, [dict(channel=100_000, drift=0.5, accel=2.2e-3, snr=40)])
    show('Accelerating tone', NarrowbandSearch(cfg), cp.asarray(x))

    # 3. A carrier with two sidebands, each too faint to detect alone, added up by one comb of masks.
    #    The weaker hits, one line spacing (7874 channels) away, match two of the three lines
    lines = (0.0, 22_000.0, -22_000.0)
    cfg = NarrowbandConfig(n_time=16, tsamp=18.253611, foff=-2.7939677, max_drift=1.0, threshold=0.95, step=0.5, lines=lines)
    tones = [dict(channel=120_000 + round(f / cfg.foff), drift=-0.367, snr=13) for f in lines]
    show('Carrier and sidebands, S/N 13 each', NarrowbandSearch(cfg), cp.asarray(narrowband_vector(cfg, N_CHAN, tones)))


if __name__ == '__main__':
    main()
