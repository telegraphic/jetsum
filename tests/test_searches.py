"""Narrowband and FRB planners, and end-to-end recovery of injected signals."""
import numpy as np
import pytest

from jetsam import (DMPlan, FRBConfig, NarrowbandConfig, NarrowbandSearch, Sweeps, dispersion_delay, find_hits,
                    frb_preset, greedy_prune, narrowband_preset, snr_recovery)
from jetsam.frb import K_DM, normalize_channels, pulse_sweeps
from jetsam.gpu import cp
from jetsam.narrowband import tone_sweeps, with_settings
from jetsam.testvectors import frb_vector, narrowband_vector

VOYAGER = dict(n_time=16, tsamp=18.253611, foff=-2.7939677)


# ---------------------------------------------------------------- signal model
def test_sweeps_conserve_power(rng):
    lo = rng.uniform(5, 20, (10, 6))
    s = Sweeps(lo, lo + rng.exponential(2, lo.shape) * (rng.random(lo.shape) > 0.3))
    for i in range(10):
        np.testing.assert_allclose(s.render(i, 80).sum(axis=1), 1, rtol=1e-6)
        np.testing.assert_allclose(s.ideal_snr[i], np.sqrt(np.sum(s.render(i, 80)**2)), rtol=1e-6)


def test_snr_matches_rendered_masks(rng):
    lo = rng.uniform(5, 20, (6, 8))
    s = Sweeps(lo, lo + rng.exponential(2, lo.shape), rng.random(lo.shape) > 0.2)
    for quantise in ('all', 'snr'):
        bank = s.masks(quantise)
        for i in range(6):
            mask = np.pad(bank.to_dense(i), ((0, 0), (bank.extent[0], 0)))
            signal = s.render(i, mask.shape[1])
            expected = np.sum(mask * signal) / np.sqrt(np.sum(mask**2))
            np.testing.assert_allclose(s.snr(i, bank, np.array([i]))[0, 0], expected, rtol=1e-5)


def test_snr_quantisation_is_optimal(rng):
    """No other choice of edge samples, tried exhaustively, gives a better binary mask."""
    from itertools import product
    lo = rng.uniform(5, 10, (30, 4))
    s = Sweeps(lo, lo + rng.uniform(0, 4, lo.shape))
    best = s.masks('snr')
    for i in range(30):
        cells = s.render(i, 20)
        options = [[row[a:b] for a in range(20) for b in range(a + 1, 21) if (row[a:b] > 0).all()
                    and (row > 0).sum() - (b - a) <= 2] for row in cells]
        top = max(sum(p.sum() for p in pick) / np.sqrt(sum(len(p) for p in pick)) for pick in product(*options))
        assert s.snr(i, best, np.array([i]))[0, 0] >= top - 1e-6


# ---------------------------------------------------------------- narrowband
def test_hyperseti_grid():
    s = NarrowbandSearch(narrowband_preset('hyperseti', max_drift=0.5, **VOYAGER))
    step = 2.7939677 / (15 * 18.253611)
    np.testing.assert_allclose(np.diff(s.trials['drift_rate']), step)
    m = np.argmin(np.abs(s.trials['drift_rate'] + 7 * step))         # negative drift, negative foff: to higher channels
    assert s.bank.starts[m].tolist() == [int(np.floor(7 * i / 15 + 0.5)) for i in range(16)]
    np.testing.assert_array_equal(s.bank.starts, -s.bank.starts[::-1])


def test_stepped_plan():
    s = NarrowbandSearch(NarrowbandConfig(max_drift=1.0, plan='stepped', **VOYAGER))
    shift = np.sort(s.trials['shift'])
    assert set(np.diff(shift[shift >= 0])[:15]) == {1} and set(np.diff(shift[(shift >= 16) & (shift <= 46)])) == {2}


@pytest.mark.parametrize('kwargs, floor', [
    (dict(threshold=0.95, step=0.5, max_drift=4.0, **VOYAGER), 0.95),
    (dict(threshold=0.8, step=0.5, max_drift=0.3, max_accel=3e-3, n_time=64, tsamp=2.0, foff=1.0), 0.8),
])
def test_pruning_guarantee(kwargs, floor):
    """Every candidate, kept or not, is recovered at the threshold by the masks that were kept."""
    cfg = NarrowbandConfig(**kwargs)
    s = NarrowbandSearch(cfg)
    everything = NarrowbandSearch(NarrowbandConfig(**{**kwargs, 'threshold': None}))
    assert len(s.bank) < s.n_candidate == len(everything.bank)
    pick = np.arange(0, s.n_candidate, 7)
    p = np.stack([everything.trials['shift'], everything.trials['sag']], axis=1)[pick]
    sweeps = tone_sweeps(cfg, p[:, 0], p[:, 1])
    own = np.array([sweeps.snr(i, everything.bank, np.array([m]))[0, 0] for i, m in enumerate(pick)]) / sweeps.ideal_snr
    got = snr_recovery(sweeps, s.bank, np.stack([s.trials['shift'], s.trials['sag']], axis=1), p, n_neighbour=64)
    assert np.all(got >= floor * own - 1e-9)


def test_curved_track_turnover():
    """A track that turns around inside an integration covers its extreme point."""
    cfg = NarrowbandConfig(n_time=9, tsamp=1.0, foff=1.0)
    s = tone_sweeps(cfg, np.array([0.0]), 10.0)                       # turns at the central integration
    assert s.lo[0, 4] == pytest.approx(0.5 - 10.0)


def test_pulse_trials_cover_all_phases():
    s = NarrowbandSearch(NarrowbandConfig(n_time=32, tsamp=1.0, foff=1.0, max_drift=0.5, pulse_period=8.0, pulse_duty=0.25))
    on = (s.bank.kernel_id >= 0).sum(axis=1)
    assert set(on) == {8} and len(np.unique(s.trials['pulse_phase'])) == 8


@pytest.mark.parametrize('bad', [dict(max_drift=-1.0), dict(plan='greedy'), dict(threshold=0.9, smearing=False),
                                 dict(threshold=0.9, smearing='boxcar'), dict(smearing='wide'), dict(rank='best'),
                                 dict(kurtosis='hit'),
                                 dict(min_drift=5.0), dict(pulse_period=1.0, pulse_duty=0.0)])
def test_narrowband_config_errors(bad):
    with pytest.raises(ValueError):
        NarrowbandConfig(**{**VOYAGER, **bad})


@pytest.mark.gpu
@pytest.mark.parametrize('signal, extra', [
    (dict(drift=0.0), {}), (dict(drift=1.234), {}), (dict(drift=-1.9), {}),
    (dict(drift=0.5, accel=1.5e-3), dict(max_accel=2e-3)),
])
def test_tone_recovery(signal, extra):
    cfg = narrowband_preset('smeared', n_time=64, tsamp=4.0, foff=2.7939677, max_drift=2.0, threshold=0.9, step=1.0,
                            **extra)
    s = NarrowbandSearch(cfg)
    x = narrowband_vector(cfg, 4096, [dict(channel=1500, snr=60.0, **signal)], seed=5)
    hits = find_hits(s.plan(4096)(cp.asarray(x)), 20.0, 300)
    assert len(hits['snr']) == 1 and abs(hits['channel'][0] - 1500) <= 2
    m = hits['mask'][0]
    assert abs(s.trials['drift_rate'][m] - signal['drift']) < 6 * cfg.drift_step
    assert abs(s.trials['accel'][m] - signal.get('accel', 0)) < 4 * cfg.accel_step
    assert hits['snr'][0] > 0.8 * 60 - 4


def test_boxcar_smearing_masks():
    """hyperseti's correction: the one-channel track widened to the whole channels drifted per integration."""
    s = NarrowbandSearch(NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=5.0, smearing='boxcar'))
    width = s.bank.kernel_len[s.bank.kernel_id]
    expected = np.maximum(np.abs(s.trials['shift']).astype(int) // 15, 1)
    assert np.array_equal(width, np.broadcast_to(expected[:, None], width.shape)) and expected.max() == 5
    assert np.array_equal(s.bank.starts, s.track_bank.starts - expected[:, None] // 2)
    s = NarrowbandSearch(narrowband_preset('matched', n_time=16, tsamp=1.0, foff=1.0, max_drift=5.0))
    np.testing.assert_allclose(s.rank_weights, 1 / np.sqrt(expected))
    assert NarrowbandConfig.from_dict(s.config.to_dict()) == s.config


def test_curved_tracks_have_boxcars_of_the_local_drift():
    s = NarrowbandSearch(NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=2.0, max_accel=0.3, smearing='boxcar'))
    m = np.flatnonzero((s.trials['shift'] == 0) & (s.trials['sag'] == s.trials['sag'].max()))[0]
    width = s.bank.kernel_len[s.bank.kernel_id[m]]
    assert width[0] == width[-1] > 1 and width[7] == width[8] == 1       # slowest at the turning point


@pytest.mark.gpu
@pytest.mark.parametrize('drift, width', [(0.0, 1), (0.3, 6), (2.5, 1), (2.5, 10), (-3.0, 20)])
def test_matched_filter_beats_its_parts(drift, width):
    """Boxcars and smearing correction together recover at least as much S/N as either alone."""
    cfg = narrowband_preset('matched', n_time=16, tsamp=18.253611, foff=2.7939677, max_drift=4.0)
    # Spread the tone over `width` channels by adding copies of it; no noise, so S/N is exact
    x = narrowband_vector(cfg, 4096, [dict(channel=2000 + k, drift=drift, snr=100.0) for k in range(width)], noise=0.0)
    best = {}
    for name, change in dict(both={}, boxcar=dict(smearing=False), smearing=dict(n_boxcar=1)).items():
        s = NarrowbandSearch(with_settings(cfg, **change, rank='snr'))
        best[name] = float(s.plan(4096, flags='estimate')(cp.asarray(x)).snr.max())
    ideal = np.sqrt(np.sum(x.astype(float)**2))
    assert best['both'] >= max(best['boxcar'], best['smearing']) - 1e-3
    assert best['both'] > 0.85 * ideal


@pytest.mark.gpu
def test_mean_rank_keeps_wide_signals_at_low_drift():
    """A stationary signal wider than every boxcar is not reported at the steepest drift rate."""
    cfg = narrowband_preset('matched', n_time=16, tsamp=18.253611, foff=2.7939677, max_drift=4.0)
    x = np.random.default_rng(8).normal(size=(16, 1, 4096)).astype('f4')
    x[:, :, 1900:2100] += 3.0
    drift = {}
    for rank in ('snr', 'mean'):
        s = NarrowbandSearch(with_settings(cfg, rank=rank))
        hit = find_hits(s.plan(4096, flags='estimate')(cp.asarray(x)), 10.0, 5000, s.widths)
        drift[rank] = abs(s.trials['drift_rate'][hit['mask'][0]])
    assert drift['mean'] < 0.5 < 1.0 < drift['snr']


@pytest.mark.gpu
def test_kurtosis_of_hits():
    """A steady tone that drifts 1.3 channels per integration looks modulated on a track of one channel."""
    cfg = narrowband_preset('matched', n_time=32, tsamp=18.253611, foff=2.7939677, max_drift=2.0)
    rng = np.random.default_rng(3)
    n_acc = 102
    noise = ((rng.gamma(n_acc, size=(32, 4096)) - n_acc) / np.sqrt(n_acc)).astype('f4')
    steady = narrowband_vector(cfg, 4096, [dict(channel=2000, drift=0.2, snr=400.0)], noise=0.0).reshape(32, 4096)
    pulsed = steady.copy()
    pulsed[::2] = 0
    value = {}
    for name, tone in dict(steady=steady, pulsed=pulsed).items():
        for which in ('track', 'mask'):
            s = NarrowbandSearch(with_settings(cfg, kurtosis=which))
            x = cp.asarray(noise + tone)[:, None]
            hits = find_hits(s.plan(4096, flags='estimate')(x), 50.0, 5000, s.widths)
            value[name, which] = s.kurtosis(x, hits, n_acc, np.full(4096, np.sqrt(n_acc)))[0]
    assert value['steady', 'mask'] < 3 < value['steady', 'track']
    assert value['pulsed', 'mask'] > value['pulsed', 'track'] > 2 * value['steady', 'track']


@pytest.mark.gpu
def test_comb_stacking_gain():
    """Three equal lines give sqrt(3) more S/N in a comb search than one line does."""
    lines = (0.0, 500.0, -800.0)
    cfg = NarrowbandConfig(n_time=16, tsamp=1.0, foff=1.0, max_drift=2.0, lines=lines)
    tones = [dict(channel=3000 + int(o), drift=1.0, snr=12.0) for o in lines]
    x = cp.asarray(narrowband_vector(cfg, 8192, tones, noise=1.0, seed=2))
    hit = find_hits(NarrowbandSearch(cfg).plan(8192)(x), 10.0, 100)
    assert hit['channel'][0] == pytest.approx(3000, abs=2) and hit['snr'][0] == pytest.approx(12 * 3**0.5, abs=4)


# ---------------------------------------------------------------- FRB
def test_dispersion_constant():
    e, eps0, me, c, pc = 1.602176634e-19, 8.8541878188e-12, 9.1093837139e-31, 299792458.0, 3.0856775814913673e16
    assert e**2 / (8 * np.pi**2 * eps0 * me * c) * pc * 1e6 / 1e12 == pytest.approx(K_DM, rel=1e-8)
    assert dispersion_delay(100.0, 1000.0) == pytest.approx(0.41488064)


def test_band_edges_do_not_depend_on_channel_order():
    down = FRBConfig(n_chan=4, fch1=1003.0, foff=-1.0, tsamp=1e-3, dm_max=10)
    up = FRBConfig(n_chan=4, fch1=1000.0, foff=1.0, tsamp=1e-3, dm_max=10)
    assert (down.f_low, down.f_high) == (up.f_low, up.f_high) == (999.5, 1003.5)
    np.testing.assert_array_equal(DMPlan(down).stages[0].bank.starts, DMPlan(up).stages[0].bank.starts[:, ::-1])


def test_dm_limit_from_delay():
    cfg = frb_preset('askap_low', max_delay=1.0)
    assert cfg.dm_max * cfg.delay_per_dm == pytest.approx(1.0)
    assert frb_preset('askap_low', max_delay=1.0, dm_max=50.0).dm_max == 50.0


@pytest.mark.parametrize('method', ['esam', 'tolerance', 'delay'])
def test_dm_plans_cover_the_range(method):
    plan = DMPlan(frb_preset('askap_low', dm_min=20.0, dm_max=600.0, method=method, delay_step=0.5))
    assert plan.dms[0] == 20.0 and plan.dms[-1] <= 600.0 and np.all(np.diff(plan.dms) > 0)
    assert 600.0 - plan.dms[-1] < 10
    assert [s.factor for s in plan.stages] == [2**i for i in range(len(plan.stages))]
    assert str(plan.n_trial) in plan.summary()


@pytest.mark.parametrize('threshold', [0.8, 0.95])
def test_dm_recovery(rng, threshold):
    """Pulses at any DM reach the planned S/N when they arrive in the middle of a sample."""
    cfg = frb_preset('askap_low', dm_max=150.0, threshold=threshold, delay_step=0.1, downsample=False)
    stage = DMPlan(cfg).stages[0]
    dms = rng.uniform(0, 150, 300)
    pulses = pulse_sweeps(cfg, dms)
    own = np.array([pulses.snr(i, pulses.masks('snr'), np.array([i]))[0, 0] for i in range(300)]) / pulses.ideal_snr
    got = snr_recovery(pulses, stage.bank, stage.dms, dms, n_neighbour=8)
    assert np.all(got >= (threshold - 0.02) * own)


def test_prune_ordered_agrees_with_general(rng):
    from jetsam import greedy_prune_ordered
    cfg = frb_preset('askap_low', dm_max=60.0)
    dms = np.arange(0, 60, 0.1)
    s = pulse_sweeps(cfg, dms)
    bank = s.masks('snr')
    np.testing.assert_array_equal(greedy_prune_ordered(s, bank, 0.9, max_shift=1),
                                  greedy_prune(s, bank, dms, 0.9, n_neighbour=1, max_shift=1))


@pytest.mark.parametrize('bad', [dict(), dict(dm_max=10, method='x'), dict(dm_max=1, dm_min=5), dict(dm_max=1, tolerance=1.0),
                                 dict(dm_max=1, foff=-10.0), dict(dm_max=1, threshold=0)])
def test_frb_config_errors(bad):
    with pytest.raises(ValueError):
        frb_preset('askap_low', **bad)


def test_config_yaml_round_trip(tmp_path):
    cfg = frb_preset('parkes_l', dm_max=500.0, threshold=0.8)
    cfg.to_yaml(tmp_path / 'frb.yaml')
    assert FRBConfig.from_yaml(tmp_path / 'frb.yaml') == cfg
    nb = NarrowbandConfig(lines=(0.0, 100.0), **VOYAGER)
    nb.to_yaml(tmp_path / 'nb.yaml')
    assert NarrowbandConfig.from_yaml(tmp_path / 'nb.yaml') == nb
    with pytest.raises(ValueError, match='unknown setting'):
        FRBConfig.from_dict({'dm_maximum': 3})


def test_dmplan_command(capsys, tmp_path):
    from jetsam.cli import dmplan
    path = tmp_path / 'plan.yaml'
    assert dmplan(['--band', 'askap_low', '--dm-max', '100', '--save', str(path)]) == 0
    assert dmplan(['--config', str(path), '--dm-max', '50']) == 0
    assert '0 to 50 pc' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        dmplan(['--band', 'askap_low'])


def test_normalize_channels(rng):
    x = rng.normal(5, 3, (8, 4000))
    x[2] = 7
    x[3, 100:110] += 500
    y = normalize_channels(x)
    assert np.all(y[2] == 0)
    np.testing.assert_allclose(y[[0, 1, 4, 5, 6, 7]].std(axis=1), 1, atol=0.06)
    assert np.percentile(np.abs(y[3]), 68) == pytest.approx(1, abs=0.1)


@pytest.mark.gpu
def test_frb_search_end_to_end():
    cfg = frb_preset('askap_low', dm_max=500.0, n_boxcar=5)
    plan = DMPlan(cfg)
    pulses = [dict(dm=30.0, time=0.5, snr=20.0), dict(dm=230.0, time=2.0, snr=25.0, width=4),
              dict(dm=480.0, time=4.0, snr=30.0, width=16)]
    raw = frb_vector(cfg, 8192, pulses, seed=11, dtype='uint8')
    with plan.plan(8192) as search:
        cands = search.candidates(search(normalize_channels(cp.asarray(raw))), 10.0)
    assert len(cands) == 3
    for p in pulses:
        c = cands[np.argmin(np.abs(cands['time'] - p['time']))]
        assert abs(c['time'] - p['time']) < 0.02 and abs(c['dm'] - p['dm']) < max(3, 0.03 * p['dm'])
        assert c['snr'] > 0.7 * p['snr']


@pytest.mark.gpu
def test_vector_suite(tmp_path):
    from jetsam.cli import testvectors
    assert testvectors(['write', str(tmp_path)]) == 0
    assert testvectors(['verify', str(tmp_path)]) == 0
    assert testvectors(['verify', str(tmp_path / 'nothing')]) == 2


@pytest.mark.parametrize('channel', [500, 500.3, 499.5])
@pytest.mark.parametrize('drift', [0.0, 0.05, 1.3])
def test_injected_tone_has_the_stated_snr(channel, drift):
    """A perfect matched filter recovers the injected S/N at any position within a channel."""
    cfg = NarrowbandConfig(n_time=16, tsamp=18.0, foff=2.8, max_drift=2.0)
    x = narrowband_vector(cfg, 1000, [dict(channel=channel, drift=drift, snr=7.0)], noise=0)
    np.testing.assert_allclose(np.sqrt(np.sum(x**2)), 7.0, rtol=1e-5)
