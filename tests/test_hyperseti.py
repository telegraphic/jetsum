"""Agreement with hyperseti. Needs an environment with hyperseti installed."""
import numpy as np
import pytest

pytest.importorskip('hyperseti')
pytestmark = pytest.mark.gpu

import jetsam.hyperseti as adapter  # noqa: E402
from jetsam import NarrowbandSearch  # noqa: E402
from jetsam.gpu import cp  # noqa: E402
from jetsam.testvectors import narrowband_vector  # noqa: E402


@pytest.fixture(scope='module')
def data():
    """Simulated Green Bank-like gulp with two tones."""
    from hyperseti.injection import make_background
    d = make_background(n_chan=2**15, seed=1)
    cfg = adapter.config_from_hyperseti(d)
    x = narrowband_vector(cfg, 2**15, [dict(channel=9000, drift=0.4, snr=50.0), dict(channel=20000, drift=-2.0, snr=60.0)])
    d.data = cp.asarray(x)
    return d


@pytest.mark.parametrize('plan', ['optimal', 'stepped'])
def test_same_plane_as_hyperseti(data, plan):
    from hyperseti.dedoppler import dedoppler
    theirs = dedoppler(data, max_dd=1.0, plan=plan, apply_smearing_corr=False)
    cfg = adapter.config_from_hyperseti(data, {'dedoppler': {'max_dd': 1.0, 'plan': plan, 'apply_smearing_corr': False}})
    ours = adapter.dedoppler(data, NarrowbandSearch(cfg))
    drift_a, drift_b = np.asarray(theirs.drift_rate), np.asarray(ours.drift_rate)
    order_a, order_b = np.argsort(drift_a), np.argsort(drift_b)
    np.testing.assert_allclose(drift_a[order_a], drift_b[order_b], atol=1e-9)
    # hyperseti rescales paths cut off by the band edge, so compare away from the edges
    inner = slice(200, -200)
    np.testing.assert_allclose(theirs.data[cp.asarray(order_a)][..., inner].get(),
                               ours.data[cp.asarray(order_b)][..., inner].get(), atol=2e-5)


def test_hit_table(data):
    from hyperseti.hits import hitsearch
    cfg = adapter.config_from_hyperseti(data, {'dedoppler': {'max_dd': 4.0}, 'esam': {'threshold': 0.95, 'step': 0.5}})
    search = NarrowbandSearch(cfg)
    hits = adapter.search_hits(data, search, threshold=20.0)
    assert sorted(hits['channel_idx'].sub(9000).abs().tolist())[0] <= 2 and len(hits) == 2
    np.testing.assert_allclose(sorted(hits['drift_rate']), [-2.0, 0.4], atol=0.05)
    # The plane also works as input to hyperseti's own hit finder
    table = hitsearch(adapter.dedoppler(data, search), threshold=20.0, min_fdistance=400)
    np.testing.assert_allclose(np.sort(table['snr'])[-2:], np.sort(hits['snr']), rtol=1e-4)


def test_config_translation(data):
    cfg = adapter.config_from_hyperseti(data, {
        'dedoppler': {'max_dd': 5.0, 'min_dd': -1.0}, 'hitsearch': {'boxcar_search': {'enabled': True, 'n_trials': 3}}})
    assert (cfg.max_drift, cfg.min_drift, cfg.n_boxcar, cfg.plan) == (5.0, -1.0, 3, 'stepped')
    assert (cfg.smearing, cfg.rank, cfg.kurtosis) == (True, 'mean', 'track')
    cfg = adapter.config_from_hyperseti(data, {'dedoppler': {'apply_smearing_corr': False, 'kernel': 'dedoppler'}})
    assert (cfg.smearing, cfg.rank, cfg.kurtosis) == (False, 'snr', None)
    assert adapter.config_from_hyperseti(data, {'esam': {'smearing': 'boxcar'}}).smearing == 'boxcar'
    with pytest.raises(ValueError, match='unknown setting'):
        adapter.config_from_hyperseti(data, {'esam': {'max_dd': 3}})


TONES = [dict(channel=9000, drift_rate=0.0, snr=80.0, width_chans=1), dict(channel=30000, drift_rate=1.5, snr=80.0),
         dict(channel=50000, drift_rate=-3.0, snr=120.0, width_chans=12)]


@pytest.fixture(scope='module')
def normalized():
    """Two beams with tones of several widths, normalized by hyperseti with a moving bandpass."""
    from hyperseti.injection import inject_signals, make_background
    from hyperseti.normalize import normalize
    raw = inject_signals(make_background(n_chan=2**16, n_beam=2, seed=4), TONES)
    raw.data = cp.asarray(raw.data, dtype=cp.float32)
    # A bandpass slope and a gain drift, so that both kinds of offset matter
    raw.data *= cp.linspace(1, 2, 2**16, dtype=cp.float32) * cp.linspace(1, 1.05, 16, dtype=cp.float32)[:, None, None]
    d = normalize(raw, bandpass='moving_average')
    assert np.any(np.asarray(d.attrs['preprocess']['time_offset']) != 0)
    return d


def by_drift(array):
    return array.data[cp.asarray(np.argsort(np.asarray(array.drift_rate), kind='stable'))]


INNER = slice(400, -400)         # hyperseti rescales paths cut off by the band edge


def test_same_ddsk_as_hyperseti(normalized):
    from hyperseti.dedoppler import dedoppler
    settings = {'max_dd': 1.0, 'plan': 'optimal'}
    snr, sk = dedoppler(normalized, kernel='ddsk', **settings)
    for smear in (False, True):          # the SK is that of the track, with or without smearing
        search = NarrowbandSearch(adapter.config_from_hyperseti(
            normalized, {'dedoppler': {**settings, 'apply_smearing_corr': smear}}))
        ours, our_sk = adapter.dedoppler(normalized, search, kernel='ddsk')
        # The edges agree too: both count only the samples inside the band
        np.testing.assert_allclose(by_drift(our_sk).get(), by_drift(sk).get(), rtol=2e-3, atol=2e-3)
        if not smear:
            np.testing.assert_allclose(by_drift(ours)[..., INNER].get(), by_drift(snr)[..., INNER].get(), atol=1e-4)


@pytest.mark.parametrize('boxcar', [1, 2, 5, 16])
def test_same_matched_filter_as_hyperseti(normalized, boxcar):
    """Boxcar and smearing correction combined, trial by trial."""
    from hyperseti.dedoppler import dedoppler
    from hyperseti.kernels.smear_corr import smearing_nchan
    theirs = dedoppler(normalized, max_dd=2.0, plan='stepped', boxcar_size=boxcar, apply_smearing_corr=True)
    search = NarrowbandSearch(adapter.config_from_hyperseti(normalized, {'dedoppler': {'max_dd': 2.0}}, smearing='boxcar'))
    ours = adapter.dedoppler(normalized, search, boxcar_size=boxcar)
    # Rounding error can make hyperseti's width one channel too small where the drift is a whole
    # number of channels per integration: compare the trials that have the same width
    order = np.argsort(np.asarray(theirs.drift_rate), kind='stable')
    shift = np.abs(np.sort(search.trials['drift_rate']) / search.config.drift_step)
    width = np.maximum(np.floor(shift / 15 + 1e-9), 1)
    same = np.flatnonzero(smearing_nchan(theirs)[order] == width)
    assert len(same) > 0.9 * len(order) and width.max() > 5
    a, b = by_drift(theirs)[same][..., INNER].get(), by_drift(ours)[same][..., INNER].get()
    np.testing.assert_allclose(b, a, atol=2e-4, rtol=2e-6)


def test_matched_search_agrees_with_pipeline_stage(normalized):
    """The combined search finds what hyperseti finds by filtering once per boxcar width."""
    from hyperseti.dedoppler import dedoppler
    from hyperseti.kernels.smear_corr import SmearCorrMan
    config = {'dedoppler': {'max_dd': 4.0}, 'hitsearch': {'boxcar_search': {'enabled': True, 'n_trials': 6}}}
    search = NarrowbandSearch(adapter.config_from_hyperseti(normalized, config, smearing='boxcar'))
    assert search.widths == (1, 2, 4, 8, 16, 32)
    hits = adapter.search_hits(normalized, search, threshold=12.0).sort_values('channel_idx')
    beam0 = hits[hits['beam_idx'] == 0]
    assert len(beam0) == 3
    np.testing.assert_allclose(beam0['channel_idx'], [t['channel'] for t in TONES], atol=5)
    np.testing.assert_allclose(beam0['drift_rate'], [t['drift_rate'] for t in TONES], atol=0.07)
    assert beam0['boxcar_size'].iloc[2] in (8, 16)
    plane, sk = dedoppler(normalized, 4.0, kernel='ddsk')
    best = np.max([SmearCorrMan().reduce_max(plane, b, True, 12.0)[0].get() for b in search.widths], axis=0)
    drift = np.asarray(plane.drift_rate)
    for _, h in hits.iterrows():
        c, b = int(h['channel_idx']), int(h['beam_idx'])
        assert h['snr'] == pytest.approx(best[b, c], rel=1e-4)
        trial = int(np.argmin(np.abs(drift - h['drift_rate'])))
        assert h['ddsk'] == pytest.approx(float(sk.data[trial, b, c]), rel=5e-3, abs=2e-3)


@pytest.mark.parametrize('boxcars', [False, True])
def test_default_search_is_as_sensitive_as_hyperseti(normalized, boxcars):
    """Exact smearing, the default, finds the same tones with at least about the same S/N."""
    config = {'dedoppler': {'max_dd': 4.0}, 'hitsearch': {'boxcar_search': {'enabled': boxcars, 'n_trials': 6}}}
    snr = {}
    for smearing in (True, 'boxcar'):
        search = NarrowbandSearch(adapter.config_from_hyperseti(normalized, config, smearing=smearing))
        hits = adapter.search_hits(normalized, search, threshold=12.0).sort_values('channel_idx')
        beam0 = hits[hits['beam_idx'] == 0]
        np.testing.assert_allclose(beam0['channel_idx'], [t['channel'] for t in TONES], atol=8)
        np.testing.assert_allclose(beam0['drift_rate'], [t['drift_rate'] for t in TONES], atol=0.07)
        assert beam0['ddsk'].notna().all()
        snr[smearing] = beam0['snr'].to_numpy()
    assert np.all(snr[True] > 0.95 * snr['boxcar'])
