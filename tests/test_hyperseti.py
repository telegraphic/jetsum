"""Agreement with hyperseti. Needs an environment with hyperseti installed."""
import numpy as np
import pytest

pytest.importorskip('hyperseti')
pytestmark = pytest.mark.gpu

import cuesam.hyperseti as adapter  # noqa: E402
from cuesam import NarrowbandSearch  # noqa: E402
from cuesam.gpu import cp  # noqa: E402
from cuesam.testvectors import narrowband_vector  # noqa: E402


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
    assert (cfg.max_drift, cfg.min_drift, cfg.n_boxcar, cfg.plan, cfg.smearing) == (5.0, -1.0, 3, 'stepped', True)
    with pytest.raises(ValueError, match='unknown setting'):
        adapter.config_from_hyperseti(data, {'esam': {'max_dd': 3}})
