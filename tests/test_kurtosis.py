"""Spectral kurtosis along tracks, and the ranked choice of the best mask."""
import numpy as np
import pytest

from jetsum import MaskBank, kurtosis_at, plan_masks
from jetsum.gpu import cp
from jetsum.plan import boxcar_norms
from jetsum.reference import brute_force, kurtosis

N_ACC = 100


@pytest.fixture
def tracks(rng):
    """One-sample tracks that wander, some of which skip slices."""
    starts = np.cumsum(rng.integers(-2, 3, size=(40, 16)), axis=1)
    present = rng.random((40, 16)) > 0.1
    present[:8] = True
    return MaskBank.from_tracks(starts, present.astype(int))


@pytest.fixture
def wide(rng):
    """Tracks whose width changes from slice to slice."""
    return MaskBank.from_tracks(np.cumsum(rng.integers(-2, 3, size=(20, 16)), axis=1), rng.integers(0, 5, size=(20, 16)))


def noise(rng, n_row, n_shift, n_batch=None, ripple=0.1):
    """Normalized chi-squared noise with the offsets that restore its background."""
    shape = (n_row, n_shift) if n_batch is None else (n_row, n_batch, n_shift)
    level, scale = N_ACC, np.sqrt(N_ACC)
    gain = 1 + ripple * rng.random(shape[1:])                      # the offset differs from sample to sample
    x = (rng.gamma(N_ACC, size=shape) - level) / scale / gain
    row = 0.2 * rng.random((n_row,) if n_batch is None else (n_batch, n_row))
    x -= row[:, None] if n_batch is None else row.T[:, :, None]
    return x.astype('f4'), (level / scale / gain).astype('f4'), row.astype('f4')


def test_noise_and_tone(rng):
    """SK is 1 for noise, near 0 for a steady tone, and large for one that is on half of the time."""
    bank = MaskBank.from_tracks(np.zeros((1, 32), int))
    power = rng.gamma(N_ACC, size=(32, 20000))
    power[:, 5000] += 1e4
    power[::2, 6000] += 1e4
    sk = kurtosis(bank, power, N_ACC)[0]
    assert abs(np.delete(sk, [5000, 6000]).mean() - 1) < 0.01
    assert sk[5000] < 0.01 and sk[6000] > 50


@pytest.mark.gpu
@pytest.mark.parametrize('variant', ['direct', 'shared'])
@pytest.mark.parametrize('steps', [[-1, 'out'], [-1, 2, 'out'], [-1, 0, 1, 2, 3, 'out']])
def test_plane(rng, tracks, variant, steps):
    x, offset, row = noise(rng, 16, 300)
    expected = kurtosis(tracks, x, N_ACC, offset, row)
    for normalize in (False, True):
        plan = plan_masks(tracks, 300, steps=steps, tuning={'variant': variant}, normalize=normalize)
        sk = plan.kurtosis(cp.asarray(x), n_acc=N_ACC, shift_offset=offset, row_offset=row).get()
        # float32 rounding is amplified by n_acc, as in any sum of squares
        np.testing.assert_allclose(sk, expected, atol=2e-3, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['same', 'valid'])
def test_plane_batches_and_tiles(rng, tracks, mode):
    x, offset, row = noise(rng, 16, 400, n_batch=3)
    plan = plan_masks(tracks, 400, 3, tile=150, mode=mode, flags='estimate')
    data = cp.asarray(x)
    before = plan(data).get()
    sk = plan.kurtosis(data, n_acc=N_ACC, shift_offset=offset, row_offset=row).get()
    part = slice(plan.out_start, plan.out_start + plan.n_out)
    for b in range(3):
        expected = kurtosis(tracks, x[:, b], N_ACC, offset[b], row[b])[:, part]
        np.testing.assert_allclose(sk[:, b], expected, atol=2e-3, rtol=1e-3)
    assert np.array_equal(data.get(), x)                         # the input is left alone
    assert np.array_equal(plan(data).get(), before)              # and so is the plan


@pytest.mark.gpu
def test_plane_without_offsets(rng, tracks):
    """Integer power data need no offsets."""
    x = rng.poisson(50, size=(16, 300)).astype('u1')
    sk = plan_masks(tracks, 300, dtype='uint8', flags='estimate').kurtosis(cp.asarray(x), n_acc=50).get()
    np.testing.assert_allclose(sk, kurtosis(tracks, x, 50), atol=1e-3, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize('width', [1, 4])
@pytest.mark.parametrize('name', ['tracks', 'wide'])
def test_chosen_tracks(rng, request, name, width):
    bank = request.getfixturevalue(name)
    x, offset, row = noise(rng, 16, 200, n_batch=2)
    # A beam-first array viewed with the time axis first, as the plans accept
    data = cp.ascontiguousarray(cp.asarray(x).transpose(1, 0, 2)).transpose(1, 0, 2)
    mask, shift = np.meshgrid(np.arange(bank.n_mask), np.arange(200), indexing='ij')
    for b in range(2):
        sk = kurtosis_at(bank, data, mask, shift, b, width, n_acc=N_ACC, shift_offset=offset, row_offset=row).get()
        expected = kurtosis(bank, x[:, b], N_ACC, offset[b], row[b], width)
        np.testing.assert_allclose(sk, expected, atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
def test_unequal_windows_are_not_biased(rng):
    """Noise keeps an SK of 1 on masks whose width alternates between 1 and 3 samples."""
    bank = MaskBank.from_tracks(np.zeros((1, 16), int), np.tile([1, 3], 8))
    x, offset, row = noise(rng, 16, 50000, ripple=0)
    sk = kurtosis_at(bank, cp.asarray(x), 0, np.arange(49000), n_acc=N_ACC, shift_offset=offset, row_offset=row)
    assert abs(float(sk.mean()) - 1) < 0.02


@pytest.mark.gpu
def test_steady_tone_is_resolved():
    """The SK of a very strong, steady tone is far below what float32 sums of squares can resolve."""
    x = np.full((16, 100), 1e5, 'f4')
    x[3] += 1
    bank = MaskBank.from_tracks(np.zeros((1, 16), int))
    sk = kurtosis_at(bank, cp.asarray(x), 0, 50, n_acc=N_ACC).item()
    assert sk == pytest.approx(kurtosis(bank, x, N_ACC)[0, 50], rel=1e-2) and 0 < sk < 1e-6


@pytest.mark.gpu
def test_best_masks(rng, tracks):
    x, offset, row = noise(rng, 16, 300, n_batch=2)
    plan = plan_masks(tracks, 300, 2, output='max', mode='valid', flags='estimate')
    data = cp.asarray(x)
    result = plan(data)
    sk = plan.kurtosis(data, result, n_acc=N_ACC, shift_offset=offset, row_offset=row).get()
    mask = result.mask.get()
    for b in range(2):
        every = kurtosis(tracks, x[:, b], N_ACC, offset[b], row[b])[:, plan.out_start:plan.out_start + plan.n_out]
        np.testing.assert_allclose(sk[b], every[mask[b], np.arange(plan.n_out)], atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
def test_joint_results(rng, tracks):
    """Either result of a joint search can be followed."""
    x = cp.asarray(noise(rng, 16, 300, n_batch=2)[0])
    joint = plan_masks(tracks, 300, 2, output='both', widths=(1, 2), flags='estimate')
    alone = plan_masks(tracks, 300, 2, output='max', flags='estimate')
    result = joint(x)
    cp.testing.assert_allclose(joint.kurtosis(x, result.narrow, n_acc=N_ACC), alone.kurtosis(x, alone(x), n_acc=N_ACC))
    assert joint.kurtosis(x, result.wide, n_acc=N_ACC).shape == (2, 300)


@pytest.mark.gpu
def test_rejected_arguments(rng, tracks, wide):
    x = cp.zeros((16, 200), 'f4')
    with pytest.raises(ValueError, match='one sample per slice'):
        plan_masks(wide, 200, flags='estimate').kurtosis(x)
    with pytest.raises(ValueError, match='pass the result'):
        plan_masks(tracks, 200, output='max', flags='estimate').kurtosis(x)
    with pytest.raises(ValueError, match='binary'):
        kurtosis_at(MaskBank.from_dense([np.array([[1, 2]] * 16)]), x, 0, 0)
    with pytest.raises(ValueError, match='mask must lie'):
        kurtosis_at(tracks, x, 40, 0)
    with pytest.raises(ValueError, match='shift_offset must have shape'):
        kurtosis_at(tracks, x, 0, 0, shift_offset=np.zeros(5))
    with pytest.raises(ValueError, match="output='max'"):
        plan_masks(tracks, 200, rank=np.ones(40))
    with pytest.raises(ValueError, match='positive weight'):
        plan_masks(tracks, 200, output='max', rank=np.zeros(40))
    assert kurtosis_at(tracks, x, np.zeros(0, int), 0).shape == (0,)
    assert np.isnan(kurtosis_at(tracks, x, 0, 50).item())        # no power at all


@pytest.mark.gpu
@pytest.mark.parametrize('n_width', [1, 4])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
def test_ranked_maximum(rng, wide, variant, n_width):
    """Above the threshold the weighted S/N decides; below it, the S/N."""
    x = rng.normal(size=(16, 800)).astype('f4')
    x[:, 300:340] += 3
    widths = tuple(2**i for i in range(n_width))
    rank = rng.uniform(0.2, 1, wide.n_mask).astype('f4')
    threshold = 4.0
    padded = brute_force(wide, np.pad(x, ((0, 0), (0, widths[-1]))))
    # Samples beyond the data are zero, and masks that start there still see the end of the data
    snr = np.stack([sum(padded[:, k:k + 800] for k in range(w)) for w in widths], axis=1)
    snr /= boxcar_norms(wide, widths)[:, :, None]
    key = np.where(snr > threshold, snr * rank[:, None, None], snr - threshold).reshape(-1, 800)
    best = key.argmax(axis=0)
    plan = plan_masks(wide, 800, output='max', widths=widths, tuning={'variant': variant}, rank=rank,
                      rank_threshold=threshold)
    result = plan(cp.asarray(x))
    np.testing.assert_allclose(result.snr.get(), snr.reshape(-1, 800)[best, np.arange(800)], atol=1e-4)
    assert np.mean(result.mask.get() == best // n_width) > 0.99      # ties may go either way
    assert (result.snr.get() > threshold).any() and (result.snr.get() < threshold).any()


@pytest.mark.gpu
def test_best_masks_with_boxcars(rng, tracks):
    """The SK of a result follows its boxcar as well as its mask."""
    x, offset, row = noise(rng, 16, 300)
    x[:, 150:154] += 3
    widths = (1, 2, 4)
    plan = plan_masks(tracks, 300, output='max', widths=widths, flags='estimate')
    data = cp.asarray(x)
    result = plan(data)
    sk = plan.kurtosis(data, result, n_acc=N_ACC, shift_offset=offset, row_offset=row).get()
    mask, width = result.mask.get(), result.width.get()
    assert set(width) == {0, 1, 2}
    for i, w in enumerate(widths):
        expected = kurtosis(tracks, x, N_ACC, offset, row, w)
        at = np.flatnonzero(width == i)
        np.testing.assert_allclose(sk[at], expected[mask[at], at], atol=1e-4, rtol=1e-3)
