"""GPU kernels against exact float64 references."""
import numpy as np
import pytest

from jetsam import MaskBank, plan_masks
from jetsam.gpu import cp
from jetsam.plan import DTYPES, boxcar_norms
from jetsam.reference import brute_force
from jetsam.testvectors import kernel_vectors, random_bank

pytestmark = pytest.mark.gpu
VECTORS = kernel_vectors(seed=3)


def assert_close(got, expected, rtol=2e-6):
    got = got.get()
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() <= rtol * max(np.abs(expected).max(), 1)


@pytest.mark.parametrize('variant', ['direct', 'shared'])
@pytest.mark.parametrize('chain', ['brute', 'textbook', 'skip'])
@pytest.mark.parametrize('name', VECTORS)
def test_every_chain_and_variant(name, chain, variant):
    bank, x, expected = VECTORS[name]
    out = plan_masks(bank, x.shape[1], steps=[-1, _out(bank)]).tree.out_level
    steps = {'brute': [-1, out], 'textbook': [-1, *range(max(out - 1, 1)), out],
             'skip': [-1, *range(0, max(out - 1, 1), 2), out]}[chain]
    plan = plan_masks(bank, x.shape[1], dtype=x.dtype.name, steps=steps, tuning={'variant': variant, 'block': 128})
    if variant == 'shared':
        assert 'shared' in {t.variant for t in plan.tunings.values()}
    assert_close(plan(cp.asarray(x)), expected)


def _out(bank):
    return int(np.ceil(np.log2(bank.n_slice))) + 1


@pytest.mark.parametrize('dtype', DTYPES)
def test_input_types(rng, dtype):
    bank = random_bank(rng)
    x = rng.integers(-100 if dtype[0] != 'u' else 0, 100, (bank.n_row, 400)).astype(dtype)
    got = plan_masks(bank, 400, dtype=dtype, flags='estimate')(cp.asarray(x))
    np.testing.assert_array_equal(got.get(), brute_force(bank, x))        # small integers are exact in float32


@pytest.mark.parametrize('block, unroll', [(64, 1), (128, 4), (512, 2), (1024, 8)])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
def test_launch_geometries(block, unroll, variant):
    bank, x, expected = VECTORS['binary']
    plan = plan_masks(bank, x.shape[1], steps=[-1, 1, 3, _out(bank)],
                      tuning={'variant': variant, 'block': block, 'unroll': unroll, 'p_tile': 3, 'smem': 11000})
    assert_close(plan(cp.asarray(x)), expected)


@pytest.mark.parametrize('n_shift', [1, 5, 31, 256, 257])
def test_short_data(rng, n_shift):
    """Masks may be longer than the data."""
    bank = random_bank(rng)
    x = rng.normal(size=(bank.n_row, n_shift)).astype('f4')
    assert_close(plan_masks(bank, n_shift)(cp.asarray(x)), brute_force(bank, x))


@pytest.mark.parametrize('tile', [64, 300, 699])
def test_tiling_changes_nothing(tile):
    bank, x, expected = VECTORS['binary']
    plan = plan_masks(bank, x.shape[1], steps=[-1, 2, _out(bank)], tile=tile)
    assert plan.tile == tile
    assert_close(plan(cp.asarray(x)), expected)


def test_batch_and_strided_input(rng):
    bank = random_bank(rng)
    x = rng.normal(size=(5, bank.n_row, 300)).astype('f4')               # beam first
    expected = np.stack([brute_force(bank, b) for b in x], axis=1)
    steps = [-1, 2, _out(bank)]                 # needs workspace, which brute force does not
    plan = plan_masks(bank, 300, 5, steps=steps)
    assert_close(plan(cp.asarray(x).transpose(1, 0, 2)), expected)
    small = plan_masks(bank, 300, 5, steps=steps, max_workspace=2 * plan._tile_bytes(300))
    assert small.batch_chunk < 5
    assert_close(small(cp.asarray(x).transpose(1, 0, 2)), expected)


@pytest.mark.parametrize('n_width', [1, 2, 5, 8])
@pytest.mark.parametrize('variant', ['direct', 'shared'])
def test_search_output(rng, n_width, variant):
    """The fused maximum equals the maximum over explicitly computed, boxcar-filtered planes."""
    bank = random_bank(rng)
    n, widths = 600, tuple(2**i for i in range(n_width))
    x = rng.normal(size=(bank.n_row, 2, n)).astype('f4')
    plan = plan_masks(bank, n, 2, output='max', widths=widths, tile=250, tuning={'variant': variant})
    got = plan(cp.asarray(x))
    norm = boxcar_norms(bank, widths)
    padded = np.pad(x, ((0, 0), (0, 0), (0, widths[-1])))
    for beam in range(2):
        plane = brute_force(bank, padded[:, beam])
        total = np.pad(np.cumsum(plane, axis=1), ((0, 0), (1, 0)))
        cube = np.stack([(total[:, w:w + n] - total[:, :n]) / norm[:, i:i + 1] for i, w in enumerate(widths)], axis=1)
        np.testing.assert_allclose(got.snr[beam].get(), cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)
        picked = cube[got.mask[beam].get(), got.width[beam].get(), np.arange(n)]
        np.testing.assert_allclose(picked, cube.max(axis=(0, 1)), rtol=1e-4, atol=1e-4)


def test_boxcar_norms_match_noise(rng):
    """S/N of pure noise has unit variance for every width, although kernels overlap."""
    bank = random_bank(rng, n_mask=4)
    x = cp.asarray(rng.normal(size=(bank.n_row, 200_000)).astype('f4'))
    plane = plan_masks(bank, 200_000)(x).get()[:, 100:-100].astype(float)
    for i, w in enumerate((1, 4, 16)):
        norm = boxcar_norms(bank, (1, 4, 16))[:, i]
        total = np.pad(np.cumsum(plane, axis=1), ((0, 0), (1, 0)))
        np.testing.assert_allclose((total[:, w:] - total[:, :-w]).std(axis=1) / norm, 1, atol=0.03)


def test_large_offset_does_not_lose_precision(rng):
    """Raw uint8 data have a large mean; the staged running totals must stay exact."""
    bank = MaskBank.from_tracks(rng.integers(0, 50, (30, 16)), rng.integers(5, 40, (30, 16)))
    x = rng.integers(180, 255, (16, 5000)).astype('u1')
    plan = plan_masks(bank, 5000, dtype='uint8', steps=[-1, 2, 5], tuning={'variant': 'shared'})
    np.testing.assert_array_equal(plan(cp.asarray(x)).get(), brute_force(bank, x))
