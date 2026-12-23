"""Mask banks and trees, on the CPU."""
import numpy as np
import pytest

from jetsum import EsamTree, MaskBank
from jetsum.reference import brute_force, evaluate_tree
from jetsum.testvectors import random_bank


def test_dense_round_trip(rng):
    bank = random_bank(rng, binary=False)
    again = MaskBank.from_dense([bank.to_dense(m) for m in range(len(bank))], origin=-bank.extent[0])
    x = rng.normal(size=(bank.n_row, 120))
    np.testing.assert_allclose(brute_force(bank, x), brute_force(again, x), atol=1e-12)
    np.testing.assert_allclose(bank.norm, again.norm)


def test_tracks_round_trip(rng):
    """Starts and widths come back as they were given, with zeros where a mask skips a slice."""
    widths = rng.integers(0, 4, (30, 7))
    widths[:, 3] = 2                                              # no mask may be empty
    starts = rng.integers(-20, 20, widths.shape)
    bank = MaskBank.from_tracks(starts, widths)
    got_starts, got_widths = bank.to_tracks()
    np.testing.assert_array_equal(got_widths, widths)
    np.testing.assert_array_equal(got_starts, np.where(widths > 0, starts, 0))
    assert got_starts.dtype == got_widths.dtype == np.int32
    got_starts[:] = 99                                            # copies: the bank does not change
    np.testing.assert_array_equal(bank.to_tracks()[0], np.where(widths > 0, starts, 0))
    np.testing.assert_array_equal(bank.widened(3).to_tracks()[1], np.where(widths > 0, widths + 2, 0))


def test_brute_force_matches_direct_sum(rng):
    """The definition, written out for one mask that is given as an array."""
    mask = rng.integers(0, 3, (5, 9)).astype(float)
    x = rng.normal(size=(5, 40))
    y = brute_force(MaskBank.from_dense([mask]), x)[0]
    padded = np.pad(x, ((0, 0), (0, 9)))
    np.testing.assert_allclose(y, [np.sum(padded[:, b:b + 9] * mask) for b in range(40)])


def test_kernels_are_trimmed_and_merged():
    bank = MaskBank([[0, 5]], [[0, 1]], [np.array([0, 1, 1, 0.]), np.array([1, 1.])])
    assert len(bank.kernels) == 1 and bank.starts.tolist() == [[1, 5]]
    assert bank.extent == (1, 7) and bank.n_cells.tolist() == [4]


@pytest.mark.parametrize('kwargs, message', [
    (dict(starts=[[0]], kernel_id=[[1]], kernels=[np.ones(1)]), 'does not exist'),
    (dict(starts=[[0, 0]], kernel_id=[[0]], kernels=[np.ones(1)]), 'equal 2-D shapes'),
    (dict(starts=[[0]], kernel_id=[[-1]], kernels=[np.ones(1)]), 'non-zero element'),
    (dict(starts=[[0]], kernel_id=[[0]], kernels=[np.array([np.nan])]), 'finite'),
])
def test_invalid_banks(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MaskBank(**kwargs)


@pytest.mark.parametrize('n_slice', [1, 2, 3, 13, 16, 33])
@pytest.mark.parametrize('binary', [True, False])
def test_tree_equals_brute_force(rng, n_slice, binary):
    bank = random_bank(rng, n_mask=20, n_slice=n_slice, binary=binary)
    x = rng.normal(size=(n_slice, 90))
    np.testing.assert_allclose(evaluate_tree(EsamTree(bank), x), brute_force(bank, x), atol=1e-10)


def test_expansions_agree_between_levels(rng):
    """Merging levels must not change which kernels and positions a mask sums."""
    bank = random_bank(rng, n_slice=16)
    tree = EsamTree(bank)
    ids, offs = tree.expand(0, tree.out_level)
    for m in range(len(bank)):
        found = sorted((int(tree.levels[0].first[i]), int(o), int(tree.levels[0].second[i]))
                       for i, o in zip(ids[m], offs[m]) if i >= 0)
        expected = sorted((s, int(bank.starts[m, s]), int(k)) for s, k in enumerate(bank.kernel_id[m]) if k >= 0)
        assert found == expected


def test_every_product_is_unique(rng):
    for level in EsamTree(random_bank(rng, n_mask=100, n_slice=32)).levels:
        rows = np.stack([level.first, level.second, level.offset], axis=1)
        assert len(np.unique(rows, axis=0)) == len(rows)


def test_translated_masks_share_everything():
    starts = np.arange(8)[None, :] + np.arange(50)[:, None]
    tree = EsamTree(MaskBank.from_tracks(starts))
    assert tree.n_products == [8, 4, 2, 1]


def test_comb_lines_share_partial_sums(rng):
    line = random_bank(rng, n_mask=30, n_slice=8, empty=0)
    single, triple = EsamTree(line), EsamTree(MaskBank.stack(line, [0, 100, -100]))
    assert triple.n_products[:4] == single.n_products
    assert triple.op_count() == single.op_count() + 2 * len(line)


def test_matches_upstream_implementation(rng, upstream_esam, upstream_traces, capsys):
    """Same products per level and same output as the code published with the paper."""
    n_chan, n_t = 16, 200
    # Contiguous dispersed tracks, as upstream masks may not have empty channels or gaps
    f = 800 + 16 * np.arange(n_chan + 1.0)
    curve = (f**-2 - f[-1]**-2) / (f[0]**-2 - f[-1]**-2)
    edges = np.floor(np.arange(0, 60)[:, None] * curve + 0.5).astype(int)
    starts, widths = edges[:, 1:], edges[:, :-1] - edges[:, 1:] + 1
    bank = MaskBank.from_tracks(starts, widths)
    reference = upstream_esam.EsamTree(n_chan)
    pids = [reference.get_trace_pid(upstream_traces.mask_to_trace(bank.to_dense(m).astype(float)))
            for m in range(len(bank))]
    tree = EsamTree(bank)
    assert tree.n_products == reference.count_all_pids()

    x = rng.normal(size=(n_chan, n_t))
    ours, theirs = brute_force(bank, x), reference(x)
    # Upstream reports a mask at the start of its first channel, and treats the ends of the data differently
    for m, pid in enumerate(pids):
        first = starts[m, 0]
        np.testing.assert_allclose(ours[m, 0:n_t - 80], theirs[pid, first:first + n_t - 80], atol=1e-10)


def test_paper_operation_counts():
    """Section 4: more than ten times fewer operations than brute force for 1000 trials on 256 channels."""
    from jetsum import DMPlan, frb_preset
    cfg = frb_preset('askap_low', max_delay=0.9995, method='delay', delay_step=1.0, quantise='all', downsample=False)
    tree = EsamTree(DMPlan(cfg).stages[0].bank)
    assert tree.bank.n_mask == 1000
    assert 6e5 < tree.brute_force_op_count() < 9e5
    assert 3e4 < tree.op_count() < 5e4
