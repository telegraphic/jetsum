"""Regression tests for bug fixes across jetsum."""
import numpy as np
import pytest

from jetsum.bank import MaskBank
from jetsum.gpu import cp
from jetsum.lorentzian import LorentzianPlan
from jetsum.narrowband import NarrowbandConfig
from jetsum.plan import EsamPlan
from jetsum.signals import Sweeps, greedy_prune_ordered


def _simple_bank(n_row: int = 8) -> MaskBank:
    starts = np.zeros((3, n_row), dtype=np.int64)
    starts[1] = np.arange(n_row)
    starts[2] = -np.arange(n_row)
    return MaskBank.from_tracks(starts, np.ones_like(starts))


# ------------------------------------------------------------------ CPU validation
def test_greedy_prune_ordered_empty():
    empty = Sweeps(np.zeros((0, 4)), np.zeros((0, 4)))
    bank = MaskBank.from_tracks(np.zeros((0, 4), dtype=np.int64), np.zeros((0, 4), dtype=np.int64))
    kept = greedy_prune_ordered(empty, bank, threshold=0.9)
    assert kept.size == 0


@pytest.mark.parametrize('period', [0.0, -5.0, float('nan'), float('inf')])
def test_narrowband_config_rejects_invalid_pulse_period(period):
    with pytest.raises(ValueError, match='pulse_period'):
        NarrowbandConfig(n_time=8, tsamp=1.0, foff=-1.0, pulse_period=period)


@pytest.mark.parametrize('phases', [0, -2])
def test_narrowband_config_rejects_invalid_pulse_phases(phases):
    with pytest.raises(ValueError, match='pulse_phases'):
        NarrowbandConfig(n_time=8, tsamp=1.0, foff=-1.0, pulse_period=10.0, pulse_phases=phases)


# ------------------------------------------------------------------ GPU plans and kernels
@pytest.mark.gpu
def test_esam_reduce_handles_block_gt_1024():
    """Tuning(block=2048, unroll=2) has 1024 threads for esam_search and must not exceed 1024 in esam_reduce."""
    bank = _simple_bank()
    x = cp.random.default_rng(0).standard_normal((8, 4096)).astype(cp.float32)
    with EsamPlan(bank, 4096, output='max', flags='estimate',
                  tuning={'variant': 'direct', 'block': 2048, 'unroll': 2}) as plan:
        res = plan(x)
    with EsamPlan(bank, 4096, output='max', flags='estimate') as ref_plan:
        ref = ref_plan(x)
    cp.testing.assert_allclose(res.snr, ref.snr, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_lorentzian_correction_small_min_valid_no_nan():
    """min_valid <= 1e-5 must not produce inf/NaN where fraction == 0."""
    bank = _simple_bank()
    x = cp.zeros((8, 256), dtype=cp.float32)
    valid = cp.zeros((8, 256), dtype=cp.bool_)
    with LorentzianPlan(bank, 256, widths=(1, 3), output='both', flags='estimate') as plan:
        res = plan(x, valid=valid, min_valid=1e-6)
    assert bool(cp.all(cp.isfinite(res.narrow.snr)))
    assert bool(cp.all(cp.isfinite(res.wide.snr)))
    assert float(cp.max(cp.abs(res.wide.snr))) == 0.0


@pytest.mark.gpu
def test_lorentzian_rejects_all_zero_kernel():
    bank = _simple_bank()
    with pytest.raises(ValueError, match='positive L2 norm'):
        LorentzianPlan(bank, 256, kernels=[np.zeros(5, dtype=np.float32)], flags='estimate')


@pytest.mark.gpu
def test_lorentzian_validates_min_valid_even_when_valid_is_none():
    bank = _simple_bank()
    x = cp.zeros((8, 256), dtype=cp.float32)
    x[0, 10] = cp.nan
    with LorentzianPlan(bank, 256, widths=(1, 3), output='both', flags='estimate') as plan:
        with pytest.raises(ValueError, match='min_valid'):
            plan(x, min_valid=0.0)


@pytest.mark.gpu
def test_esam_plan_rejects_empty_steps_and_nonpositive_tile():
    bank = _simple_bank()
    with pytest.raises(ValueError, match='steps'):
        EsamPlan(bank, 256, steps=[], flags='estimate')
    with pytest.raises(ValueError, match='tile'):
        EsamPlan(bank, 256, tile=0, flags='estimate')
    with pytest.raises(ValueError, match='tile'):
        EsamPlan(bank, 256, tile=-16, flags='estimate')


@pytest.mark.gpu
def test_esam_plan_kurtosis_rejects_noncontiguous_shift_axis():
    bank = _simple_bank()
    x = cp.asfortranarray(cp.ones((8, 128), dtype=cp.float32))
    with EsamPlan(bank, 128, output='plane', flags='estimate') as plan:
        with pytest.raises(ValueError, match='contiguous'):
            plan.kurtosis(x)


@pytest.mark.gpu
def test_esam_plan_sanitizes_nonfinite_samples():
    """A single NaN or Inf sample does not poison a signal in EsamPlan."""
    bank = _simple_bank()
    x = cp.zeros((8, 256), dtype=cp.float32)
    x[:, 100] = 5.0
    x[2, 100] = cp.nan
    x[3, 101] = cp.inf
    with EsamPlan(bank, 256, output='max', normalize=True, flags='estimate') as plan:
        res = plan(x)
    assert bool(cp.all(cp.isfinite(res.snr)))
    # 7 finite samples of value 5.0 -> S/N = 35 / sqrt(7)
    assert float(res.snr[100]) == pytest.approx(35.0 / np.sqrt(7.0), rel=1e-4)
