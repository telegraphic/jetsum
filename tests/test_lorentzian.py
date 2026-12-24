"""Tests for the Lorentzian matched-filter bank (``jetsum.lorentzian``)."""
import numpy as np
import pytest

from jetsum import (DEFAULT_LORENTZIAN_WIDTHS, NarrowbandConfig, NarrowbandSearch, effective_width, filter_norms,
                    lorentzian_bank, lorentzian_kernel, plan_lorentzian, plan_masks)
from jetsum.gpu import cp
from jetsum.lorentzian import lorentzian_convolve_cpu
from jetsum.plan import boxcar_norms

VOYAGER = dict(n_time=16, tsamp=18.253611, foff=-2.7939677)


# ---------------------------------------------------------------- CPU unit tests
def test_lorentzian_kernel_properties():
    for w in DEFAULT_LORENTZIAN_WIDTHS:
        k = lorentzian_kernel(w)
        assert k.dtype == np.float32
        assert k.ndim == 1 and k.size % 2 == 1
        # Symmetric and unit L2 norm
        np.testing.assert_allclose(k, k[::-1], atol=1e-7)
        np.testing.assert_allclose(np.sum(k.astype(np.float64) ** 2), 1.0, rtol=1e-6)
        mid = k.size // 2
        assert k[mid] == k.max()
        # Half-maximum at x = width / 2 (for even widths, exact integer offset)
        if w % 2 == 0:
            np.testing.assert_allclose(k[mid + w // 2] / k[mid], 0.5, rtol=1e-6)
        assert effective_width(k) > 0

    with pytest.raises(ValueError, match='width'):
        lorentzian_kernel(0)
    with pytest.raises(ValueError, match='width'):
        lorentzian_kernel(-3)


def test_lorentzian_bank_default():
    bank = lorentzian_bank()
    assert len(bank) == len(DEFAULT_LORENTZIAN_WIDTHS)
    for k, w in zip(bank, DEFAULT_LORENTZIAN_WIDTHS):
        np.testing.assert_array_equal(k, lorentzian_kernel(w))
    with pytest.raises(ValueError, match='non-empty'):
        lorentzian_bank([])


def test_filter_norms_matches_boxcar_norms():
    """For boxcar kernels, filter_norms equals boxcar_norms to machine precision."""
    for smearing in (False, 'boxcar', 'exact'):
        s = NarrowbandSearch(NarrowbandConfig(max_drift=4.0, plan='stepped', smearing=smearing, **VOYAGER))
        widths = (1, 2, 4, 8, 16)
        kernels = [np.ones(w, dtype=np.float32) for w in widths]
        got = filter_norms(s.bank, kernels)
        ref = boxcar_norms(s.bank, widths)
        np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_filter_norms_accounts_for_smearing_correlation():
    """Unsmeared masks keep unit-L2 norm; smeared high-drift masks have larger noise std."""
    kernels = lorentzian_bank((1, 8, 50))
    unsmeared = NarrowbandSearch(NarrowbandConfig(max_drift=6.0, smearing=False, **VOYAGER))
    norms_u = filter_norms(unsmeared.bank, kernels)
    # Without smearing, unit-L2 filter preserves white-noise variance: norm == bank.norm
    np.testing.assert_allclose(norms_u, np.broadcast_to(unsmeared.bank.norm[:, None], norms_u.shape), rtol=1e-5)

    smeared = NarrowbandSearch(NarrowbandConfig(max_drift=6.0, smearing='boxcar', **VOYAGER))
    norms_s = filter_norms(smeared.bank, kernels)
    # At zero drift (smearing width 1), norm == bank.norm
    zero_row = np.argmin(np.abs(smeared.trials['drift_rate']))
    np.testing.assert_allclose(norms_s[zero_row], smeared.bank.norm[zero_row], rtol=1e-5)
    # At high drift (smearing width > 1), neighbouring channels are correlated so wide filters
    # have strictly larger noise std than bank.norm (fixes bliss-broadened-signals KNOWN_ISSUES #1)
    fast_row = np.argmax(np.abs(smeared.trials['drift_rate']))
    assert norms_s[fast_row, -1] > 1.5 * smeared.bank.norm[fast_row]


def test_filter_norms_white_noise_calibration_cpu(rng):
    """Empirical std of smeared + Lorentzian-filtered white noise equals filter_norms."""
    s = NarrowbandSearch(NarrowbandConfig(max_drift=6.0, smearing='boxcar', **VOYAGER))
    # Pick a high-drift row with significant smearing (d >= 5)
    fast = int(np.argmax(np.abs(s.trials['drift_rate'])))
    sub_bank = s.bank.subset(np.array([fast]))
    kernels = lorentzian_bank((1, 8, 20), max_half=512)
    norms = filter_norms(sub_bank, kernels)[0]

    n_chan = 131072
    x = rng.standard_normal((16, n_chan))
    # Evaluate single mask directly on CPU
    starts, widths = sub_bank.to_tracks()
    row = np.zeros(n_chan, dtype=np.float64)
    for t in range(16):
        st, w = int(starts[0, t]), int(widths[0, t])
        for k in range(w):
            shift = st + k
            if shift >= 0:
                row[:n_chan - shift] += x[t, shift:]
            else:
                row[-shift:] += x[t, :n_chan + shift]

    for j, h in enumerate(kernels):
        conv = np.convolve(row, h.astype(np.float64), mode='same')
        # Exclude edges
        std = conv[2048:-2048].std() / norms[j]
        assert std == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------- GPU tests
@pytest.mark.gpu
@pytest.mark.parametrize('n_batch', [None, 2])
@pytest.mark.parametrize('output', ['max', 'both'])
@pytest.mark.parametrize('width_tol', [0.0, 0.03])
def test_lorentzian_plan_matches_cpu_reference(rng, n_batch, output, width_tol):
    """Multi-chunk GPU LorentzianPlan matches full-plane CPU convolution with zero chunk artifacts."""
    n_chan = 8192
    widths = (1, 3, 8, 20)
    s = NarrowbandSearch(NarrowbandConfig(max_drift=1.5, plan='stepped', smearing='exact', rank='mean', **VOYAGER))
    shape = (16, n_batch, n_chan) if n_batch is not None else (16, n_chan)
    x_np = rng.standard_normal(shape).astype(np.float32)
    # Inject a broadened Lorentzian signal right across a chunk boundary (c = 2048)
    f_grid = np.arange(n_chan, dtype=np.float32)
    prof = 1.0 / (1.0 + (2.0 * (f_grid - 2048.0) / 8.0) ** 2)
    if n_batch is not None:
        x_np[:, 0, :] += 2.0 * prof[None, :]
        x_np[:, 1, 5000] += 8.0
    else:
        x_np += 2.0 * prof[None, :]
    x_gpu = cp.asarray(x_np)

    # Force 4 chunks (chunk=2048) to exercise chunk boundaries and halo overlap
    with s.lorentzian_plan(n_chan, n_batch, widths=widths, output=output,
                           width_tol=width_tol, chunk=2048, flags='estimate') as plan:
        assert plan.workspace_bytes > 0
        assert 'LorentzianPlan' in plan.describe()
        assert 'LorentzianPlan' in repr(plan)
        got = plan(x_gpu)
        kernels = plan.kernels
        norms = plan.norms

    # Reference: full unnormalized plane from EsamPlan, convolved on CPU
    plane_gpu = plan_masks(s.bank, n_chan, n_batch, output='plane', normalize=False, flags='estimate')(x_gpu)
    plane_np = cp.asnumpy(plane_gpu)

    if output == 'both':
        narrow_ref = s.plan(n_chan, n_batch, output='max', widths=(1,), flags='estimate')(x_gpu)
        cp.testing.assert_allclose(got.narrow.snr, narrow_ref.snr, rtol=1e-5, atol=1e-5)
        cp.testing.assert_array_equal(got.narrow.mask, narrow_ref.mask)
        wide = got.wide
    else:
        wide = got

    batches = range(n_batch) if n_batch is not None else [None]
    for b in batches:
        p = plane_np[:, b, :] if b is not None else plane_np
        ref_snr, ref_mask, ref_w = lorentzian_convolve_cpu(p, kernels, norms=norms, width_tol=width_tol)
        got_snr = cp.asnumpy(wide.snr[b] if b is not None else wide.snr)
        got_mask = cp.asnumpy(wide.mask[b] if b is not None else wide.mask)
        got_w = cp.asnumpy(wide.width[b] if b is not None else wide.width)
        np.testing.assert_allclose(got_snr, ref_snr, rtol=1e-4, atol=1e-4)
        # Where SNR is well above noise (no near-ties), winning mask and width agree
        strong = ref_snr > 8.0
        assert strong.sum() >= 5
        np.testing.assert_array_equal(got_mask[strong], ref_mask[strong])
        np.testing.assert_array_equal(got_w[strong], ref_w[strong])


@pytest.mark.gpu
def test_lorentzian_plan_recovers_broadened_drifting_signals(rng):
    """Broadened drifting Lorentzian signals are recovered with higher S/N than single-channel search."""
    n_chan = 16384
    widths = (1, 3, 8, 20, 50)
    s = NarrowbandSearch(NarrowbandConfig(max_drift=2.0, plan='stepped', smearing='exact', rank='mean', **VOYAGER))
    x = rng.standard_normal((16, 1, n_chan)).astype(np.float32)

    # Inject a drifting Lorentzian signal of FWHM = 20 channels at shift = +30 channels
    f = np.arange(n_chan, dtype=np.float32)
    c0, shift, true_w, amp = 8000.0, 30.0, 20.0, 1.5
    for t in range(16):
        ct = c0 + shift * t / 15.0
        x[t, 0, :] += amp / (1.0 + (2.0 * (f - ct) / true_w) ** 2)

    with s.lorentzian_plan(n_chan, 1, widths=widths, output='both', width_tol=0.03, flags='estimate') as plan:
        res = plan(cp.asarray(x))

    narrow_peak = float(res.narrow.snr[0, 7950:8050].max())
    wide_snr = cp.asnumpy(res.wide.snr[0])
    wide_mask = cp.asnumpy(res.wide.mask[0])
    wide_width = cp.asnumpy(res.wide.width[0])

    peak_c = 7950 + int(np.argmax(wide_snr[7950:8050]))
    peak_snr = float(wide_snr[peak_c])
    peak_w = widths[int(wide_width[peak_c])]
    peak_shift = float(s.trials['shift'][int(wide_mask[peak_c])])

    assert abs(peak_c - int(c0)) <= 3
    assert abs(peak_shift - shift) <= 3.0
    assert peak_w == 20
    # Broadened signal gets substantial matched-filter gain over single-channel search (>2x)
    assert peak_snr > 2.0 * narrow_peak
    assert peak_snr > 20.0


@pytest.mark.gpu
def test_lorentzian_plan_high_drift_noise_floor(rng):
    """Exact filter_norms keeps the false-alarm S/N distribution stationary across high drift rates."""
    n_chan = 16384
    s = NarrowbandSearch(NarrowbandConfig(max_drift=6.0, plan='stepped', smearing='boxcar', **VOYAGER))
    x = cp.asarray(rng.standard_normal((16, n_chan)).astype(np.float32))
    with plan_lorentzian(s.bank, n_chan, widths=(1, 8, 50), output='max', width_tol=0.0, flags='estimate') as plan:
        res = plan(x)
    max_snr = float(res.snr[2048:-2048].max())
    # Pure white noise over ~12k channels x ~500 trials x 3 widths: max S/N should be ~4-7, NOT inflated to >15
    assert 3.0 < max_snr < 8.5
