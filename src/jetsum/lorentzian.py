"""Lorentzian matched-filter bank for spectrally broadened drifting signals.

Implements the multi-width Lorentzian template bank of ``bliss-broadened-signals`` on top of
``EsamPlan``, with exact noise normalization that accounts for the channel-to-channel correlation
introduced by drift-smearing masks.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .bank import MaskBank
from .gpu import cp, require_cupy
from .plan import EsamPlan, JointResult, LorentzianResult, SearchResult, _free_memory

#: Default Lorentzian FWHM bank in channels (matching bliss-broadened-signals).
DEFAULT_LORENTZIAN_WIDTHS: tuple[int, ...] = (1, 3, 8, 20, 50, 120)

MIN_CHUNK = 4096
DEFAULT_MAX_CHUNK = 65536

#: A float32 FFT spreads a rounding error of about 1e-7 of the largest values over its whole chunk. Above this
#: ratio of a row's L2 norm to the 25th percentile of the steps between neighbours (about half the noise),
#: the chunk is filtered in float64 instead, which keeps the error in S/N below about 0.01.
PRECISE_RATIO = 3e5


def _next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def effective_width(kernel: np.ndarray) -> float:
    """Effective width ``1 / sum((k / sum(k))**2)`` of a non-negative 1-D kernel, in samples."""
    k = np.asarray(kernel, dtype=np.float64)
    total = float(k.sum())
    if total <= 0.0:
        raise ValueError("kernel sum must be positive")
    p = k / total
    return float(1.0 / np.sum(p * p))


def lorentzian_kernel(width: float, *, max_half: int = 16384, min_half: int = 32,
                      support_scale: float = 8.0) -> np.ndarray:
    """Unit-L2 Lorentzian matched-filter kernel with FWHM ``width`` channels.

    Evaluates ``1 / (1 + (2 * x / width) ** 2)`` on integer channel offsets ``-half .. +half``,
    where ``half = clamp(round(support_scale * eff), min_half, max_half)`` and ``eff`` is the
    effective width of the profile. The kernel is symmetric and has odd length ``2 * half + 1``.

    Args:
        width (float): Lorentzian full width at half maximum (FWHM), in channels (must be > 0).
        max_half (int): Maximum half-support in channels (default 16384).
        min_half (int): Minimum half-support in channels (default 32).
        support_scale (float): Half-support in units of the effective width (default 8.0).

    Returns:
        np.ndarray: 1-D float32 array of odd length with unit L2 norm.
    """
    width = float(width)
    if width <= 0.0 or not np.isfinite(width):
        raise ValueError("width must be a finite positive number")
    if min_half < 0 or max_half < min_half:
        raise ValueError("must have 0 <= min_half <= max_half")
    if support_scale <= 0.0:
        raise ValueError("support_scale must be positive")

    # Estimate effective width on [-max_half, max_half] to pick the truncation half-width
    x_ref = np.arange(-max_half, max_half + 1, dtype=np.float64)
    p_ref = 1.0 / (1.0 + (2.0 * x_ref / width) ** 2)
    eff = effective_width(p_ref)
    half = int(min(max_half, max(min_half, round(support_scale * eff))))

    x = np.arange(-half, half + 1, dtype=np.float64)
    k = 1.0 / (1.0 + (2.0 * x / width) ** 2)
    k /= np.sqrt(np.sum(k * k))
    return k.astype(np.float32)


def lorentzian_bank(widths: Sequence[float] = DEFAULT_LORENTZIAN_WIDTHS,
                    **kwargs) -> tuple[np.ndarray, ...]:
    """Build a bank of unit-L2 Lorentzian kernels for the requested FWHM widths.

    Args:
        widths (sequence of float): Positive FWHM widths in channels.
        **kwargs: Passed to ``lorentzian_kernel``.

    Returns:
        tuple of np.ndarray: One float32 kernel per width, in the same order.
    """
    if len(widths) == 0:
        raise ValueError("widths must be non-empty")
    return tuple(lorentzian_kernel(w, **kwargs) for w in widths)


def filter_norms(bank: MaskBank, kernels: Sequence[np.ndarray]) -> np.ndarray:
    """Exact noise standard deviation of each mask after 1-D convolution with each filter kernel.

    Convolving a mask's dedoppler row along the shift axis with a 1-D filter ``h`` is equivalent
    to replacing each per-slice smearing kernel ``k`` in the mask by ``k * h``. For unit-variance
    white noise in the input data, the variance of the convolved output is therefore the sum of
    ``||k * h||_2^2`` over all slices of the mask. This accounts exactly for the channel
    correlation introduced by drift smearing.

    Args:
        bank (MaskBank): Mask bank describing the drift/smearing tracks.
        kernels (sequence of np.ndarray): 1-D filter kernels applied along the shift axis.

    Returns:
        np.ndarray: float64 array of shape ``(bank.n_mask, len(kernels))``.
    """
    if len(kernels) == 0:
        raise ValueError("kernels must be non-empty")
    out = np.empty((bank.n_mask, len(kernels)), dtype=np.float64)
    bank_kernels = [k.astype(np.float64) for k in bank.kernels]
    for j, h in enumerate(kernels):
        h64 = np.asarray(h, dtype=np.float64)
        if h64.ndim != 1 or h64.size == 0 or not np.all(np.isfinite(h64)):
            raise ValueError(f"kernel {j} must be a non-empty finite 1-D array")
        var = np.array([np.sum(np.convolve(k, h64) ** 2) for k in bank_kernels], dtype=np.float64)
        out[:, j] = np.sqrt(bank._per_kernel(var))
    return out


def lorentzian_convolve_cpu(plane: np.ndarray, kernels: Sequence[np.ndarray],
                            norms: np.ndarray | None = None,
                            width_tol: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU reference for Lorentzian filter-bank reduction over a dedoppler plane.

    Args:
        plane (np.ndarray): Unnormalized dedoppler plane, shape ``(n_mask, n_shift)``.
        kernels (sequence of np.ndarray): Symmetric odd-length 1-D kernels.
        norms (np.ndarray): Optional noise norms of shape ``(n_mask, len(kernels))``.
            Defaults to 1.
        width_tol (float): Pick the narrowest template whose S/N is within this fraction
            of the best S/N at each channel (0 = pure argmax).

    Returns:
        tuple: ``(snr, mask, width_idx)`` arrays of length ``n_shift``.
    """
    plane = np.asarray(plane, dtype=np.float64)
    n_mask, n_shift = plane.shape
    n_w = len(kernels)
    if norms is None:
        norms = np.ones((n_mask, n_w), dtype=np.float64)

    s_all = np.empty((n_w, n_shift), dtype=np.float64)
    m_all = np.empty((n_w, n_shift), dtype=np.int32)
    for wi, k in enumerate(kernels):
        k64 = np.asarray(k, dtype=np.float64)
        conv = np.empty_like(plane)
        half = k64.size // 2
        for m in range(n_mask):
            # not mode='same', which returns the kernel's length when that exceeds the data's
            conv[m] = np.convolve(plane[m], k64)[half:half + n_shift]
        snr_w = conv / norms[:, wi:wi + 1]
        m_w = np.argmax(snr_w, axis=0).astype(np.int32)
        s_all[wi] = snr_w[m_w, np.arange(n_shift)]
        m_all[wi] = m_w

    if width_tol > 0.0:
        best_val = s_all.max(axis=0)
        thresh = np.where(best_val > 0.0, best_val * (1.0 - width_tol), best_val)
        best_wi = np.argmax(s_all >= thresh[None, :], axis=0).astype(np.int32)
    else:
        best_wi = np.argmax(s_all, axis=0).astype(np.int32)

    cols = np.arange(n_shift)
    return s_all[best_wi, cols].astype(np.float32), m_all[best_wi, cols], best_wi


class LorentzianPlan:
    """GPU plan that evaluates a mask bank and convolves each drift row with a Lorentzian bank.

    Executes in frequency chunks with overlap halos so the full ``(n_mask, n_batch, n_shift)``
    plane is never materialized in GPU memory. Each chunk computes the forward ``rfft`` of the
    dedoppler plane once and reuses it for all template widths, normalizing every ``(mask, width)``
    by its exact ``filter_norms`` value.

    Attributes:
        bank (MaskBank): Drift/smearing mask bank.
        widths (tuple): Nominal FWHM widths of the templates, in channels.
        kernels (tuple of np.ndarray): 1-D float32 kernels on the host.
        norms (np.ndarray): Exact noise standard deviations, shape ``(n_mask, len(widths))``.
        output (str): ``'max'`` or ``'both'``.
        width_tol (float): Narrowest-template tolerance in ``[0, 1)``.
        rank (cp.ndarray or None): Per-mask ranking weights for the narrow (single-channel) output.
        rank_threshold (float): S/N threshold above which ``rank`` applies.
    """

    def __init__(self, bank: MaskBank, n_shift: int, n_batch: int | None = None, *,
                 widths: Sequence[int | float] | None = None,
                 kernels: Sequence[np.ndarray] | None = None,
                 dtype: str = 'float32', output: str = 'both', normalize: bool = True,
                 flags: str = 'estimate', rank: np.ndarray | None = None,
                 rank_threshold: float = 10.0, width_tol: float = 0.03,
                 chunk: int | None = None, max_workspace: int | None = None):
        require_cupy('LorentzianPlan')
        if output not in ('max', 'both'):
            raise ValueError("output must be 'max' or 'both'")
        if not 0.0 <= float(width_tol) < 1.0:
            raise ValueError("width_tol must be in [0, 1)")
        if n_shift < 1:
            raise ValueError("n_shift must be at least 1")

        if kernels is None:
            raw_widths = [float(w) for w in (DEFAULT_LORENTZIAN_WIDTHS if widths is None else widths)]
            if not raw_widths or any(w <= 0 or not np.isfinite(w) for w in raw_widths):
                raise ValueError("widths must be a non-empty sequence of positive finite numbers")
            if len(set(raw_widths)) != len(raw_widths) or raw_widths != sorted(raw_widths):
                raise ValueError("widths must be strictly increasing")
            # Preserve integer type when all widths are whole numbers
            self.widths: tuple[int | float, ...] = tuple(
                int(w) if float(w).is_integer() else float(w) for w in raw_widths
            )
            self.kernels = lorentzian_bank(self.widths)
        else:
            self.kernels = tuple(np.asarray(k, dtype=np.float32) for k in kernels)
            if not self.kernels:
                raise ValueError("kernels must be non-empty")
            for i, k in enumerate(self.kernels):
                if k.ndim != 1 or k.size == 0 or k.size % 2 == 0 or not np.all(np.isfinite(k)):
                    raise ValueError(f"kernel {i} must be a non-empty odd-length finite 1-D array")
                if not float(np.sum(k.astype(np.float64) ** 2)) > 0.0:
                    raise ValueError(f"kernel {i} must have a positive L2 norm")
            if widths is None:
                self.widths = tuple(range(1, len(self.kernels) + 1))
            elif len(widths) != len(self.kernels):
                raise ValueError(f"widths ({len(widths)}) and kernels ({len(self.kernels)}) must have the same length")
            else:
                self.widths = tuple(widths)

        if rank is not None:
            if output == 'max':
                raise ValueError("rank applies only to the single-channel narrow output (use output='both')")
            rank_arr = np.asarray(rank, dtype=np.float32)
            if rank_arr.shape != (bank.n_mask,) or not np.all(np.isfinite(rank_arr)) or rank_arr.min() <= 0:
                raise ValueError(f"rank must hold a positive weight for each of the {bank.n_mask} masks")
            if rank_threshold < 0:
                raise ValueError("rank_threshold must not be negative")
            self.rank: cp.ndarray | None = cp.asarray(rank_arr)
        else:
            self.rank = None

        self.bank = bank
        self.dtype = np.dtype(dtype).name
        self.output = output
        self.normalize = bool(normalize)
        self.n_shift = int(n_shift)
        self.has_batch = n_batch is not None
        self.n_batch = 1 if n_batch is None else int(n_batch)
        self.rank_threshold = float(rank_threshold)
        self.width_tol = float(width_tol)
        self._destroyed = False

        # Exact noise standard deviations for every (mask, template)
        self.norms = filter_norms(bank, self.kernels)
        inv_norms = (1.0 / self.norms) if self.normalize else np.ones_like(self.norms)
        self._inv_norms = cp.asarray(inv_norms, dtype=cp.float32)
        inv_bank = (1.0 / bank.norm) if self.normalize else np.ones(bank.n_mask, dtype=np.float64)
        self._inv_bank_norm = cp.asarray(inv_bank, dtype=cp.float32)

        self._half = tuple(k.size // 2 for k in self.kernels)
        self._halo = max(self._half)

        # Bank extent margins needed so every chunk's dedoppler plane matches mode='same' on the full gulp
        ext_lo, ext_hi = bank.extent
        self._pad_l = max(0, -ext_lo)
        self._pad_r = max(0, ext_hi - 1)

        # Choose chunk size to stay well within GPU memory budget
        budget = max_workspace or int(min(0.4 * _free_memory(), 2 * 2**30))
        self.chunk = self._choose_chunk(chunk, budget)
        self._plane_len = self.chunk + 2 * self._halo
        self._in_len = self._plane_len + self._pad_l + self._pad_r
        self._n_fft = _next_pow2(self._plane_len + 2 * self._halo)

        # Inner ESAM plan produces the unnormalized dedoppler plane for one chunk and one batch element
        self._esam = EsamPlan(
            bank, self._in_len, None, dtype=self.dtype, output='plane',
            normalize=False, mode='valid', flags=flags, max_workspace=budget,
        )
        assert self._esam.n_out == self._plane_len

        # Precompute frequency-domain kernels and reusable chunk buffers
        self._fk = [cp.fft.rfft(cp.asarray(k, dtype=cp.float32), n=self._n_fft) for k in self.kernels]
        self._plane_buf = cp.empty((bank.n_mask, self._plane_len), dtype=cp.float32)
        self._in_buf = cp.empty((bank.n_row, self._in_len), dtype=self.dtype)
        self._count_buf = self._fk2 = None              # workspace for a validity mask, made on first use
        self._fk64 = None                               # kernels in double precision, made on first use

    def _choose_chunk(self, chunk: int | None, budget: int) -> int:
        if chunk is not None:
            chunk = int(chunk)
            if chunk < 1:
                raise ValueError("chunk must be positive")
            return min(chunk, self.n_shift)
        # Estimate peak chunk memory: plane + complex64 rfft + irfft scratch (~20 * n_mask * n_fft bytes)
        target = min(DEFAULT_MAX_CHUNK, self.n_shift)
        while target > MIN_CHUNK:
            n_fft = _next_pow2(target + 4 * self._halo)
            est_bytes = 20 * self.bank.n_mask * n_fft
            if est_bytes <= budget:
                break
            target //= 2
        return max(1, min(target, self.n_shift))

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Shape of the input data: ``(n_row, n_shift)`` or ``(n_row, n_batch, n_shift)``."""
        return (self.bank.n_row, *((self.n_batch,) if self.has_batch else ()), self.n_shift)

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape of each array in ``SearchResult``."""
        return ((self.n_batch, self.n_shift) if self.has_batch else (self.n_shift,))

    @property
    def workspace_bytes(self) -> int:
        """GPU memory held by the plan, including the inner ``EsamPlan`` and chunk buffers."""
        self._check_alive()
        arrays = [self._plane_buf, self._in_buf, self._inv_norms, self._inv_bank_norm, *self._fk]
        if self.rank is not None:
            arrays.append(self.rank)
        if self._count_buf is not None:
            arrays += [self._count_buf, *self._fk2]
        if self._fk64 is not None:
            arrays += self._fk64
        return self._esam.workspace_bytes + sum(a.nbytes for a in arrays)

    def destroy(self) -> None:
        """Release GPU memory held by the plan."""
        if self._esam is not None:
            self._esam.destroy()
        self._esam = None
        self._plane_buf = self._in_buf = self._inv_norms = self._inv_bank_norm = self.rank = None
        self._fk = self._fk2 = self._fk64 = self._count_buf = None
        self._destroyed = True

    def _check_alive(self) -> None:
        if self._destroyed:
            raise RuntimeError("this plan has been destroyed")

    def __enter__(self) -> LorentzianPlan:
        return self

    def __exit__(self, *exc) -> None:
        self.destroy()

    def _slice_input(self, x_2d: cp.ndarray, in_start: int) -> cp.ndarray:
        """Return a contiguous ``(n_row, in_len)`` array for ``x_2d[:, in_start : in_start + in_len]``."""
        in_stop = in_start + self._in_len
        if in_start >= 0 and in_stop <= self.n_shift:
            return x_2d[:, in_start:in_stop]
        self._in_buf.fill(0)
        src_lo = max(0, in_start)
        src_hi = min(self.n_shift, in_stop)
        if src_hi > src_lo:
            dst_lo = src_lo - in_start
            self._in_buf[:, dst_lo:dst_lo + (src_hi - src_lo)] = x_2d[:, src_lo:src_hi]
        return self._in_buf

    def _chunk_plane(self, x_2d: cp.ndarray, lo: int, out: cp.ndarray) -> None:
        """Write the mask sums at shifts ``[lo, lo + plane_len)`` to ``out``; shifts outside the data give 0."""
        self._esam(self._slice_input(x_2d, lo - self._pad_l), out=out)
        if lo < 0:
            out[:, :-lo] = 0
        if lo + self._plane_len > self.n_shift:
            out[:, self.n_shift - lo:] = 0

    def _incomplete_chunks(self, valid: cp.ndarray) -> np.ndarray:
        """Whether each chunk reads a sample that is not valid, or outside the data, shape (n_batch, n_chunk)."""
        first = np.arange(0, self.n_shift, self.chunk) - self._halo - self._pad_l
        stop = first + self._in_len
        bad = cp.zeros((self.n_batch, self.n_shift + 1), dtype=cp.int32)
        gaps = ~valid.all(axis=0)
        cp.cumsum(gaps if self.has_batch else gaps[None], axis=1, out=bad[:, 1:])
        inside = [cp.asarray(np.clip(a, 0, self.n_shift)) for a in (first, stop)]
        return (first < 0) | (stop > self.n_shift) | (bad[:, inside[1]] > bad[:, inside[0]]).get()

    def _needs_double(self) -> bool:
        """Whether the plane of the current chunk is too strong for float32 FFTs (see ``PRECISE_RATIO``)."""
        plane, scale = self._plane_buf, self._inv_bank_norm[:, None]
        # Steps between neighbours in a sample of the plane; the zeros of blanked data and padding do not count
        rows = slice(None, None, max(1, self.bank.n_mask // 8))
        step = cp.abs(cp.diff(plane[rows], axis=1)[:, ::8] * scale[rows]).ravel()
        step = step[step > 0]
        if step.size == 0:
            return False
        strongest = float((cp.linalg.norm(plane, axis=1) * self._inv_bank_norm).max())
        return strongest > PRECISE_RATIO * float(cp.percentile(step, 25))

    @staticmethod
    def _correction(fraction: cp.ndarray, min_valid: float) -> cp.ndarray:
        """Factor from the S/N for the full noise to that for the given fraction of its variance."""
        fraction = cp.minimum(fraction, 1.0)
        # The FFT leaves an error of about 1e-6 in the fraction; require fraction > 0 so min_valid <= 1e-5
        # never divides by zero or sqrt of a negative rounding residual
        enough = (fraction > 0) & (fraction >= min_valid - 1e-5)
        return cp.where(enough, 1 / cp.sqrt(cp.where(enough, fraction, 1.0)), 0.0).astype(cp.float32)

    def execute(self, x: cp.ndarray, valid: cp.ndarray | None = None,
                min_valid: float = 0.5) -> SearchResult | JointResult:
        """Evaluate the mask bank and Lorentzian filter bank on one block of data.

        With binary masks, samples that are not finite are left out as if ``valid`` marked them. The
        filters are applied by FFT, which would otherwise spread them over a whole chunk.

        Args:
            x (cp.ndarray): Input data of shape ``input_shape`` and dtype ``self.dtype``.
            valid (cp.ndarray): Optional boolean array of shape ``input_shape``, for normalized
                searches with binary masks: False marks samples to leave out, which must be zero in
                ``x``. Each S/N is then divided by the noise of the valid samples alone before the best
                mask and template are chosen, also at the edges of the data. This is exact for masks of
                one sample per slice. For wider ones the template weights are taken as constant over
                the width of the mask. Chunks with missing samples take about twice as long.
            min_valid (float): Smallest fraction of the noise variance of a filter that must fall on
                valid samples. Filters with less give 0.

        Returns:
            SearchResult or JointResult: For ``output='max'``, the best ``(mask, width_idx)``
            at each channel. For ``output='both'``, ``JointResult(narrow, wide)`` where
            ``narrow`` is the un-convolved single-channel best trial (ranked by ``self.rank``
            above ``self.rank_threshold``) and ``wide`` is the Lorentzian-bank result.
        """
        self._check_alive()
        if not isinstance(x, cp.ndarray):
            raise TypeError("x must be a CuPy array: use cupy.asarray to copy it to the GPU")
        if x.shape != self.input_shape or x.dtype.name != self.dtype:
            raise ValueError(f"the plan is for {self.dtype} data of shape {self.input_shape}, "
                             f"got {x.dtype} {x.shape}")
        if x.strides[-1] != x.itemsize and self.n_shift > 1:
            raise ValueError("the shift axis (last axis) must be contiguous: use cupy.ascontiguousarray")
        if not 0 < min_valid <= 1:
            raise ValueError("min_valid must be in (0, 1]")
        can_correct = self.normalize and self.bank.is_binary
        if valid is not None:
            if not can_correct:
                raise ValueError("valid needs a normalized search with binary masks")
            if not isinstance(valid, cp.ndarray) or valid.shape != self.input_shape or valid.dtype != bool:
                raise ValueError(f"valid must be a boolean CuPy array of shape {self.input_shape}")
        if x.dtype.kind == 'f':
            finite = cp.isfinite(x)
            if not bool(finite.all()):
                x = cp.where(finite, x, x.dtype.type(0))
                if can_correct:
                    valid = finite if valid is None else valid & finite
        counts = None
        if valid is not None:
            incomplete = self._incomplete_chunks(valid)
            if incomplete.any():
                counts = cp.ascontiguousarray(valid, dtype=self.dtype)
                n_cells = cp.asarray(self.bank.n_cells, dtype=cp.float32)[:, None]
                if self._count_buf is None:
                    self._count_buf = cp.empty_like(self._plane_buf)
                    # Noise variance of each template, as a function of the channel it comes from
                    self._fk2 = [cp.fft.rfft(cp.asarray(k.astype(np.float64)**2 / np.sum(k.astype(np.float64)**2),
                                                        dtype=cp.float32), n=self._n_fft) for k in self.kernels]

        shape_2d = (self.n_batch, self.n_shift)
        wide_snr = cp.empty(shape_2d, dtype=cp.float32)
        wide_mask = cp.empty(shape_2d, dtype=cp.int32)
        wide_width = cp.empty(shape_2d, dtype=cp.int32)
        if self.output == 'both':
            narrow_snr = cp.empty(shape_2d, dtype=cp.float32)
            narrow_mask = cp.empty(shape_2d, dtype=cp.int32)
            narrow_width = cp.zeros(shape_2d, dtype=cp.int32)

        n_w = len(self.kernels)
        halo = self._halo
        n_fft = self._n_fft

        for b in range(self.n_batch):
            x_2d = x[:, b, :] if self.has_batch else x
            for i_chunk, c in enumerate(range(0, self.n_shift, self.chunk)):
                c1 = min(c + self.chunk, self.n_shift)
                w_here = c1 - c
                lo = c - halo

                # 1. Dedoppler plane of the chunk and its halos, with exact full-gulp boundary semantics,
                # and the fraction of the samples of each mask that are valid
                self._chunk_plane(x_2d, lo, self._plane_buf)
                correct = counts is not None and bool(incomplete[b, i_chunk])
                if correct:
                    self._chunk_plane(counts[:, b, :] if self.has_batch else counts, lo, self._count_buf)
                    self._count_buf /= n_cells

                # 2. Narrow (un-convolved single-channel) result for output='both'
                if self.output == 'both':
                    raw_snr = self._plane_buf[:, halo:halo + w_here] * self._inv_bank_norm[:, None]
                    if correct:
                        raw_snr *= self._correction(self._count_buf[:, halo:halo + w_here], min_valid)
                    if self.rank is not None:
                        thr = cp.float32(self.rank_threshold)
                        key = cp.where(raw_snr > thr, raw_snr * self.rank[:, None], raw_snr - thr)
                        nm = cp.argmax(key, axis=0).astype(cp.int32)
                    else:
                        nm = cp.argmax(raw_snr, axis=0).astype(cp.int32)
                    narrow_mask[b, c:c1] = nm
                    narrow_snr[b, c:c1] = cp.take_along_axis(raw_snr, nm[None, :], axis=0)[0]

                # 3. Single forward FFT per chunk, reused across all Lorentzian widths. A chunk with very
                # strong samples is done in double precision, a few masks at a time to save memory
                precise = self._needs_double()
                if precise and self._fk64 is None:
                    self._fk64 = [cp.fft.rfft(cp.asarray(k, dtype=cp.float64), n=n_fft) for k in self.kernels]
                fk = self._fk64 if precise else self._fk
                n_mask = self.bank.n_mask
                step = max(1, n_mask // 4) if precise else n_mask
                s_all = cp.empty((n_w, w_here), dtype=cp.float32)
                m_all = cp.empty((n_w, w_here), dtype=cp.int32)
                for first in range(0, n_mask, step):
                    rows = slice(first, first + step)
                    plane = self._plane_buf[rows]
                    F = cp.fft.rfft(plane.astype(cp.float64) if precise else plane, n=n_fft, axis=-1)
                    F_count = cp.fft.rfft(self._count_buf[rows], n=n_fft, axis=-1) if correct else None
                    for wi, (fk_w, h_w) in enumerate(zip(fk, self._half)):
                        start = halo + h_w
                        conv = cp.fft.irfft(F * fk_w[None, :], n=n_fft, axis=-1)[:, start:start + w_here]
                        snr_w = conv.astype(cp.float32, copy=False) * self._inv_norms[rows, wi:wi + 1]
                        if correct:
                            # The valid noise variance is a convolution too, with the squared template
                            fraction = cp.fft.irfft(F_count * self._fk2[wi][None, :], n=n_fft, axis=-1)
                            snr_w *= self._correction(fraction[:, start:start + w_here], min_valid)
                        mw = cp.argmax(snr_w, axis=0).astype(cp.int32)
                        best = cp.take_along_axis(snr_w, mw[None, :], axis=0)[0]
                        if first:
                            better = best > s_all[wi]
                            best = cp.where(better, best, s_all[wi])
                            mw = cp.where(better, mw + first, m_all[wi])
                        else:
                            mw += first
                        s_all[wi], m_all[wi] = best, mw
                    del F, F_count

                # 4. Select best width (narrowest within width_tol of max, or pure argmax)
                if self.width_tol > 0.0 and n_w > 1:
                    best_val = s_all.max(axis=0)
                    thresh = cp.where(best_val > 0.0, best_val * cp.float32(1.0 - self.width_tol), best_val)
                    best_wi = cp.argmax(s_all >= thresh[None, :], axis=0).astype(cp.int32)
                else:
                    best_wi = cp.argmax(s_all, axis=0).astype(cp.int32)

                wide_width[b, c:c1] = best_wi
                wide_snr[b, c:c1] = cp.take_along_axis(s_all, best_wi[None, :], axis=0)[0]
                wide_mask[b, c:c1] = cp.take_along_axis(m_all, best_wi[None, :], axis=0)[0]

        if not self.has_batch:
            wide = LorentzianResult(wide_snr[0], wide_mask[0], wide_width[0])
            if self.output == 'max':
                return wide
            narrow = SearchResult(narrow_snr[0], narrow_mask[0], narrow_width[0])
            return JointResult(narrow=narrow, wide=wide)

        wide = LorentzianResult(wide_snr, wide_mask, wide_width)
        if self.output == 'max':
            return wide
        narrow = SearchResult(narrow_snr, narrow_mask, narrow_width)
        return JointResult(narrow=narrow, wide=wide)

    __call__ = execute

    def describe(self) -> str:
        """Human-readable account of the Lorentzian filter-bank plan."""
        self._check_alive()
        return (f"LorentzianPlan: {self.bank.n_mask} masks x {len(self.widths)} widths {self.widths}, "
                f"data {self.input_shape} {self.dtype}, output {self.output} {self.output_shape}, "
                f"chunk {self.chunk}, halo {self._halo}, n_fft {self._n_fft}, "
                f"width_tol {self.width_tol:g}, workspace {self.workspace_bytes / 2**20:.1f} MiB")

    def __repr__(self) -> str:
        if self._destroyed:
            return "<LorentzianPlan: destroyed>"
        return (f"<LorentzianPlan: {self.input_shape} -> {self.output_shape}, "
                f"widths {self.widths}, chunk {self.chunk}>")


def plan_lorentzian(bank: MaskBank, n_shift: int, n_batch: int | None = None, **kwargs) -> LorentzianPlan:
    """Plan a Lorentzian matched-filter bank search on top of a ``MaskBank``.

    Args:
        bank (MaskBank): Drift/smearing mask bank.
        n_shift (int): Samples along the shift (frequency) axis.
        n_batch (int): Optional batch/beam count.
        **kwargs: Passed to ``LorentzianPlan`` (``widths``, ``kernels``, ``output``,
            ``normalize``, ``flags``, ``rank``, ``rank_threshold``, ``width_tol``, ``chunk``,
            ``max_workspace``).

    Returns:
        LorentzianPlan: Call it on each block of data.
    """
    return LorentzianPlan(bank, n_shift, n_batch, **kwargs)
