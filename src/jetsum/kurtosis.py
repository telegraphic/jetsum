"""Spectral kurtosis (SK) along tracks: hyperseti's de-dopplered spectral kurtosis, ``ddsk``.

A mask sums the power along a track. The SK says how that power is spread over the slices::

    SK = (N n + 1) / (n - 1) * (n sum(y^2) / sum(y)^2 - 1)

where ``y`` is the power in each of the ``n`` slices of the track that lie inside the data,
and ``N`` is the number of spectra accumulated in each ``y``. It is about 1 for noise, near 0
for a steady tone, and large for a signal that is impulsive or modulated, or that the track
follows for only part of the time.

The SK needs the power itself. Searches run on normalized data, ``x = (power - level) / scale``,
so the background is restored first, as ``x + level / scale``.
"""
from __future__ import annotations

import numpy as np

from .bank import EMPTY, MaskBank
from .gpu import cp, require_cupy


def _track_tables(bank: MaskBank) -> tuple[np.ndarray, np.ndarray]:
    """Window length of every slice of every mask, and the mean length over the slices used."""
    if not bank.is_binary:
        raise ValueError("the spectral kurtosis is defined only for binary masks")
    widths = np.append(bank.kernel_len, 0)[bank.kernel_id]
    return widths, widths.sum(axis=1) / (bank.kernel_id != EMPTY).sum(axis=1)


def _offsets(shift_offset, row_offset, n_batch: int, n_row: int, n_shift: int) -> tuple:
    """Offsets as contiguous float32 arrays of shape (n_batch, n_shift) and (n_batch, n_row), or None."""
    out = []
    for name, a, n in (('shift_offset', shift_offset, n_shift), ('row_offset', row_offset, n_row)):
        if a is not None:
            a = cp.atleast_2d(cp.asarray(a, dtype=cp.float32))
            if a.shape not in ((1, n), (n_batch, n)):
                raise ValueError(f"{name} must have shape ({n},) or ({n_batch}, {n}), got {a.shape}")
            a = cp.ascontiguousarray(cp.broadcast_to(a, (n_batch, n)))
        out.append(a)
    return tuple(out)


def kurtosis_at(bank: MaskBank, x: cp.ndarray, mask, shift, batch=0, width=1, *, n_acc: float = 1.0,
                shift_offset=None, row_offset=None) -> cp.ndarray:
    """Spectral kurtosis along chosen tracks, such as those of a list of hits.

    Only the samples on the tracks are read, so the cost depends on the number of tracks and
    not on the size of the bank.

    Where a mask covers several samples in a slice, ``y`` is their sum. Windows whose lengths
    differ between slices are given the background power of the mean window, which needs the
    offsets: without them, pass data that still contain the background and masks of constant width.

    Args:
        bank (MaskBank): Binary masks.
        x (cp.ndarray): Data, shape (n_row, n_shift) or (n_row, n_batch, n_shift).
        mask (array): Index of the mask of each track.
        shift (array): Shift at which it is placed.
        batch (array): Batch element of each track.
        width (array): Width of the running sum applied on top of the mask, in samples. The
            window in each slice then grows by ``width - 1`` samples.
        n_acc (float): Spectra accumulated in one sample of the data.
        shift_offset (array): Background to add to each sample, shape (n_shift,) or
            (n_batch, n_shift): ``level / scale`` of the normalization.
        row_offset (array): Background to add to each row, shape (n_row,) or (n_batch, n_row).

    Returns:
        cp.ndarray: float32, one value per track. NaN where fewer than two slices lie fully
        inside the data, or where the total power is zero.
    """
    require_cupy('kurtosis_at')
    from .kernels.kurtosis import module
    if x.ndim not in (2, 3) or x.shape[0] != bank.n_row:
        raise ValueError(f"x must have shape ({bank.n_row}, [n_batch,] n_shift), got {x.shape}")
    if x.strides[-1] != x.itemsize and x.shape[-1] > 1:
        raise ValueError("the shift axis (last axis) must be contiguous: use cupy.ascontiguousarray")
    n_batch, n_shift = x.shape[1] if x.ndim == 3 else 1, x.shape[-1]
    widths, mean_width = _track_tables(bank)
    offsets = _offsets(shift_offset, row_offset, n_batch, bank.n_row, n_shift)

    index = [cp.asarray(a) for a in (mask, shift, batch, width)]
    shape = np.broadcast_shapes(*(a.shape for a in index))
    n = int(np.prod(shape))
    if n == 0:
        return cp.empty(shape, cp.float32)
    mask, shift, batch, width = (cp.ascontiguousarray(cp.broadcast_to(a, shape).ravel(), dtype=t)
                                 for a, t in zip(index, (cp.int32, cp.int64, cp.int32, cp.int32)))
    # The kernel does not check its indices
    for name, a, top in (('mask', mask, bank.n_mask), ('batch', batch, n_batch)):
        if int(a.min()) < 0 or int(a.max()) >= top:
            raise ValueError(f"{name} must lie in [0, {top})")
    if int(width.min()) < 1:
        raise ValueError("width must be at least 1")
    out = cp.empty(n, cp.float32)
    as_gpu = lambda a, t=cp.int32: cp.ascontiguousarray(cp.asarray(a), dtype=t)   # noqa: E731
    module(x.dtype.name, cp.cuda.device.get_device_id()).get_function('esam_kurtosis_at')(
        (-(-n // 256), 1, 1), (256, 1, 1),
        (x, *offsets, as_gpu(bank.starts), as_gpu(widths), as_gpu(mean_width, cp.float32), as_gpu(bank.rows),
         mask, shift, batch, width, out, np.int64(n), np.int32(bank.n_slice), np.int32(bank.n_row),
         np.int64(x.strides[1] // x.itemsize if x.ndim == 3 else 0), np.int64(x.strides[0] // x.itemsize),
         np.int64(n_shift), np.float32(n_acc)))
    return out.reshape(shape)
