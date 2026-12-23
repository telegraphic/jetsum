"""Slow, simple NumPy evaluations that the GPU kernels are tested against."""
from __future__ import annotations

import numpy as np

from .bank import EMPTY, MaskBank
from .tree import EsamTree


def _shifted(row: np.ndarray, start: int, n: int) -> np.ndarray:
    """row[start:start + n], with zeros outside the array."""
    out = np.zeros(n, dtype=np.float64)
    a, b = max(start, 0), min(start + n, row.size)
    if b > a:
        out[a - start:b - start] = row[a:b]
    return out


def brute_force(bank: MaskBank, x: np.ndarray) -> np.ndarray:
    """Evaluate every mask directly from its definition, in float64.

    Args:
        bank (MaskBank): Masks to evaluate.
        x (array): Data, shape (n_row, n_shift).

    Returns:
        array: Shape (n_mask, n_shift).
    """
    x = np.asarray(x)
    out = np.zeros((bank.n_mask, x.shape[1]))
    for m in range(bank.n_mask):
        for s in range(bank.n_slice):
            if bank.kernel_id[m, s] == EMPTY:
                continue
            for k, w in enumerate(bank.kernels[bank.kernel_id[m, s]]):
                out[m] += w * _shifted(x[bank.rows[s]], bank.starts[m, s] + k, x.shape[1])
    return out


def evaluate_tree(tree: EsamTree, x: np.ndarray) -> np.ndarray:
    """Evaluate a tree level by level, as in Listings 4 and 5 of the paper, in float64.

    Intermediate rows carry a margin wide enough for the masks, so the result equals
    ``brute_force`` everywhere, including near the ends of the shift axis.

    Args:
        tree (EsamTree): Tree to evaluate.
        x (array): Data, shape (n_row, n_shift).

    Returns:
        array: Shape (n_mask, n_shift).
    """
    x = np.asarray(x)
    n = x.shape[1]
    ranges = [tree.ranges(lv) for lv in range(tree.depth + 1)]
    pad_lo = -min(0, *(int(lo.min()) for lo, _ in ranges))
    pad_hi = max(0, *(int(hi.max()) for _, hi in ranges))
    width = pad_lo + n + pad_hi        # buffers cover shift positions [-pad_lo, n + pad_hi)
    lv = tree.levels[0]
    buf = np.zeros((len(lv), width))
    for p, (row, kid) in enumerate(zip(lv.first, lv.second)):
        for k, w in enumerate(tree.bank.kernels[kid]):
            buf[p] += w * _shifted(x[row], k - pad_lo, width)
    for lv in tree.levels[1:]:
        new = np.zeros((len(lv), width))
        for p, (a, b, off) in enumerate(zip(lv.first, lv.second, lv.offset)):
            if a != EMPTY:
                new[p] = buf[a]
            if b != EMPTY:
                new[p] += _shifted(buf[b], off, width)
        buf = new
    return np.stack([_shifted(buf[r], pad_lo + s, n) for r, s in zip(tree.root_id, tree.root_shift)])


def kurtosis(bank: MaskBank, x: np.ndarray, n_acc: float = 1.0, shift_offset: np.ndarray | float = 0.0,
             row_offset: np.ndarray | None = None, width: int = 1) -> np.ndarray:
    """Spectral kurtosis along every mask from its definition, in float64 (see ``jetsam.kurtosis``).

    Args:
        bank (MaskBank): Binary masks.
        x (array): Data, shape (n_row, n_shift).
        n_acc (float): Spectra accumulated in one sample.
        shift_offset (array): Background to add to each sample, shape (n_shift,).
        row_offset (array): Background to add to each row, shape (n_row,).
        width (int): Extra running sum applied to each mask, in samples.

    Returns:
        array: Shape (n_mask, n_shift), NaN where fewer than two slices lie inside the data.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[1]
    off = np.zeros_like(x) + shift_offset + (0 if row_offset is None else np.asarray(row_offset)[:, None])
    lengths = np.append(bank.kernel_len, 0)[bank.kernel_id]
    out = np.full((bank.n_mask, n), np.nan)
    for m in range(bank.n_mask):
        used = np.flatnonzero(lengths[m])
        mean = lengths[m, used].mean() + width - 1
        for b in range(n):
            y = []
            for s in used:
                lo = b + bank.starts[m, s]
                hi = lo + lengths[m, s] + width - 1
                if lo >= 0 and hi <= n:
                    window = np.s_[bank.rows[s], lo:hi]
                    y.append(x[window].sum() + mean * off[window].mean())
            k, y = len(y), np.array(y)
            if k > 1 and y.sum() != 0:
                out[m, b] = (n_acc * mean * k + 1) / (k - 1) * (k * np.sum(y**2) / y.sum()**2 - 1)
    return out
