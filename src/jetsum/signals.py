"""Ideal signals that sweep across the data, and the binary masks that match them.

A dispersed pulse and a drifting tone are the same thing seen along different axes: within
one slice of the data (a channel, or an integration) the signal sweeps at a uniform rate from
one position on the shift axis to another. Both searches are planned with this model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bank import MaskBank


@dataclass
class Sweeps:
    """Signals described by the interval that they sweep in every slice.

    Positions are in samples of the shift axis, and sample ``j`` covers [j, j + 1). The power
    in each active slice is 1, spread evenly over the interval.

    Args:
        lo (array): Start of the interval, shape (n_signal, n_slice).
        hi (array): End of the interval, same shape, not below ``lo``.
        active (array): Whether the signal is on in each slice (default: always).
    """
    lo: np.ndarray
    hi: np.ndarray
    active: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.lo, self.hi = np.atleast_2d(np.asarray(self.lo, float)), np.atleast_2d(np.asarray(self.hi, float))
        if self.lo.shape != self.hi.shape or np.any(self.hi < self.lo):
            raise ValueError("lo and hi must have equal shapes, with lo <= hi")
        self.active = (np.ones(self.lo.shape, bool) if self.active is None
                       else np.broadcast_to(np.asarray(self.active, bool), self.lo.shape))

    def __len__(self) -> int:
        return self.lo.shape[0]

    def power_before(self, i: int | np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Power of signal ``i`` at positions below ``pos`` (last axis: slices)."""
        lo, hi = self.lo[i], self.hi[i]
        width = hi - lo
        # A sweep of zero width puts all its power into the sample that contains it
        frac = np.where(width > 0, (pos - lo) / np.where(width > 0, width, 1), pos > lo)
        return np.clip(frac, 0, 1) * self.active[i]

    def render(self, i: int, n_shift: int, start: float = 0.0) -> np.ndarray:
        """Signal ``i`` as an array (n_slice, n_shift), with its origin at shift ``start``."""
        edges = np.arange(n_shift + 1)[:, None] - start
        return np.diff(self.power_before(i, edges), axis=0).T.astype(np.float32)

    def masks(self, quantise: str = 'all', **kwargs) -> MaskBank:
        """Binary (1-bit) mask of every signal.

        Args:
            quantise (str): 'all' selects every sample that the signal touches, as in the
                paper. 'snr' leaves out edge samples that hold too little power to be worth
                their noise, which maximizes the matched-filter S/N of the binary mask.
                'mean' does the same for the S/N averaged over signals that start up to half
                a sample earlier or later, when the output is read at the best shift for each.
            **kwargs: ``rows`` and ``n_row``, passed to ``MaskBank``.
        """
        first, last = self.edges(quantise)
        return MaskBank.from_tracks(first, np.where(self.active, last - first + 1, 0), **kwargs)

    def edges(self, quantise: str = 'all') -> tuple[np.ndarray, np.ndarray]:
        """First and last sample of the binary mask in every slice (see ``masks``)."""
        if quantise == 'mean':
            return self._mean_edges()
        first = np.floor(self.lo).astype(np.int64)
        last = np.maximum(np.ceil(self.hi).astype(np.int64) - 1, first)      # last sample touched
        if quantise == 'snr':
            first, last = self._trim_edges(first, last)
        elif quantise != 'all':
            raise ValueError("quantise must be 'all', 'snr' or 'mean'")
        return first, last

    def _trim_edges(self, first: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Drop edge samples while that raises sum(x) / sqrt(n) of the whole mask."""
        width = np.maximum(self.hi - self.lo, 1e-12)
        n = last - first + 1
        p_first = np.where(n > 1, (first + 1 - self.lo) / width, 1.0)
        p_last = np.where(n > 1, (self.hi - last) / width, 1.0)
        # Each slice keeps at least one sample, so a two-sample slice may lose only its weaker one
        may_first = self.active & ((n > 2) | ((n == 2) & (p_first < p_last)))
        may_last = self.active & ((n > 2) | ((n == 2) & (p_first >= p_last)))
        value = np.concatenate([np.where(may_first, p_first, 0), np.where(may_last, p_last, 0)], axis=1)
        may = np.concatenate([may_first, may_last], axis=1)
        base_sum = self.active.sum(axis=1) - value.sum(axis=1)
        base_n = np.where(self.active, n, 0).sum(axis=1) - may.sum(axis=1)
        drop, _ = _drop_weak(value, may, base_sum, base_n)
        s = first.shape[1]
        return first + drop[:, :s], last - drop[:, s:]

    def _mean_edges(self, n_origin: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Edges that maximize the S/N averaged over starting positions within a sample.

        The mean S/N of a mask over a range of starting positions is its S/N for the mean signal,
        so the best binary mask holds the samples in which that signal is strongest. The range is
        one sample wide, because a signal that starts a whole sample later is found one shift
        later. Any such range will do, so ``n_origin`` of them are tried. For example, a sweep of
        exactly two samples is best matched by two samples, centred on a start at a sample edge.
        """
        n_signal, n_slice = self.lo.shape
        width = self.hi - self.lo
        full = 1 / np.maximum(width, 1)              # most power that a sample can hold for all starts
        # Move the range along the drift first, so that opposite drifts get mirrored masks
        sign = np.where((self.lo + self.hi)[:, -1] < (self.lo + self.hi)[:, 0], -1, 1)[:, None]
        best = np.full(n_signal, -np.inf)
        first, last = np.zeros((2, n_signal, n_slice), np.int64)
        for origin in sorted(np.arange(n_origin) / n_origin - 0.5, key=abs):
            lo, hi = self.lo + sign * origin, self.hi + sign * origin
            start = np.floor(lo - 0.5).astype(np.int64)
            stop = np.maximum(np.ceil(hi + 0.5).astype(np.int64), start + 1)
            # Only the two samples at each end are partly filled. Take three at each end, and count
            # the ones between them, which are full, without listing them.
            left, right = start[..., None] + np.arange(3), stop[..., None] - np.arange(3, 0, -1)
            pos = np.concatenate([left, right], axis=2)
            there = np.concatenate([left < stop[..., None], right > left[..., -1:]], axis=2) & self.active[..., None]
            value = np.where(there, _mean_power(pos + 1, lo, width) - _mean_power(pos, lo, width), 0)
            value = np.round(value, 10)              # so that rounding error does not break ties
            inner = np.where(self.active, np.maximum(stop - start - 6, 0), 0)
            # Every slice keeps its full samples, or its strongest one
            keep = value >= full[..., None] * (1 - 1e-6)
            keep |= np.arange(6) == value.argmax(axis=2)[..., None]
            may = there & ~keep
            keep &= there
            drop, score = _drop_weak(np.where(may, value, 0).reshape(n_signal, -1), may.reshape(n_signal, -1),
                                     (np.where(keep, value, 0).sum(axis=2) + inner * full).sum(axis=1),
                                     (keep.sum(axis=2) + inner).sum(axis=1))
            keep |= may & ~drop.reshape(may.shape)
            better = score > best + 1e-6
            low = np.where(keep, pos, np.iinfo(np.int64).max).min(axis=2)
            high = np.where(keep, pos, np.iinfo(np.int64).min).max(axis=2)
            update = better[:, None] & self.active
            first, last = np.where(update, low, first), np.where(update, high, last)
            best = np.where(better, score, best)
        return first, last

    def snr(self, i: int, bank: MaskBank, masks: np.ndarray, shifts: np.ndarray = np.zeros(1, int)) -> np.ndarray:
        """S/N of signal ``i`` in unit white noise, for binary masks at several relative shifts.

        Returns:
            array: Shape (len(masks), len(shifts)).
        """
        widths = np.append(bank.kernel_len, 0)[bank.kernel_id[masks]]
        a = bank.starts[masks][:, None, :] + np.asarray(shifts)[None, :, None]
        power = self.power_before(i, a + widths[:, None, :]) - self.power_before(i, a)
        return power.sum(axis=2) / np.sqrt(widths.sum(axis=1))[:, None]

    @property
    def ideal_snr(self) -> np.ndarray:
        """S/N of each signal with a perfect (unquantised) matched filter: sqrt(sum of squared samples)."""
        width = self.hi - self.lo
        first, last = np.floor(self.lo), np.maximum(np.ceil(self.hi) - 1, np.floor(self.lo))
        n = last - first + 1
        w = np.where(width > 0, width, 1)
        ends = ((first + 1 - self.lo) / w)**2 + ((self.hi - last) / w)**2
        square = np.where(n == 1, 1.0, ends + np.maximum(n - 2, 0) / w**2)
        return np.sqrt((square * self.active).sum(axis=1))


def _drop_weak(value: np.ndarray, may: np.ndarray, base_sum: np.ndarray, base_n: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """Choose which optional samples to leave out, to maximize sum(x) / sqrt(n) of each mask.

    Args:
        value (array): Power in each optional sample, shape (n_mask, n_sample); 0 elsewhere.
        may (array): Whether each sample is optional.
        base_sum (array): Power in the samples that every mask keeps.
        base_n (array): Number of those samples.

    Returns:
        (array, array): whether to drop each sample, and sum(x) / sqrt(n) of each mask.
    """
    # The best set of a given size holds the strongest samples, so only the size is free
    order = np.argsort(np.where(may, -value, 1.0), axis=1, kind='stable')
    ranked = np.take_along_axis(np.where(may, value, 0), order, axis=1)
    zero = np.zeros((len(value), 1))
    total = base_sum[:, None] + np.concatenate([zero, np.cumsum(ranked, axis=1)], axis=1)
    size = np.arange(value.shape[1] + 1)
    count = np.where(size > may.sum(axis=1)[:, None], np.inf, base_n[:, None] + size)
    ratio = total / np.sqrt(count)
    n_keep = np.argmax(ratio, axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return may & (rank >= n_keep[:, None]), ratio[np.arange(len(value)), n_keep]


def _mean_power(pos: np.ndarray, lo: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Power below ``pos`` (last axis) of sweeps from ``lo``, averaged over starts up to 1/2 before or after."""
    y, w = pos - lo[..., None], width[..., None]
    # Integral of the power swept below y, which rises linearly from 0 to w
    area = lambda y: np.where(y <= 0, 0, np.where(y < w, y * y / 2, w * (y - w / 2)))   # noqa: E731
    with np.errstate(invalid='ignore', divide='ignore'):
        # A sweep of zero width puts all its power into one sample
        return np.where(w > 1e-9, (area(y + 0.5) - area(y - 0.5)) / w, np.clip(y + 0.5, 0, 1))


def greedy_prune(signals: Sweeps, bank: MaskBank, params: np.ndarray, threshold: float,
                 n_neighbour: int = 16, max_shift: int = 2) -> np.ndarray:
    """Thin a finely spaced bank, keeping S/N above a threshold: ESAM(t, s), Listing 6 of the paper.

    Candidates are taken in order. A candidate's mask is kept only if no mask kept so far
    recovers at least ``threshold`` of the S/N that the candidate's own mask would give.

    The paper compares each candidate with every kept mask. Here it is compared with the
    ``n_neighbour`` nearest in parameter space, and at shifts of up to ``max_shift`` samples.
    Leaving comparisons out can only add masks, so the S/N guarantee still holds.

    Args:
        signals (Sweeps): Signal of each candidate.
        bank (MaskBank): Binary mask of each candidate, in the same order.
        params (array): Parameters of each candidate, shape (n_candidate, n_param), scaled so
            that equal steps matter about equally. Used only to find neighbours.
        threshold (float): Fraction of the S/N to recover, in (0, 1].
        n_neighbour (int): Kept masks that each candidate is compared with.
        max_shift (int): Largest shift between a candidate and a mask.

    Returns:
        array: Indices of the kept candidates, in increasing order.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if not bank.is_binary:
        raise ValueError("pruning needs binary masks")
    params = np.asarray(params, dtype=np.float64).reshape(len(signals), -1)
    shifts = np.arange(-max_shift, max_shift + 1)
    kept = np.empty(len(signals), np.int64)
    kept_params = np.empty_like(params)
    n = 0
    for i in range(len(signals)):
        if n:
            near = kept[:n]
            if n > n_neighbour:
                dist = np.sum((kept_params[:n] - params[i])**2, axis=1)
                near = kept[np.argpartition(dist, n_neighbour)[:n_neighbour]]
            possible = signals.snr(i, bank, np.array([i]))[0, 0]
            if signals.snr(i, bank, near, shifts).max() >= threshold * possible:
                continue
        kept[n], kept_params[n] = i, params[i]
        n += 1
    return kept[:n].copy()


def greedy_prune_ordered(signals: Sweeps, bank: MaskBank, threshold: float, max_shift: int = 1) -> np.ndarray:
    """``greedy_prune`` for a one-parameter family in increasing order, such as DM trials.

    Each candidate is compared only with the mask kept last. Candidates are evaluated in
    batches, which makes this much faster than ``greedy_prune``; the S/N guarantee is the same.

    Args:
        signals (Sweeps): Signal of each candidate, in order.
        bank (MaskBank): Binary mask of each candidate, in the same order.
        threshold (float): Fraction of the S/N to recover, in (0, 1].
        max_shift (int): Largest shift between a candidate and a mask.

    Returns:
        array: Indices of the kept candidates, in increasing order.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    n = len(signals)
    if n == 0:
        return np.empty(0, dtype=int)
    shifts = np.arange(-max_shift, max_shift + 1)
    _, widths = bank.to_tracks()
    norm = np.sqrt(widths.sum(axis=1))
    power = signals.power_before(slice(None), bank.starts + widths) - signals.power_before(slice(None), bank.starts)
    possible = power.sum(axis=1) / norm
    kept, batch, i = [0], 8, 1
    while i < n:
        last, stop = kept[-1], min(i + batch, n)
        achieved = np.max([(signals.power_before(slice(i, stop), bank.starts[last] + d + widths[last])
                            - signals.power_before(slice(i, stop), bank.starts[last] + d)).sum(axis=1)
                           for d in shifts], axis=0) / norm[last]
        missed = np.flatnonzero(achieved < threshold * possible[i:stop])
        if missed.size:
            batch = max(int(1.5 * (i + missed[0] - last)), 4)      # about the distance to the next trial
            i += missed[0]
            kept.append(i)
            i += 1
        else:
            i = stop
    return np.array(kept)


def snr_recovery(signals: Sweeps, bank: MaskBank, bank_params: np.ndarray, params: np.ndarray,
                 n_neighbour: int = 32, max_shift: int = 2) -> np.ndarray:
    """Best S/N that a bank recovers for each signal, as a fraction of the ideal matched filter.

    Args:
        signals (Sweeps): Test signals.
        bank (MaskBank): Binary masks.
        bank_params (array): Parameters of each mask, shape (n_mask, n_param).
        params (array): Parameters of each signal, shape (n_signal, n_param).
        n_neighbour (int): Masks compared with each signal, nearest first.
        max_shift (int): Largest shift between signal and mask.
    """
    bank_params = np.asarray(bank_params, float).reshape(bank.n_mask, -1)
    params = np.asarray(params, float).reshape(len(signals), -1)
    shifts = np.arange(-max_shift, max_shift + 1)
    k = min(n_neighbour, bank.n_mask)
    out = np.empty(len(signals))
    for i in range(len(signals)):
        near = np.argpartition(np.sum((bank_params - params[i])**2, axis=1), k - 1)[:k]
        out[i] = signals.snr(i, bank, near, shifts).max()
    return out / signals.ideal_snr
