"""Mask banks: the set of 2-D templates that an ESAM plan evaluates."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np

EMPTY = -1   # kernel id of a slice that a mask does not touch


def _trim(kernel: np.ndarray) -> tuple[int, np.ndarray]:
    """Strip leading and trailing zeros; return (number stripped at the front, kernel)."""
    nz = np.flatnonzero(kernel)
    if nz.size == 0:
        return 0, kernel[:0]
    return int(nz[0]), kernel[nz[0]:nz[-1] + 1]


class MaskBank:
    """A bank of 2-D masks in trace form.

    Every mask is a list of 1-D kernels, one per slice of the summation axis, each placed
    at a start position along the shift axis. Mask ``m`` evaluated on data ``x`` gives::

        Y[m, b] = sum_s sum_k  x[rows[s], b + starts[m, s] + k] * kernels[kernel_id[m, s]][k]

    with ``x`` taken as zero outside its range. In a dedispersion search the summation axis
    is frequency and the shift axis is time; in a narrowband drift search it is the reverse.

    A slice normally reads the input row with the same index. ``rows`` relaxes this, so that
    one input row can appear in several slices. That is how a comb of tones is described: the
    tree finds that the lines share all their partial sums (see ``MaskBank.stack``).

    Args:
        starts (array): int, shape (n_mask, n_slice). Start of each kernel on the shift axis.
        kernel_id (array): int, shape (n_mask, n_slice). Index into ``kernels``; -1 marks a
            slice that contributes nothing.
        kernels (sequence of arrays): Unique 1-D kernels. Leading and trailing zeros are
            removed, and duplicate kernels are merged.
        rows (array): Input row read by each slice (default: slice ``s`` reads row ``s``).
        n_row (int): Number of input rows (default: enough to cover ``rows``).

    The arguments are kept as attributes, with trimmed kernels. ``to_tracks`` gives the start and
    length of every run as arrays, without a detour through the kernels.

    Raises:
        ValueError: If shapes disagree, an index is out of range, or a mask is empty.
    """

    def __init__(self, starts: np.ndarray, kernel_id: np.ndarray, kernels: Sequence[np.ndarray],
                 rows: np.ndarray | None = None, n_row: int | None = None):
        starts = np.array(starts, dtype=np.int64, ndmin=2)
        kernel_id = np.array(kernel_id, dtype=np.int64, ndmin=2)
        if starts.shape != kernel_id.shape or starts.ndim != 2:
            raise ValueError(f"starts {starts.shape} and kernel_id {kernel_id.shape} must be equal 2-D shapes")
        if kernel_id.size and (kernel_id.max() >= len(kernels) or kernel_id.min() < EMPTY):
            raise ValueError("kernel_id refers to a kernel that does not exist")

        # Canonical kernels: trimmed and unique, so that equal kernels always share an id
        unique: dict[bytes, int] = {}
        table, remap, lead = [], np.empty(len(kernels) + 1, np.int64), np.zeros(len(kernels) + 1, np.int64)
        remap[EMPTY] = EMPTY
        for i, k in enumerate(kernels):
            k = np.atleast_1d(np.asarray(k, dtype=np.float32))
            if k.ndim != 1 or not np.all(np.isfinite(k)):
                raise ValueError(f"kernel {i} must be 1-D and finite")
            lead[i], k = _trim(k)
            if k.size == 0:
                remap[i] = EMPTY
                continue
            key = k.tobytes()
            if key not in unique:
                unique[key] = len(table)
                table.append(k)
            remap[i] = unique[key]

        self.starts = (starts + lead[kernel_id]).astype(np.int32)
        self.kernel_id = remap[kernel_id].astype(np.int32)
        self.starts[self.kernel_id == EMPTY] = 0
        self.kernels = table
        self.rows = np.arange(starts.shape[1]) if rows is None else np.asarray(rows, dtype=np.int64)
        if self.rows.shape != (starts.shape[1],):
            raise ValueError(f"rows must have one entry per slice ({starts.shape[1]})")
        self.n_row = int(self.rows.max()) + 1 if n_row is None else int(n_row)
        if self.rows.min() < 0 or self.rows.max() >= self.n_row:
            raise ValueError("rows refers to an input row that does not exist")
        if self.n_mask and np.any(np.all(self.kernel_id == EMPTY, axis=1)):
            raise ValueError("every mask needs at least one non-zero element")

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_tracks(cls, starts: np.ndarray, widths: np.ndarray | int = 1, **kwargs) -> MaskBank:
        """Binary masks: a run of ``widths`` ones from ``starts`` in every slice.

        Args:
            starts (array): int, shape (n_mask, n_slice).
            widths (array or int): Run length, broadcast against ``starts``. Zero means that
                the mask skips the slice.
            **kwargs: ``rows`` and ``n_row``, passed to ``MaskBank``.
        """
        starts = np.array(starts, dtype=np.int64, ndmin=2)
        widths = np.broadcast_to(np.asarray(widths, dtype=np.int64), starts.shape)
        if widths.size and widths.min() < 0:
            raise ValueError("widths must be non-negative")
        uniq, inv = np.unique(widths, return_inverse=True)
        return cls(starts, inv.reshape(starts.shape), [np.ones(w, np.float32) for w in uniq], **kwargs)

    @classmethod
    def from_dense(cls, masks: np.ndarray | Iterable[np.ndarray], origin: int = 0, **kwargs) -> MaskBank:
        """Masks given as 2-D arrays of weights.

        Args:
            masks (array or iterable): Masks of shape (n_slice, n_tau); the n_tau may differ.
            origin (int): Column of the masks that is aligned with output index ``b``.
            **kwargs: ``rows`` and ``n_row``, passed to ``MaskBank``.
        """
        ids: dict[bytes, int] = {}
        kernels, starts, kernel_id = [], [], []
        for mask in masks:
            mask = np.asarray(mask, dtype=np.float32)
            if mask.ndim != 2:
                raise ValueError("each mask must be 2-D (n_slice, n_tau)")
            st, kd = [], []
            for row in mask:
                lead, k = _trim(row)
                if k.size == 0:
                    st.append(0)
                    kd.append(EMPTY)
                    continue
                key = k.tobytes()
                if key not in ids:
                    ids[key] = len(kernels)
                    kernels.append(k.copy())
                st.append(lead - origin)
                kd.append(ids[key])
            starts.append(st)
            kernel_id.append(kd)
        return cls(np.array(starts), np.array(kernel_id), kernels, **kwargs)

    @classmethod
    def stack(cls, bank: MaskBank, offsets: Sequence[int]) -> MaskBank:
        """Sum copies of every mask at fixed offsets along the shift axis (a comb of lines).

        Args:
            bank (MaskBank): Bank describing one line.
            offsets (sequence of int): Shift of each line relative to the output index.

        Returns:
            MaskBank: Bank with ``len(offsets) * bank.n_slice`` slices. The lines share their
            partial sums, so the extra cost is one addition per line and mask.
        """
        offsets = np.asarray(offsets, dtype=np.int64)
        # Pad each line to a power of two, so that the lines fall on identical subtrees
        n = 1 << int(np.ceil(np.log2(max(bank.n_slice, 1))))
        pad = n - bank.n_slice
        starts = np.pad(bank.starts.astype(np.int64), ((0, 0), (0, pad)))
        kid = np.pad(bank.kernel_id, ((0, 0), (0, pad)), constant_values=EMPTY)
        rows = np.pad(bank.rows, (0, pad))
        return cls(np.concatenate([starts + o for o in offsets], axis=1),
                   np.tile(kid, (1, len(offsets))), bank.kernels,
                   rows=np.tile(rows, len(offsets)), n_row=bank.n_row)

    def widened(self, width: int) -> MaskBank:
        """Masks convolved with a running sum of ``width`` samples, centred on the original masks.

        The output of the new bank is the running sum of the output of this one, and its ``norm``
        is the noise of that sum. A run of S ones becomes a trapezoid of S + width - 1 weights.
        """
        width = int(width)
        if width < 1:
            raise ValueError("width must be at least 1")
        return MaskBank(self.starts - width // 2, self.kernel_id,
                        [np.convolve(k, np.ones(width, np.float32)) for k in self.kernels],
                        rows=self.rows, n_row=self.n_row)

    # ------------------------------------------------------------ properties
    @property
    def n_mask(self) -> int:
        """Number of masks."""
        return self.starts.shape[0]

    @property
    def n_slice(self) -> int:
        """Number of slices along the summation axis."""
        return self.starts.shape[1]

    @property
    def kernel_len(self) -> np.ndarray:
        """Length of each unique kernel."""
        return np.array([k.size for k in self.kernels], dtype=np.int64)

    @property
    def is_binary(self) -> bool:
        """True if every weight is 1 (each slice is then a plain running sum)."""
        return all(np.all(k == 1) for k in self.kernels)

    def _per_kernel(self, values: np.ndarray) -> np.ndarray:
        """Sum a per-kernel quantity over the slices of each mask."""
        return np.append(values, 0)[self.kernel_id].sum(axis=1)

    @property
    def n_cells(self) -> np.ndarray:
        """Number of non-zero weights in each mask."""
        return self._per_kernel(np.array([np.count_nonzero(k) for k in self.kernels], dtype=np.int64))

    @property
    def norm(self) -> np.ndarray:
        """sqrt(sum of squared weights) of each mask: the noise of its output for unit-variance white noise.

        Kernels that overlap in one input row (possible only when ``rows`` repeats a row)
        are treated as independent.
        """
        return np.sqrt(self._per_kernel(np.array([np.sum(k.astype(np.float64)**2) for k in self.kernels])))

    @property
    def extent(self) -> tuple[int, int]:
        """(lowest start, highest end) over all masks, relative to the output index."""
        used = self.kernel_id != EMPTY
        ends = np.add(*self.to_tracks())
        return int(self.starts[used].min()), int(ends[used].max())

    def digest(self) -> str:
        """Hash of the bank contents, used as the key for wisdom."""
        h = hashlib.sha256()
        for a in (self.starts, self.kernel_id, self.rows.astype(np.int64)):
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        for k in self.kernels:
            h.update(str(k.size).encode())
            h.update(k.tobytes())
        return h.hexdigest()[:16]

    def to_dense(self, m: int) -> np.ndarray:
        """Mask ``m`` as an array (n_slice, n_tau); column 0 is ``extent[0]`` of the bank."""
        lo, hi = self.extent
        out = np.zeros((self.n_slice, hi - lo), dtype=np.float32)
        for s, (st, k) in enumerate(zip(self.starts[m], self.kernel_id[m])):
            if k != EMPTY:
                out[s, st - lo:st - lo + self.kernels[k].size] = self.kernels[k]
        return out

    def to_tracks(self) -> tuple[np.ndarray, np.ndarray]:
        """Start and length of every mask in every slice, the inverse of ``from_tracks``.

        Returns:
            tuple of arrays: ``starts`` and ``widths``, int32, each of shape (n_mask, n_slice).
            Mask ``m`` reads the samples ``b + starts[m, s]`` to ``b + starts[m, s] + widths[m, s] - 1``
            of slice ``s`` for output sample ``b``. Both are 0 where a mask skips the slice. For
            kernels that are not binary, these are the samples that the kernel covers, and the
            weights are left out.
        """
        # EMPTY is -1, so it picks the zero appended to the lengths
        return self.starts.copy(), np.append(self.kernel_len, 0)[self.kernel_id].astype(np.int32)

    def subset(self, index: np.ndarray) -> MaskBank:
        """Bank holding only the masks selected by ``index``."""
        return MaskBank(self.starts[index], self.kernel_id[index], self.kernels, self.rows, self.n_row)

    def __len__(self) -> int:
        return self.n_mask

    def __repr__(self) -> str:
        return (f"<MaskBank: {self.n_mask} masks x {self.n_slice} slices, {len(self.kernels)} unique kernels, "
                f"extent {self.extent}>")
