"""The ESAM tree: hash-consed partial sums of a mask bank (Gupta et al. 2024, section 2.1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bank import EMPTY, MaskBank


def _unique_rows(*cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique tuples of the given integer columns, sorted lexicographically.

    Packs two columns at a time into one int64, which sorts much faster than
    ``np.unique(axis=0)``.

    Returns:
        (first, inverse): index of the first occurrence of each unique tuple, and the
        position of every input tuple in the unique list.
    """
    code = cols[0].astype(np.int64) - int(cols[0].min())
    for col in cols[1:]:
        # Compress the code so far, so that the packed value cannot overflow
        _, code = np.unique(code, return_inverse=True)
        lo = int(col.min())
        span = int(col.max()) - lo + 1
        code = code.astype(np.int64) * span + (col.astype(np.int64) - lo)
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    return first, inverse


@dataclass
class Level:
    """Lookup table of one tree level.

    A product is ``upper + lower shifted by offset``, where ``first`` and ``second`` index
    products of the level below (-1: no contribution). Level 0 holds the convolutions:
    ``first`` is then the input row and ``second`` the kernel id.
    """
    first: np.ndarray
    second: np.ndarray
    offset: np.ndarray

    def __len__(self) -> int:
        return len(self.first)


class EsamTree:
    """Lookup tables that evaluate a mask bank without repeating a partial sum.

    The tree is built one level at a time over all masks at once, rather than one mask at a
    time. The resulting tables are those of the paper, except that products are shared
    between nodes as well as within them (this matters only when ``bank.rows`` repeats a
    row) and are sorted by (first, second, offset), which keeps memory accesses local.

    Args:
        bank (MaskBank): Masks to evaluate.

    Attributes:
        levels (list of Level): ``levels[0]`` holds the convolutions, ``levels[-1]`` the root.
        root_id (array): Root product of each mask.
        root_shift (array): Shift of each mask relative to its root product.
    """

    def __init__(self, bank: MaskBank):
        self.bank = bank
        n_slice = 1 << int(np.ceil(np.log2(max(bank.n_slice, 1))))   # empty slices cost nothing
        pad = n_slice - bank.n_slice
        kid = np.pad(bank.kernel_id, ((0, 0), (0, pad)), constant_values=EMPTY)
        ref = np.pad(bank.starts, ((0, 0), (0, pad))).astype(np.int64)
        rows = np.broadcast_to(np.pad(bank.rows, (0, pad)), kid.shape)

        self.levels: list[Level] = []
        pid = np.full(kid.shape, EMPTY, dtype=np.int64)
        used = kid != EMPTY
        first, inv = _unique_rows(rows[used], kid[used])
        self.levels.append(Level(rows[used][first], kid[used][first].astype(np.int64), np.zeros(len(first), np.int64)))
        pid[used] = inv

        while pid.shape[1] > 1:
            a, b, ra, rb = pid[:, 0::2], pid[:, 1::2], ref[:, 0::2], ref[:, 1::2]
            # A product is referred to the start of its first non-empty slice
            offset = np.where((a != EMPTY) & (b != EMPTY), rb - ra, 0)
            new_ref = np.where(a != EMPTY, ra, rb)
            used = (a != EMPTY) | (b != EMPTY)
            first, inv = _unique_rows(a[used], b[used], offset[used])
            self.levels.append(Level(a[used][first], b[used][first], offset[used][first]))
            pid = np.full(a.shape, EMPTY, dtype=np.int64)
            pid[used] = inv
            ref = new_ref

        self.root_id = pid[:, 0]
        self.root_shift = ref[:, 0]

    # ------------------------------------------------------------ properties
    @property
    def depth(self) -> int:
        """Number of merge levels, ceil(log2(n_slice))."""
        return len(self.levels) - 1

    @property
    def n_products(self) -> list[int]:
        """Number of unique products at each level, from the convolutions up to the root."""
        return [len(lv) for lv in self.levels]

    def op_count(self) -> int:
        """Additions per output sample, counted as in section 3.3 of the paper.

        N - 1 operations for a convolution kernel of length N, and one for every sum of two
        products. Pass-through products (one empty child) cost nothing.
        """
        conv = int(np.sum(self.bank.kernel_len[self.levels[0].second] - 1))
        return conv + sum(int(np.count_nonzero((lv.first != EMPTY) & (lv.second != EMPTY)))
                          for lv in self.levels[1:])

    def brute_force_op_count(self) -> int:
        """Additions per output sample when every mask is summed on its own."""
        return int(np.sum(self.bank.n_cells - 1))

    # ------------------------------------------------------------ expansion
    @property
    def out_level(self) -> int:
        """Index of the output 'level': one row per mask, in the order of the bank."""
        return self.depth + 1

    def n_rows(self, level: int) -> int:
        """Rows at a level; ``out_level`` has one per mask."""
        return self.bank.n_mask if level == self.out_level else len(self.levels[level])

    def expand(self, src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
        """Write every row of level ``dst`` as a sum of shifted rows of level ``src``.

        This merges several tree levels into one step: a step over k levels sums up to 2**k
        terms, but needs no intermediate results.

        Args:
            src (int): Level to read from.
            dst (int): Level to compute (``out_level`` for the output).

        Returns:
            (ids, offsets): int64 arrays of shape (n_rows(dst), n_term). Terms with id -1 are
            absent; present terms come first.
        """
        if not 0 <= src < dst <= self.out_level:
            raise ValueError(f"cannot expand level {dst} in terms of level {src}")
        if dst == self.out_level:
            ids, offs = self.root_id[:, None], self.root_shift[:, None]
            level = self.depth
        else:
            ids, offs = np.arange(self.n_rows(dst))[:, None], np.zeros((self.n_rows(dst), 1), np.int64)
            level = dst
        while level > src:
            lv = self.levels[level]
            present = ids != EMPTY
            a = np.where(present, lv.first[ids], EMPTY)
            b = np.where(present, lv.second[ids], EMPTY)
            ob = offs + np.where(present, lv.offset[ids], 0)
            ids = np.stack([a, b], axis=2).reshape(len(ids), -1)
            offs = np.stack([offs, ob], axis=2).reshape(len(ids), -1)
            level -= 1
        # Present terms first, then drop the columns that no row uses
        order = np.argsort(ids == EMPTY, axis=1, kind='stable')
        ids = np.take_along_axis(ids, order, axis=1)
        offs = np.where(ids == EMPTY, 0, np.take_along_axis(offs, order, axis=1))
        n_term = max(int((ids != EMPTY).sum(axis=1).max()), 1)
        return ids[:, :n_term], offs[:, :n_term]

    def ranges(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Range of shift positions at which each row of a level is needed.

        To compute the output at positions [0, W), row ``r`` is needed on [lo[r], W + hi[r]).
        The range follows from the offsets alone and does not depend on how levels are merged.
        """
        lo = np.zeros(self.bank.n_mask, np.int64)
        hi = np.zeros(self.bank.n_mask, np.int64)
        for dst in range(self.out_level, level, -1):
            ids, offs = self.expand(dst - 1, dst)
            present = ids != EMPTY
            n = self.n_rows(dst - 1)
            new_lo, new_hi = np.full(n, np.iinfo(np.int64).max), np.full(n, np.iinfo(np.int64).min)
            np.minimum.at(new_lo, ids[present], (lo[:, None] + offs)[present])
            np.maximum.at(new_hi, ids[present], (hi[:, None] + offs)[present])
            lo, hi = new_lo, new_hi
        return lo, hi

    def summary(self) -> str:
        """Table of products per level and operation counts."""
        ops, brute = self.op_count(), self.brute_force_op_count()
        lines = [f"ESAM tree: {self.bank.n_mask} masks x {self.bank.n_slice} slices",
                 f"  {'level':>5}  {'slices':>6}  {'products':>9}"]
        lines += [f"  {i:>5}  {2**i:>6}  {n:>9}" for i, n in enumerate(self.n_products)]
        lines.append(f"  operations per output sample: {ops} (brute force {brute}, ratio {brute / max(ops, 1):.1f})")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<EsamTree: {self.bank.n_mask} masks, products per level {self.n_products}>"
