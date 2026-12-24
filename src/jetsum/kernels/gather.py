"""Launching the gather-sum kernels (see ``jetsum.kernels.source``)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import cupy as cp
import numpy as np

from .source import GATHER_SRC

MAX_GRID_YZ = 65535      # CUDA limit on the y and z grid dimensions
MAX_UNROLL = 16          # unroll the loop over terms up to this many

C_TYPES = {'float32': 'float', 'float16': None, 'uint8': 'unsigned char', 'int8': 'signed char',
           'uint16': 'unsigned short', 'int16': 'short'}


@dataclass(frozen=True)
class Tuning:
    """How one step is run: kernel variant and launch geometry.

    Args:
        variant (str): 'direct' or 'shared' (see ``jetsum.kernels.source``).
        block (int): Samples of the shift axis handled by one thread block.
        unroll (int): Samples handled by each thread; a block has ``block / unroll`` threads.
        p_tile (int): Products handled by one block of the direct variant.
        smem (int): Shared-memory floats that one block of the shared variant may use.
    """
    variant: str = 'direct'
    block: int = 256
    unroll: int = 2
    p_tile: int = 8
    smem: int = 8192

    def __post_init__(self) -> None:
        if self.variant not in ('direct', 'shared'):
            raise ValueError("variant must be 'direct' or 'shared'")
        if self.unroll < 1 or self.block % self.unroll or not 1 <= self.block // self.unroll <= 1024:
            raise ValueError("block must be a multiple of unroll, with at most 1024 threads")
        if self.p_tile < 1 or not 1 <= self.smem <= 12000:
            raise ValueError("p_tile must be positive and smem at most 12000")


#: Tried for every step by the 'measure' flag, and used by 'estimate'.
DEFAULT_TUNINGS = (Tuning('direct'), Tuning('shared', block=512))
#: Tried as well by the 'patient' flag.
PATIENT_TUNINGS = (Tuning('direct', 256, 1, 16), Tuning('direct', 512, 2, 16), Tuning('direct', 512, 2, 8),
                   Tuning('direct', 256, 4, 8), Tuning('direct', 512, 4, 32),
                   Tuning('shared', 256, 1, smem=4096), Tuning('shared', 512, 1, smem=12000),
                   Tuning('shared', 512, 4, smem=8192), Tuning('shared', 1024, 4, smem=12000))


@lru_cache(maxsize=None)
def _module(options: tuple[str, ...], device: int) -> cp.RawModule:
    """Compiled kernel variant. CuPy also caches the binary on disk between processes."""
    return cp.RawModule(code=GATHER_SRC, options=options)


@dataclass
class GroupTables:
    """Products grouped by the source windows they share (shared-memory variant)."""
    prod: cp.ndarray
    win: cp.ndarray
    w_id: cp.ndarray
    w_off: cp.ndarray
    w_extra: cp.ndarray
    w_avail: cp.ndarray
    w_pos: cp.ndarray
    n_group: int
    smem: int            # shared-memory floats needed by the largest group
    prefix: bool

    @property
    def arrays(self) -> tuple:
        """Arrays in the order of the kernel arguments."""
        return self.prod, self.win, self.w_id, self.w_off, self.w_extra, self.w_avail, self.w_pos


def make_groups(ids: np.ndarray, offs: np.ndarray, klen: np.ndarray | None, block: int, tail: int,
                budget: int, prefix: bool, max_group: int = 256) -> tuple[dict, np.ndarray] | None:
    """Split the products of a step into groups whose source windows fit in shared memory.

    Starts from groups of ``max_group`` consecutive products and halves those that do not fit.

    Args:
        ids (array): Source row of each term, shape (n_prod, n_term); -1 marks absent terms.
        offs (array): Position of each term in its source row (any common reference).
        klen (array): Kernel length of each term, or None for single samples.
        block (int): Threads per block.
        tail (int): Extra samples of each product needed by the boxcar search.
        budget (int): Shared-memory floats available.
        prefix (bool): Whether windows hold running totals (one extra element each).
        max_group (int): Largest group.

    Returns:
        (groups, positions) or None: host arrays describing the windows and the
        shared-memory position of every term; None if a single product does not fit.
    """
    n_prod, n_term = ids.shape
    present = ids >= 0
    extent = (np.ones_like(ids) if klen is None else klen) - 1 + tail + int(prefix)
    todo = np.arange(0, n_prod, max_group)
    size, starts_done = max_group, []
    # Accept groups that fit, split the others in half, until all fit
    while todo.size:
        stop = np.minimum(todo + size, n_prod)
        members = np.concatenate([np.arange(a, b) for a, b in zip(todo, stop)])
        label = np.repeat(np.arange(todo.size), stop - todo)
        need = _windows(ids[members], offs[members], extent[members], present[members], label, block)
        total = np.bincount(need['group'], weights=need['len'], minlength=todo.size)
        fits = total <= budget
        starts_done.append(todo[fits])
        bad = todo[~fits]
        if bad.size and size == 1:
            return None
        size //= 2
        todo = np.concatenate([bad, bad + size]) if bad.size else bad
        todo = np.sort(todo[todo < n_prod])
    starts = np.sort(np.concatenate(starts_done))
    prod = np.append(starts, n_prod)
    group_of = np.repeat(np.arange(starts.size), np.diff(prod))
    win = _windows(ids, offs, extent, present, group_of, block)
    first = np.searchsorted(win['group'], np.arange(starts.size + 1))
    cum = np.concatenate([[0], np.cumsum(win['len'])])
    pos = cum[:-1] - cum[first[win['group']]]
    where = np.full(ids.shape, -1, np.int64)
    where[present] = pos[win['inverse']] + offs[present] - win['start'][win['inverse']]
    if prefix:                                     # pack the start and end of each boxcar
        where[present] |= (where[present] + klen[present]) << 16
    smem = int(np.bincount(win['group'], weights=win['len']).max())
    return dict(prod=prod, win=first, w_id=win['row'], w_off=win['start'], w_extra=win['len'] - block,
                w_pos=pos, n_group=starts.size, smem=smem), where


def _windows(ids, offs, extent, present, label, block: int) -> dict:
    """Distinct (group, source row) windows, with the range of samples that each must cover."""
    group = np.broadcast_to(label[:, None], ids.shape)[present]
    row, start = ids[present].astype(np.int64), offs[present]
    stop = start + extent[present]
    n_row = int(row.max()) + 1
    key, inverse = np.unique(group.astype(np.int64) * n_row + row, return_inverse=True)
    lo, hi = np.full(key.size, np.iinfo(np.int64).max), np.full(key.size, np.iinfo(np.int64).min)
    np.minimum.at(lo, inverse, start)
    np.maximum.at(hi, inverse, stop)
    return dict(group=key // n_row, row=key % n_row, start=lo, len=hi - lo + block, inverse=inverse)


@dataclass
class StepTables:
    """GPU lookup tables of one step (all rows are sums of ``n_term`` or fewer terms)."""
    id: cp.ndarray
    off: cp.ndarray | None
    kid: cp.ndarray | None
    n_prod: int
    n_term: int
    len: cp.ndarray | None = None
    dst_pos: cp.ndarray | None = None
    scale: cp.ndarray | None = None
    max_len: int = 0
    groups: GroupTables | None = None        # present for the shared-memory variant

    @property
    def nbytes(self) -> int:
        """GPU memory held by the tables."""
        arrays = (self.id, self.off, self.kid, self.len, self.dst_pos, self.scale,
                  *(self.groups.arrays if self.groups else ()))
        return sum(a.nbytes for a in arrays if a is not None)


class KernelTable:
    """Convolution kernels of a bank, packed for the GPU."""

    def __init__(self, kernels: list[np.ndarray]):
        self.binary = all(np.all(k == 1) for k in kernels)
        self.unit = self.binary and all(k.size == 1 for k in kernels)
        self.ptr = cp.asarray(np.concatenate([[0], np.cumsum([k.size for k in kernels])]), dtype=cp.int32)
        self.weights = cp.asarray(np.concatenate(kernels), dtype=cp.float32)


def _options(tables: StepTables, kernels: KernelTable | None, dtype: str, tuning: Tuning, *extra: str) -> tuple[str, ...]:
    """Preprocessor options for one kernel variant."""
    n_term = tables.n_term if tables.n_term <= MAX_UNROLL else 0
    opts = [f'-DN_TERM={n_term}', f'-DBLOCK={tuning.block}', f'-DP_TILE={tuning.p_tile}',
            f'-DUNROLL={tuning.unroll}', *extra]
    opts.append('-DHALF_IN' if dtype == 'float16' else f'-DINPUT_T={C_TYPES[dtype]}')
    if kernels is not None:
        opts.append('-DRAW')
        if kernels.unit:
            opts.append('-DUNIT')
        elif kernels.binary:
            opts.append('-DBINARY')
    if tables.groups is not None:
        opts += ['-DSHARED', f'-DSMEM={tables.groups.smem}']
        if tables.groups.prefix:
            opts.append('-DPREFIX')
            if dtype not in ('uint8', 'int8'):     # totals of 8-bit samples over one window are exact
                opts.append('-DGUARD')
    return tuple(opts)


def _raw_args(tables: StepTables, kernels: KernelTable | None) -> tuple:
    null = None
    if kernels is None:
        return tables.id, null, null, null, null
    return tables.id, tables.off, tables.kid, kernels.ptr, kernels.weights


def gather(src: cp.ndarray, dst: cp.ndarray, tables: StepTables, kernels: KernelTable | None, *,
           dtype: str, tuning: Tuning, n_batch: int, src_batch: int, dst_batch: int,
           row_stride: int = 0, t0: int = 0, n_shift: int = 0) -> None:
    """Compute every product of a step. ``kernels`` is None when the source is the pool."""
    extra = ('-DSCALE',) if tables.scale is not None else ()
    fn = _module(_options(tables, kernels, dtype, tuning, *extra), cp.cuda.device.get_device_id()).get_function('esam_gather')
    n_group = tables.groups.n_group if tables.groups else -(-tables.n_prod // tuning.p_tile)
    grid = (-(-tables.max_len // tuning.block), min(n_group, MAX_GRID_YZ), n_batch)
    group_args = tables.groups.arrays if tables.groups else ()
    fn(grid, (tuning.block // tuning.unroll, 1, 1),
       (src, dst, *_raw_args(tables, kernels), tables.dst_pos, tables.len,
        tables.scale, *group_args, np.int32(n_group), np.int32(tables.n_prod),
        np.int32(tables.n_term), np.int64(src_batch), np.int64(dst_batch),
        np.int64(row_stride), np.int64(t0), np.int64(n_shift)))


def search_groups(tables: StepTables, tuning: Tuning) -> tuple[int, int]:
    """(number of groups, products per group) used by ``search``; each group is one partial maximum."""
    if tables.groups is not None:
        return tables.groups.n_group, 0
    p_tile = tuning.p_tile
    while -(-tables.n_prod // p_tile) > MAX_GRID_YZ:
        p_tile *= 2
    return -(-tables.n_prod // p_tile), p_tile


def search(src: cp.ndarray, part_max: cp.ndarray, part_arg: cp.ndarray, out_max: cp.ndarray, out_arg: cp.ndarray,
           tables: StepTables, kernels: KernelTable | None, *, dtype: str, tuning: Tuning, n_width: int, width: int,
           n_batch: int, src_batch: int, out_batch: int, row_stride: int = 0, t0: int = 0, n_shift: int = 0,
           rank: cp.ndarray | None = None, threshold: float = 0.0,
           out_narrow: tuple[cp.ndarray, cp.ndarray] | None = None,
           valid: tuple[cp.ndarray, cp.ndarray, float] | None = None) -> None:
    """Compute every product and keep the maximum over products and boxcar widths at each shift.

    With ``rank``, products above the threshold are compared by value times weight.
    ``out_narrow`` takes a second maximum and its index, over products at a width of one sample.
    ``rank`` then applies to that one only, and the partial buffers must hold twice as much.
    ``valid`` holds a source like ``src`` that counts valid samples, the number of samples of each
    product, and the smallest fraction of them that must be valid.
    """
    n_group, p_tile = search_groups(tables, tuning)
    tuning = replace(tuning, p_tile=p_tile or tuning.p_tile)
    group_args = tables.groups.arrays if tables.groups else ()
    rank_opts, rank_args = (('-DRANK',), (rank, np.float32(threshold))) if rank is not None else ((), ())
    module = _module(_options(tables, kernels, dtype, tuning, '-DREDUCE', f'-DN_WIDTH={n_width}', *rank_opts,
                              *(() if out_narrow is None else ('-DJOINT',)),
                              *(() if valid is None else ('-DVALID',))),
                     cp.cuda.device.get_device_id())
    nx = -(-width // tuning.block)
    module.get_function('esam_search')(
        (nx, n_group, n_batch), (tuning.block // tuning.unroll, 1, 1),
        (src, part_max, part_arg, *_raw_args(tables, kernels), tables.scale, *group_args,
         np.int32(tables.n_prod), np.int32(tables.n_term), np.int32(width), np.int64(src_batch),
         np.int64(row_stride), np.int64(t0), np.int64(n_shift), *rank_args,
         *(() if valid is None else (*valid[:2], np.float32(valid[2])))))
    n_part = n_group * n_batch * width
    results = [(0, out_max, out_arg, rank_args)]
    if out_narrow is not None:
        by_value = (None, np.float32(0)) if rank_args else ()
        results = [(0, *out_narrow, rank_args), (n_part, out_max, out_arg, by_value)]
    red_block = min(tuning.block, 1024)
    red_nx = -(-width // red_block)
    for start, best, arg, args in results:
        module.get_function('esam_reduce')(
            (red_nx, 1, n_batch), (red_block, 1, 1),
            (part_max[start:], part_arg[start:], best, arg, np.int32(n_group), np.int32(n_batch), np.int32(width),
             np.int64(out_batch), *args))
