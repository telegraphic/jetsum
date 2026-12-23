"""Workload for Nsight Systems and Nsight Compute: one planned and one textbook evaluation.

Usage: python benchmarks/profile_target.py [case]     (cases: see jetsam.bench.CASES)
"""
import sys

import cupy as cp

from jetsam.bench import CASES
from jetsam.plan import RAW, plan_masks


def main() -> None:
    case = CASES[sys.argv[1] if len(sys.argv) > 1 else 'frb_paper']
    bank = case.bank()
    x = cp.random.default_rng(1).standard_normal((bank.n_row, case.n_shift), dtype=cp.float32)
    planned = plan_masks(bank, case.n_shift, output=case.output, widths=case.widths)
    tree = planned.tree
    textbook = plan_masks(bank, case.n_shift, output=case.output, widths=case.widths,
                          steps=[RAW, *range(max(tree.depth, 1)), tree.out_level])
    print(planned.describe(), textbook.describe(), sep='\n')
    for plan in (planned, textbook):                     # compile and warm up outside the ranges
        plan(x)
    cp.cuda.Device().synchronize()
    for name, plan in (('planned', planned), ('textbook', textbook)):
        with _range(name):
            for _ in range(10):
                plan(x)
            cp.cuda.Device().synchronize()


class _range:
    """NVTX range, shown on the timeline and used to select kernels in Nsight Compute."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self) -> None:
        cp.cuda.nvtx.RangePush(self.name)

    def __exit__(self, *exc) -> None:
        cp.cuda.nvtx.RangePop()


if __name__ == '__main__':
    main()
