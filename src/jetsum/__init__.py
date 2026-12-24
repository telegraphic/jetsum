"""jetsum: Efficient Summation of Arbitrary Masks (ESAM) on the GPU, for CuPy.

Plan once, execute many times, as with FFTW::

    import cupy as cp, jetsum

    bank = jetsum.MaskBank.from_tracks(starts, widths)     # what to sum
    plan = jetsum.plan_masks(bank, n_shift=65536)          # how to sum it
    y = plan(x)                                            # sum it, for each block of data

``jetsum.FRBConfig`` and ``jetsum.NarrowbandConfig`` build the banks for dispersed pulses and
for drifting tones.
"""
from importlib.metadata import PackageNotFoundError, version

from .bank import MaskBank
from .frb import DMPlan, FRBConfig, FRBSearch, dispersion_delay, frb_preset, normalize_channels
from .gpu import HAS_CUPY
from .kurtosis import kurtosis_at
from .lorentzian import (DEFAULT_LORENTZIAN_WIDTHS, LorentzianPlan, effective_width, filter_norms,
                         lorentzian_bank, lorentzian_kernel, plan_lorentzian)
from .narrowband import NarrowbandConfig, NarrowbandSearch, narrowband_preset
from .peaks import find_hits
from .plan import EsamPlan, JointResult, LorentzianResult, SearchResult, plan_masks
from .signals import Sweeps, greedy_prune, greedy_prune_ordered, snr_recovery
from .tree import EsamTree
from .wisdom import export_wisdom, forget_wisdom, import_wisdom

try:
    __version__ = version('jetsum')
except PackageNotFoundError:       # source tree without an installation
    __version__ = 'unknown'

__all__ = ['DEFAULT_LORENTZIAN_WIDTHS', 'HAS_CUPY', 'DMPlan', 'EsamPlan', 'EsamTree', 'FRBConfig', 'FRBSearch',
           'JointResult', 'LorentzianPlan', 'LorentzianResult', 'MaskBank', 'NarrowbandConfig', 'NarrowbandSearch',
           'SearchResult',
           'Sweeps', 'dispersion_delay', 'effective_width', 'export_wisdom', 'filter_norms', 'find_hits',
           'forget_wisdom', 'frb_preset', 'greedy_prune', 'greedy_prune_ordered', 'import_wisdom', 'kurtosis_at',
           'lorentzian_bank', 'lorentzian_kernel', 'narrowband_preset', 'normalize_channels', 'plan_lorentzian',
           'plan_masks', 'snr_recovery']
