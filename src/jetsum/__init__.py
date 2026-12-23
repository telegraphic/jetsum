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
from .narrowband import NarrowbandConfig, NarrowbandSearch, narrowband_preset
from .peaks import find_hits
from .plan import EsamPlan, JointResult, SearchResult, plan_masks
from .signals import Sweeps, greedy_prune, greedy_prune_ordered, snr_recovery
from .tree import EsamTree
from .wisdom import export_wisdom, forget_wisdom, import_wisdom

try:
    __version__ = version('jetsum')
except PackageNotFoundError:       # source tree without an installation
    __version__ = 'unknown'

__all__ = ['HAS_CUPY', 'DMPlan', 'EsamPlan', 'EsamTree', 'FRBConfig', 'FRBSearch', 'JointResult', 'MaskBank',
           'NarrowbandConfig', 'NarrowbandSearch', 'SearchResult', 'Sweeps', 'dispersion_delay', 'export_wisdom', 'find_hits',
           'forget_wisdom', 'frb_preset', 'greedy_prune', 'greedy_prune_ordered', 'import_wisdom', 'kurtosis_at',
           'narrowband_preset', 'normalize_channels', 'plan_masks', 'snr_recovery']
