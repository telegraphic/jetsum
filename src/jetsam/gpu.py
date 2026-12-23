"""Optional CuPy import, so that planning and the CPU reference work without a GPU."""
from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


def require_cupy(what: str = "This function") -> ModuleType:
    """Return the cupy module, or raise a helpful error if it is missing.

    Args:
        what (str): Name of the caller, used in the error message.

    Raises:
        ImportError: If CuPy is not installed.
    """
    if not HAS_CUPY:
        raise ImportError(f"{what} needs CuPy: install jetsam[cuda12] or jetsam[cuda13], "
                          "or use the CPU reference in jetsam.reference")
    return cp


def is_cupy_array(x: Any) -> bool:
    """True if ``x`` is a CuPy array (False when CuPy is not installed)."""
    return HAS_CUPY and isinstance(x, cp.ndarray)


def to_numpy(x: Any) -> np.ndarray:
    """Copy ``x`` to a NumPy array if it is on the GPU."""
    return cp.asnumpy(x) if is_cupy_array(x) else np.asarray(x)
