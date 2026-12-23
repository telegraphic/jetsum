"""Shared fixtures. Tests marked ``gpu`` are skipped where CuPy or a GPU is missing."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from jetsam.gpu import HAS_CUPY, cp

ROOT = Path(__file__).resolve().parents[1]
collect_ignore = ['test_esamp.py']      # placeholder of the upstream repository; its import cannot work


def _gpu_available() -> bool:
    if not HAS_CUPY:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


def pytest_collection_modifyitems(items):
    if not _gpu_available():
        skip = pytest.mark.skip(reason='needs CuPy and an NVIDIA GPU')
        for item in items:
            if 'gpu' in item.keywords:
                item.add_marker(skip)


def _load(name: str):
    """Import a module of the upstream reference implementation, which is not a package."""
    pytest.importorskip('matplotlib')
    spec = importlib.util.spec_from_file_location(f'upstream_{name}', ROOT / 'esam' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def upstream_esam():
    return _load('esam')


@pytest.fixture(scope='session')
def upstream_traces():
    return _load('traces')


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture(autouse=True)
def no_wisdom():
    """Keep plans of one test from influencing another."""
    import jetsam
    jetsam.forget_wisdom()
    yield
    jetsam.forget_wisdom()
