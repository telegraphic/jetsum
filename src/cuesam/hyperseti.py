"""Use ESAM in place of the dedoppler stage of hyperseti.

The functions here take and return hyperseti ``DataArray`` objects. hyperseti is imported
only when it is needed, so the rest of the package does not depend on it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .gpu import cp, require_cupy
from .narrowband import NarrowbandConfig, NarrowbandSearch
from .peaks import find_hits

if TYPE_CHECKING:
    import pandas as pd
    from hyperseti.data_array import DataArray


def config_from_hyperseti(data_array: DataArray, config: dict[str, Any] | None = None, **settings) -> NarrowbandConfig:
    """Translate hyperseti settings to a ``NarrowbandConfig``.

    Reads ``max_dd``, ``min_dd``, ``plan`` and ``apply_smearing_corr`` from the ``dedoppler``
    section and ``boxcar_search`` from ``hitsearch``. An extra top-level section named ``esam``
    may hold any ``NarrowbandConfig`` setting and takes precedence. hyperseti rejects sections
    that it does not know, so remove ``esam`` before passing the same dictionary to hyperseti.

    Args:
        data_array (DataArray): Data to search; gives the time and frequency resolution.
        config (dict): hyperseti configuration (v2 layout); missing keys use hyperseti's defaults.
        **settings: ``NarrowbandConfig`` settings that override everything else.
    """
    config = config or {}
    dd, boxcar = config.get('dedoppler', {}), config.get('hitsearch', {}).get('boxcar_search', {})
    values = lambda x: float(getattr(x, 'value', x))   # noqa: E731
    min_dd = dd.get('min_dd', 'auto')
    out = dict(
        n_time=data_array.shape[0], tsamp=float(data_array.time.step.to('s').value),
        foff=float(data_array.frequency.step.to('Hz').value),
        max_drift=values(dd.get('max_dd', 10.0)),
        min_drift=None if min_dd in (None, 'auto') else values(min_dd),
        plan=dd.get('plan', 'stepped'), smearing=bool(dd.get('apply_smearing_corr', True)),
        n_boxcar=int(boxcar.get('n_trials', 10)) if boxcar.get('enabled', False) else 1)
    esam = dict(config.get('esam', {}), **settings)
    if esam.get('threshold') is not None or 'step' in esam:
        out['plan'] = 'optimal'                    # thinning replaces the stepped plan
    return NarrowbandConfig.from_dict({**out, **esam})


def dedoppler(data_array: DataArray, search: NarrowbandSearch, **kwargs) -> DataArray:
    """Evaluate every trial of a search, like ``hyperseti.dedoppler.dedoppler``.

    Args:
        data_array (DataArray): Normalized data on the GPU, shape (time, beam_id, frequency).
        search (NarrowbandSearch): Trials to evaluate.
        **kwargs: Passed to ``plan_masks``.

    Returns:
        DataArray: S/N with dimensions (drift_rate, beam_id, frequency). ``attrs['esam_trials']``
        holds the parameters of every trial, since trials may share a mean drift rate.
    """
    require_cupy('dedoppler')
    from hyperseti.data_array import DataArray
    from hyperseti.dimension_scale import ArrayBasedDimensionScale
    x = _data(data_array, search)
    with search.plan(x.shape[2], x.shape[1], output='plane', **kwargs) as plan:
        plane = plan(x)
    scales = {'drift_rate': ArrayBasedDimensionScale('drift_rate', search.trials['drift_rate'], 'Hz/s'),
              'beam_id': data_array.beam_id, 'frequency': data_array.frequency}
    attrs = {k: v for k, v in data_array.attrs.items() if k != 'preprocess'}
    attrs.update(boxcar_size=1, smearing_corr=search.config.smearing, n_integration=x.shape[0],
                 integration_time=data_array.time.elapsed, time_start=data_array.time.time_start,
                 esam_trials=search.trials)
    return DataArray(plane, ('drift_rate', 'beam_id', 'frequency'), scales, attrs, units=data_array.units,
                     slice_info=data_array.slice_info, parent_shape=data_array.parent_shape)


def search_hits(data_array: DataArray, search: NarrowbandSearch, threshold: float = 10.0,
                min_distance: int | None = None, plan=None, **kwargs) -> pd.DataFrame:
    """Search one gulp and return a hit table, without storing the drift-frequency plane.

    Args:
        data_array (DataArray): Normalized data on the GPU, shape (time, beam_id, frequency).
        search (NarrowbandSearch): Trials to evaluate.
        threshold (float): S/N threshold.
        min_distance (int): Suppression radius around each hit, in channels (default: the
            channels spanned by the masks).
        plan (EsamPlan): Plan from ``search.plan`` to reuse between gulps of equal shape.
        **kwargs: Passed to ``plan_masks`` when no plan is given.

    Returns:
        DataFrame: One row per hit, with hyperseti's column names (``drift_rate``, ``f_start``,
        ``snr``, ``driftrate_idx``, ``channel_idx``, ``beam_idx``, ``boxcar_size``), plus
        ``drift_start``, ``accel`` and ``pulse_phase``.
    """
    import pandas as pd
    x = _data(data_array, search)
    own = plan is None
    plan = plan or search.plan(x.shape[2], x.shape[1], output='max', **kwargs)
    hits = find_hits(plan(x), threshold, min_distance or int(np.diff(search.bank.extent)[0]), plan.widths)
    if own:
        plan.destroy()
    # A boxcar of width w at output channel c covers c .. c + w - 1: report its centre
    channel = hits['channel'] + hits['width'] // 2
    f = data_array.frequency
    table = {'drift_rate': search.trials['drift_rate'][hits['mask']],
             'f_start': float(f.start.to('MHz').value) + channel * float(f.step.to('MHz').value),
             'snr': hits['snr'], 'driftrate_idx': hits['mask'], 'channel_idx': channel, 'beam_idx': hits['beam'],
             'boxcar_size': hits['width']}
    table.update({k: search.trials[k][hits['mask']] for k in ('drift_start', 'accel', 'pulse_phase')})
    return pd.DataFrame(table)


def _data(data_array: DataArray, search: NarrowbandSearch) -> cp.ndarray:
    """Contiguous float32 data of a DataArray, checked against the search."""
    if data_array.shape[0] != search.config.n_time:
        raise ValueError(f"the search is for {search.config.n_time} integrations, the data have {data_array.shape[0]}")
    return cp.ascontiguousarray(cp.asarray(data_array.data, dtype=cp.float32))
