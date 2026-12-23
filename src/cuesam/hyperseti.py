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
from .plan import plan_masks

if TYPE_CHECKING:
    import pandas as pd
    from hyperseti.data_array import DataArray


def config_from_hyperseti(data_array: DataArray, config: dict[str, Any] | None = None, **settings) -> NarrowbandConfig:
    """Translate hyperseti settings to a ``NarrowbandConfig``.

    Reads ``max_dd``, ``min_dd``, ``plan``, ``apply_smearing_corr`` and ``kernel`` from the
    ``dedoppler`` section and ``boxcar_search`` from ``hitsearch``. The smearing correction
    becomes ``smearing='boxcar'`` with ``rank='mean'``, and the 'ddsk' kernel becomes
    ``kurtosis='track'``, which are hyperseti's own definitions. Thinning with ``threshold``
    needs exact smearing, so it selects that instead. An extra top-level section named ``esam``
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
    smear, sk = bool(dd.get('apply_smearing_corr', True)), dd.get('kernel', 'ddsk') == 'ddsk'
    out = dict(
        n_time=data_array.shape[0], tsamp=float(data_array.time.step.to('s').value),
        foff=float(data_array.frequency.step.to('Hz').value),
        max_drift=values(dd.get('max_dd', 10.0)),
        min_drift=None if min_dd in (None, 'auto') else values(min_dd),
        plan=dd.get('plan', 'stepped'), smearing='boxcar' if smear else False,
        rank='mean' if smear else 'snr', kurtosis='track' if sk else None,
        n_boxcar=int(boxcar.get('n_trials', 10)) if boxcar.get('enabled', False) else 1)
    esam = dict(config.get('esam', {}), **settings)
    if esam.get('threshold') is not None or 'step' in esam:
        out['plan'] = 'optimal'                    # thinning replaces the stepped plan
    if esam.get('threshold') is not None and smear:
        out['smearing'] = True
    return NarrowbandConfig.from_dict({**out, **esam})


def power_offsets(data_array: DataArray) -> dict[str, Any]:
    """What the spectral kurtosis needs to know about the data, as arguments of ``cuesam.kurtosis_at``.

    hyperseti's preprocessing stores the level and scale that it removed. ``level / scale`` and
    the background of each integration are added back, so that the SK is computed on the power.

    Returns:
        dict: ``n_acc``, ``shift_offset`` of shape (beam, channel) and ``row_offset`` of shape
        (beam, time). The offsets are None for data that were not normalized by hyperseti.
    """
    from hyperseti.rfi import n_accumulations, sk_offset
    n_time, n_beam, _ = data_array.shape
    pp = data_array.attrs.get('preprocess')
    row = pp.get('time_offset') if isinstance(pp, dict) else None
    # hyperseti ignores a time offset of any other shape
    if row is not None and row.shape != (n_beam, n_time):
        row = None
    return dict(n_acc=n_accumulations(data_array), shift_offset=sk_offset(data_array, xp=cp), row_offset=row)


def dedoppler(data_array: DataArray, search: NarrowbandSearch, boxcar_size: int = 1, kernel: str = 'dedoppler',
              **kwargs) -> DataArray | tuple[DataArray, DataArray]:
    """Evaluate every trial of a search, like ``hyperseti.dedoppler.dedoppler``.

    Args:
        data_array (DataArray): Normalized data on the GPU, shape (time, beam_id, frequency).
        search (NarrowbandSearch): Trials to evaluate.
        boxcar_size (int): Signal width, in channels, of a boxcar combined with the smearing
            correction of the search and centred on the channel, as in hyperseti.
        kernel (str): 'dedoppler', or 'ddsk' for the spectral kurtosis (SK) as well.
        **kwargs: Passed to ``plan_masks``.

    Returns:
        DataArray or tuple: S/N with dimensions (drift_rate, beam_id, frequency).
        ``attrs['esam_trials']`` holds the parameters of every trial, since trials may share a
        mean drift rate. With ``kernel='ddsk'``, also the SK along the track of one channel per
        integration of each trial, which neither the boxcar nor the smearing affects.
    """
    require_cupy('dedoppler')
    if kernel not in ('dedoppler', 'ddsk'):
        raise ValueError("kernel must be 'dedoppler' or 'ddsk'")
    x = _data(data_array, search)
    n_beam, n_chan = x.shape[1:]
    bank = search.bank.widened(boxcar_size) if boxcar_size > 1 else search.bank
    kwargs = {'normalize': True, **kwargs}
    sk = None
    with plan_masks(bank, n_chan, n_beam, output='plane', **kwargs) as plan:
        plane = plan(x)
        if kernel == 'ddsk' and bank is search.bank and plan.kernels.unit:      # the masks are the tracks
            sk = plan.kurtosis(x, **power_offsets(data_array))
    if kernel == 'ddsk' and sk is None:
        with plan_masks(search.track_bank, n_chan, n_beam, output='plane', **kwargs) as plan:
            sk = plan.kurtosis(x, **power_offsets(data_array))
    out = _wrap(plane, data_array, search, boxcar_size, bool(search.config.smearing))
    return out if sk is None else (out, _wrap(sk, data_array, search, 1, False))


def _wrap(plane: cp.ndarray, data_array: DataArray, search: NarrowbandSearch, boxcar_size: int,
          smearing: bool) -> DataArray:
    """DataArray of a plane with dimensions (drift_rate, beam_id, frequency)."""
    from hyperseti.data_array import DataArray
    from hyperseti.dimension_scale import ArrayBasedDimensionScale
    scales = {'drift_rate': ArrayBasedDimensionScale('drift_rate', search.trials['drift_rate'], 'Hz/s'),
              'beam_id': data_array.beam_id, 'frequency': data_array.frequency}
    attrs = {k: v for k, v in data_array.attrs.items() if k != 'preprocess'}
    attrs.update(boxcar_size=boxcar_size, smearing_corr=smearing, n_integration=data_array.shape[0],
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
        plan (EsamPlan): Plan from ``search.plan`` to reuse between gulps of equal shape. Its
            ``rank_threshold`` is set to ``threshold``.
        **kwargs: Passed to ``plan_masks`` when no plan is given.

    Returns:
        DataFrame: One row per hit, with hyperseti's column names (``drift_rate``, ``f_start``,
        ``snr``, ``driftrate_idx``, ``channel_idx``, ``beam_idx``, ``boxcar_size``), plus
        ``drift_start``, ``accel`` and ``pulse_phase``. ``ddsk``, the spectral kurtosis, is
        added if ``search.config.kurtosis`` is set.
    """
    import pandas as pd
    x = _data(data_array, search)
    own = plan is None
    plan = plan or search.plan(x.shape[2], x.shape[1], output='max', **kwargs)
    plan.rank_threshold = float(threshold)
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
    if search.config.kurtosis:
        table['ddsk'] = search.kurtosis(x, hits, **power_offsets(data_array))
    table.update({k: search.trials[k][hits['mask']] for k in ('drift_start', 'accel', 'pulse_phase')})
    return pd.DataFrame(table)


def _data(data_array: DataArray, search: NarrowbandSearch) -> cp.ndarray:
    """Contiguous float32 data of a DataArray, checked against the search."""
    if data_array.shape[0] != search.config.n_time:
        raise ValueError(f"the search is for {search.config.n_time} integrations, the data have {data_array.shape[0]}")
    return cp.ascontiguousarray(cp.asarray(data_array.data, dtype=cp.float32))
