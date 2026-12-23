"""Fast radio burst and single-pulse searches: dispersion trials planned from the observing setup."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .bank import MaskBank
from .config import ConfigMixin
from .plan import EsamPlan, SearchResult, plan_masks
from .signals import Sweeps, greedy_prune_ordered

#: Dispersion constant, MHz^2 pc^-1 cm^3 s, from CODATA constants (Kulkarni 2020).
K_DM = 4148.806423911

#: Pulsar-astronomy convention, 1 / 2.41e-4 (Manchester & Taylor 1972), used by many packages.
K_DM_CONVENTION = 1 / 2.41e-4

PRUNE_CHUNK = 2048     # candidate DM trials thinned together


def dispersion_delay(dm: float | np.ndarray, f_mhz: float | np.ndarray, f_ref_mhz: float = np.inf,
                     k_dm: float = K_DM) -> np.ndarray:
    """Arrival time at frequency ``f_mhz`` relative to ``f_ref_mhz``, s."""
    return k_dm * np.asarray(dm, float) * (np.asarray(f_mhz, float)**-2.0 - float(f_ref_mhz)**-2.0)


@dataclass
class FRBConfig(ConfigMixin):
    """Settings of a dispersed-pulse search.

    The band is given by the centre of its first channel and the channel width, as in
    filterbank headers. The DM range can be given directly, or as the longest delay across the
    band that the search should cover.

    Args:
        n_chan (int): Frequency channels.
        fch1 (float): Centre frequency of the first channel, MHz.
        foff (float): Channel width, MHz (negative if frequency decreases with channel number).
        tsamp (float): Sampling time, s.
        dm_min (float): Smallest DM, pc cm^-3.
        dm_max (float): Largest DM, pc cm^-3 (default: from ``max_delay``).
        max_delay (float): Longest delay across the band, s. Used if ``dm_max`` is not given;
            if both are given, the smaller DM applies.
        method (str): How DM trials are spaced. 'esam' starts from a fine grid and keeps only
            the trials needed to recover ``threshold`` of the S/N. 'tolerance' spaces trials so
            that an offset of one step broadens a pulse by the factor ``tolerance`` (Levin
            2012, as in HEIMDALL and dedisp). 'delay' uses equal steps of ``delay_step`` samples
            across the band.
        threshold (float): With 'esam': fraction of each trial's S/N to recover, (0, 1].
        delay_step (float): With 'delay' and 'esam': step in delay across the band, in samples.
            For 'esam' this is the spacing of the candidates.
        tolerance (float): With 'tolerance': allowed broadening, for example 1.25.
        pulse_width (float): Intrinsic width assumed by the 'tolerance' method, s
            (default: one sample).
        quantise (str): Mask samples: 'all' that a pulse touches (the paper), or 'snr', which
            leaves out edge samples that cost S/N.
        n_boxcar (int): Search pulse widths of 1, 2, 4, ... 2^(n_boxcar-1) samples.
        downsample (bool): Search high DMs, where dispersion smears a pulse within one channel
            over several samples anyway, at a coarser time resolution.
        k_dm (float): Dispersion constant, MHz^2 pc^-1 cm^3 s.
    """
    n_chan: int
    fch1: float
    foff: float
    tsamp: float
    dm_min: float = 0.0
    dm_max: float | None = None
    max_delay: float | None = None
    method: str = 'esam'
    threshold: float = 0.9
    delay_step: float = 0.25
    tolerance: float = 1.25
    pulse_width: float | None = None
    quantise: str = 'snr'
    n_boxcar: int = 6
    downsample: bool = True
    k_dm: float = K_DM

    def __post_init__(self) -> None:
        if self.n_chan < 1 or self.tsamp <= 0 or self.foff == 0:
            raise ValueError("n_chan and tsamp must be positive and foff non-zero")
        if self.f_low <= 0:
            raise ValueError(f"the band reaches {self.f_low:g} MHz: check fch1, foff (both MHz) and n_chan")
        if self.method not in ('esam', 'tolerance', 'delay'):
            raise ValueError("method must be 'esam', 'tolerance' or 'delay'")
        if self.dm_max is None and self.max_delay is None:
            raise ValueError("set dm_max (pc cm^-3) or max_delay (s) to limit the search")
        limits = [x for x in (self.dm_max, None if self.max_delay is None else self.max_delay / self.delay_per_dm)
                  if x is not None]
        self.dm_max = float(min(limits))
        if not 0 <= self.dm_min <= self.dm_max:
            raise ValueError(f"need 0 <= dm_min <= dm_max, got {self.dm_min:g} and {self.dm_max:g}")
        if not 0 < self.threshold <= 1 or self.delay_step <= 0 or self.tolerance <= 1 or self.n_boxcar < 1:
            raise ValueError("need 0 < threshold <= 1, delay_step > 0, tolerance > 1 and n_boxcar >= 1")

    # ------------------------------------------------------------ derived quantities
    @property
    def f_low(self) -> float:
        """Lower edge of the band, MHz."""
        return min(self.fch1, self.fch1 + (self.n_chan - 1) * self.foff) - abs(self.foff) / 2

    @property
    def f_high(self) -> float:
        """Upper edge of the band, MHz."""
        return max(self.fch1, self.fch1 + (self.n_chan - 1) * self.foff) + abs(self.foff) / 2

    @property
    def f_centre(self) -> float:
        """Centre of the band, MHz."""
        return (self.f_low + self.f_high) / 2

    @property
    def channel_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) edge of every channel, MHz, in channel order."""
        centre = self.fch1 + np.arange(self.n_chan) * self.foff
        return centre - abs(self.foff) / 2, centre + abs(self.foff) / 2

    @property
    def delay_per_dm(self) -> float:
        """Delay across the band per unit DM, s."""
        return float(dispersion_delay(1.0, self.f_low, self.f_high, self.k_dm))

    @property
    def smearing_per_dm(self) -> float:
        """Smearing within the lowest channel per unit DM, s."""
        return float(dispersion_delay(1.0, self.f_low, self.f_low + abs(self.foff), self.k_dm))

    @property
    def centre_smearing_per_dm(self) -> float:
        """Smearing within the central channel per unit DM, s."""
        half = abs(self.foff) / 2
        return float(dispersion_delay(1.0, self.f_centre - half, self.f_centre + half, self.k_dm))

    @property
    def diagonal_dm(self) -> float:
        """DM at which a pulse is smeared by one sample within the central channel, pc cm^-3."""
        return self.tsamp / self.centre_smearing_per_dm


#: Bands of some telescopes, as starting points. Check them against the header of your data:
#: recording modes vary, and these are typical values rather than a record of any one survey.
FRB_BANDS: dict[str, dict] = {
    'askap_low': dict(n_chan=256, fch1=1055.5, foff=-1.0, tsamp=1e-3),            # Table 1 of the paper
    # CHIME's 1024 native channels; the CHIME/FRB search itself runs on 16384 finer ones
    'chime': dict(n_chan=1024, fch1=799.8046875, foff=-0.390625, tsamp=0.983e-3),
    'meerkat_l': dict(n_chan=1024, fch1=1711.58203125, foff=-0.8359375, tsamp=306e-6),
    'parkes_l': dict(n_chan=1024, fch1=1581.8046875, foff=-0.390625, tsamp=64e-6),
}


def frb_preset(band: str, **settings) -> FRBConfig:
    """Configuration for one of ``FRB_BANDS``, with any setting overridden by keyword.

    Args:
        band (str): Name of the band.
        **settings: ``FRBConfig`` settings; ``dm_max`` or ``max_delay`` is required.
    """
    if band not in FRB_BANDS:
        raise ValueError(f"unknown band '{band}': expected one of {tuple(FRB_BANDS)}")
    return FRBConfig(**{**FRB_BANDS[band], **settings})


def pulse_sweeps(cfg: FRBConfig, dm: np.ndarray, tsamp: float | None = None, phase: float | np.ndarray = 0.5) -> Sweeps:
    """Samples swept in every channel by infinitely narrow dispersed pulses.

    The pulse enters the top of the band at position ``phase`` within output sample 0, so the
    output index of a search is the arrival time at the highest frequency.

    Args:
        cfg (FRBConfig): Observing setup.
        dm (array): DM of each pulse.
        tsamp (float): Sampling time, if it differs from the configuration.
        phase (float or array): Arrival time at the top of the band, in samples.
    """
    f_lo, f_hi = cfg.channel_edges
    per_dm = lambda f: dispersion_delay(1.0, f, cfg.f_high, cfg.k_dm) / (tsamp or cfg.tsamp)   # noqa: E731
    dm = np.atleast_1d(np.asarray(dm, float))[:, None]
    phase = np.broadcast_to(np.asarray(phase, float).reshape(-1, 1), dm.shape)
    # The top edge has zero delay; clip the rounding error so that lo <= hi always holds
    early, late = np.maximum(per_dm(f_hi), 0), per_dm(f_lo)
    return Sweeps(dm * early + phase, dm * np.maximum(late, early) + phase)


def tolerance_dms(cfg: FRBConfig, dm_min: float, dm_max: float, tsamp: float) -> np.ndarray:
    """DM trials spaced by the smearing tolerance of Levin (2012), chapter 2.

    The next trial is the DM offset at which the residual delay across the band broadens the
    pulse by ``cfg.tolerance``, given the width it already has from sampling, its intrinsic
    width, and smearing within a channel.
    """
    width = cfg.pulse_width or cfg.tsamp
    base = tsamp**2 + width**2
    # An offset ddm leaves a delay of ddm * delay_per_dm across the band. Averaged over the
    # band it broadens the pulse like half of that.
    residual = cfg.delay_per_dm / 2
    dms = [dm_min]
    while dms[-1] < dm_max:
        now = base + (dms[-1] * cfg.centre_smearing_per_dm)**2
        dms.append(dms[-1] + np.sqrt((cfg.tolerance**2 - 1) * now) / residual)
    if len(dms) > 1:
        dms[-1] = dm_max
    return np.array(dms)


@dataclass
class DMStage:
    """Part of the DM range that is searched at one time resolution.

    Attributes:
        factor (int): Samples averaged before the search.
        tsamp (float): Sampling time after averaging, s.
        dms (array): DM trials, pc cm^-3.
        bank (MaskBank): Mask of each trial; the summation axis is frequency.
        n_candidate (int): Number of trials before thinning.
    """
    factor: int
    tsamp: float
    dms: np.ndarray
    bank: MaskBank = field(repr=False)
    n_candidate: int


class DMPlan:
    """DM trials and mask banks of a dispersed-pulse search.

    Args:
        config (FRBConfig): Settings of the search.

    Attributes:
        stages (list of DMStage): Consecutive DM ranges, at time resolutions that get coarser
            by powers of two.
    """

    def __init__(self, config: FRBConfig):
        self.config = cfg = config
        # Halve the time resolution whenever smearing in the central channel reaches two samples
        edges, factors = [cfg.dm_min], []
        factor = 1
        while cfg.downsample and 2 * factor * cfg.diagonal_dm < cfg.dm_max:
            top = 2 * factor * cfg.diagonal_dm
            if top > cfg.dm_min:
                edges.append(top)
                factors.append(factor)
            factor *= 2
        edges.append(cfg.dm_max)
        factors.append(factor)
        self.stages = [self._stage(a, b, f, last=b == cfg.dm_max) for a, b, f in zip(edges[:-1], edges[1:], factors)]

    def _stage(self, dm_min: float, dm_max: float, factor: int, last: bool) -> DMStage:
        cfg = self.config
        tsamp = cfg.tsamp * factor
        if cfg.method == 'tolerance':
            dms = tolerance_dms(cfg, dm_min, dm_max, tsamp)
        else:
            step = cfg.delay_step * tsamp / cfg.delay_per_dm
            dms = dm_min + step * np.arange(int(np.floor((dm_max - dm_min) / step + 1e-9)) + 1)
        if not last:                                 # the next stage starts with this DM
            dms = dms[dms < dm_max]
        n = len(dms)
        if cfg.method == 'esam':
            # Thin the grid in independent chunks: this bounds the memory, and NumPy releases
            # the GIL in the heavy parts. Each chunk keeps its first trial, so results do not
            # depend on the number of threads.
            def thin(chunk: np.ndarray) -> np.ndarray:
                sweeps = pulse_sweeps(cfg, chunk, tsamp)
                return chunk[greedy_prune_ordered(sweeps, sweeps.masks(cfg.quantise), cfg.threshold)]
            chunks = [dms[i:i + PRUNE_CHUNK] for i in range(0, n, PRUNE_CHUNK)]
            with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
                dms = np.concatenate(list(pool.map(thin, chunks)))
        return DMStage(factor, tsamp, dms, pulse_sweeps(cfg, dms, tsamp).masks(cfg.quantise), n)

    @property
    def dms(self) -> np.ndarray:
        """All DM trials, pc cm^-3."""
        return np.concatenate([s.dms for s in self.stages])

    @property
    def n_trial(self) -> int:
        """Total number of DM trials."""
        return sum(len(s.dms) for s in self.stages)

    @property
    def max_delay(self) -> float:
        """Delay across the band at the highest DM, s."""
        return self.config.dm_max * self.config.delay_per_dm

    @property
    def widths(self) -> tuple[int, ...]:
        """Boxcar widths searched in every stage, in samples of that stage."""
        return tuple(2**i for i in range(self.config.n_boxcar))

    @property
    def overlap(self) -> int:
        """Input samples by which consecutive blocks must overlap so that no pulse is cut."""
        need = max(s.factor * (s.bank.extent[1] - 1 + self.widths[-1]) for s in self.stages)
        coarse = self.stages[-1].factor
        return -(-need // coarse) * coarse

    def table(self) -> dict[str, np.ndarray]:
        """One entry per stage: DM range, time resolution, number of trials and mean step."""
        s = self.stages
        return {'dm_low': np.array([x.dms[0] for x in s]), 'dm_high': np.array([x.dms[-1] for x in s]),
                'n_dm': np.array([len(x.dms) for x in s]),
                'dm_step': np.array([np.diff(x.dms).mean() if len(x.dms) > 1 else np.nan for x in s]),
                'downsample': np.array([x.factor for x in s]), 'tsamp_ms': np.array([x.tsamp * 1e3 for x in s])}

    def summary(self) -> str:
        """Description of the band, its dispersion, and the DM trials: read this before a search."""
        cfg = self.config
        how = {'esam': f"ESAM({cfg.threshold:g}, {cfg.delay_step:g} samples)", 'delay': f"{cfg.delay_step:g} samples of delay",
               'tolerance': f"smearing tolerance {cfg.tolerance:g}"}[cfg.method]
        lines = [
            f"DM plan: {self.n_trial} trials, {cfg.dm_min:g} to {cfg.dm_max:.6g} pc cm^-3, spaced by {how}",
            f"  band                      {cfg.f_low:.6g} to {cfg.f_high:.6g} MHz, {cfg.n_chan} channels of {abs(cfg.foff):.6g} MHz",
            f"  sampling time             {cfg.tsamp * 1e3:.6g} ms",
            f"  delay across band         {cfg.delay_per_dm * 1e3:.4g} ms per unit DM, {self.max_delay:.4g} s at the highest DM",
            f"  smearing in one channel   {cfg.centre_smearing_per_dm * cfg.dm_max * 1e3:.4g} ms at band centre, "
            f"{cfg.smearing_per_dm * cfg.dm_max * 1e3:.4g} ms at the bottom, at the highest DM",
            f"  diagonal DM               {cfg.diagonal_dm:.5g} pc cm^-3 (one sample of smearing at band centre)",
            f"  overlap between blocks    {self.overlap} samples ({self.overlap * cfg.tsamp:.4g} s)",
            f"  {'DM low':>9} {'DM high':>9} {'trials':>7} {'step':>8} {'downsample':>11} {'tsamp':>10}  boxcars"]
        t = self.table()
        for i, s in enumerate(self.stages):
            lines.append(f"  {t['dm_low'][i]:9.2f} {t['dm_high'][i]:9.2f} {t['n_dm'][i]:7d} {t['dm_step'][i]:8.3f} "
                         f"{s.factor:11d} {s.tsamp * 1e3:7.3f} ms  to {self.widths[-1] * s.tsamp * 1e3:.3g} ms")
        return "\n".join(lines)

    def plan(self, n_time: int, **kwargs) -> FRBSearch:
        """Plan the search for blocks of ``n_time`` samples (see ``FRBSearch``)."""
        return FRBSearch(self, n_time, **kwargs)

    def __repr__(self) -> str:
        return f"<DMPlan: {self.n_trial} trials to DM {self.config.dm_max:g} in {len(self.stages)} stages>"


def downsample(x, factor: int):
    """Average ``factor`` samples along the last axis, scaled to keep white noise at unit variance."""
    if factor == 1:
        return x
    n = x.shape[-1] // factor
    shape = (*x.shape[:-1], n, factor)
    return x[..., :n * factor].reshape(shape).sum(axis=-1, dtype='float32') * np.float32(factor**-0.5)


class FRBSearch:
    """Executable search: one ESAM plan for each stage of a ``DMPlan``.

    Args:
        dm_plan (DMPlan): Trials to search.
        n_time (int): Samples per block of data. Must exceed ``dm_plan.overlap``.
        n_beam (int): Number of beams; None means no beam axis.
        dtype (str): Data type of the input. Stages with downsampling always use float32.
        **kwargs: Passed to ``plan_masks`` for every stage.
    """

    def __init__(self, dm_plan: DMPlan, n_time: int, n_beam: int | None = None, dtype: str = 'float32', **kwargs):
        if n_time <= dm_plan.overlap:
            raise ValueError(f"blocks of {n_time} samples are too short: pulses at the highest DM and widest boxcar "
                             f"span {dm_plan.overlap} samples")
        self.dm_plan, self.n_time, self.n_beam = dm_plan, int(n_time), n_beam
        self.plans: list[EsamPlan] = [
            plan_masks(s.bank, n_time // s.factor, n_beam, output='max', widths=dm_plan.widths,
                       dtype=dtype if s.factor == 1 else 'float32', **kwargs) for s in dm_plan.stages]

    def execute(self, x) -> list[SearchResult]:
        """Search one block of normalized data, shape (n_chan, [n_beam,] n_time).

        Returns:
            list of SearchResult: One per stage, at the time resolution of the stage. ``mask``
            indexes ``stage.dms`` and ``width`` indexes ``dm_plan.widths``.
        """
        return [plan(downsample(x, s.factor)) for plan, s in zip(self.plans, self.dm_plan.stages)]

    __call__ = execute

    def candidates(self, results: list[SearchResult], threshold: float = 8.0, t0: float = 0.0) -> np.ndarray:
        """Pulses above a S/N threshold, brightest first.

        Detections of one pulse at nearby times, DMs and widths are merged: a candidate
        absorbs weaker ones that arrive within its own duration, or within the time by which
        its residual dispersion moves the arrival time.

        Args:
            results (list of SearchResult): Output of ``execute``.
            threshold (float): Smallest S/N to report.
            t0 (float): Time of the first sample of the block, s.

        Returns:
            array: Structured array with fields ``snr``, ``time`` (arrival at the top of the
            band, s), ``dm``, ``width`` (s), ``beam`` and ``downsample``.
        """
        from .gpu import cp, to_numpy
        found = []
        for stage, r in zip(self.dm_plan.stages, results):
            where = cp.nonzero(r.snr >= threshold)
            snr, mask, width = (to_numpy(a[where]) for a in r)
            where = [to_numpy(w) for w in where]
            row = np.zeros(len(snr), CANDIDATE_DTYPE)
            row['snr'], row['dm'], row['downsample'] = snr, stage.dms[mask], stage.factor
            row['width'] = np.asarray(self.dm_plan.widths)[width] * stage.tsamp
            row['time'] = t0 + where[-1] * stage.tsamp
            row['beam'] = where[0] if len(where) == 2 else 0
            found.append(row)
        return merge_candidates(np.concatenate(found), self.dm_plan.config)

    def describe(self) -> str:
        """Description of the plan of every stage."""
        return "\n".join(p.describe() for p in self.plans)

    def destroy(self) -> None:
        """Release the GPU memory of all plans."""
        for p in self.plans:
            p.destroy()

    def __enter__(self) -> FRBSearch:
        return self

    def __exit__(self, *exc) -> None:
        self.destroy()

    def __repr__(self) -> str:
        return f"<FRBSearch: {self.dm_plan.n_trial} DM trials, blocks of {self.n_time} samples>"


CANDIDATE_DTYPE = np.dtype([('snr', 'f4'), ('time', 'f8'), ('dm', 'f8'), ('width', 'f8'), ('beam', 'i4'),
                            ('downsample', 'i4')])


def merge_candidates(cands: np.ndarray, cfg: FRBConfig) -> np.ndarray:
    """Keep the brightest of every group of detections that one pulse could have caused.

    A pulse is also detected at wrong DMs, where it arrives at a shifted time: the 'bow tie'
    of the DM-time plane. An offset of ddm shifts it by up to ``ddm * delay_per_dm``.

    Args:
        cands (array): Candidates, dtype ``CANDIDATE_DTYPE``.
        cfg (FRBConfig): Observing setup.
    """
    left = cands[np.argsort(-cands['snr'], kind='stable')]
    kept = []
    while left.size:
        best = left[0]
        kept.append(best)
        reach = (np.abs(left['dm'] - best['dm']) * cfg.delay_per_dm + left['width'] + best['width']
                 + 2 * cfg.tsamp * np.maximum(left['downsample'], best['downsample']))
        same = (left['beam'] == best['beam']) & (np.abs(left['time'] - best['time']) <= reach)
        left = left[~same]
    return np.array(kept, dtype=CANDIDATE_DTYPE)


def normalize_channels(x, axis: int = -1):
    """Subtract the median of every channel and divide by its robust standard deviation.

    Uses the interquartile range, so that a bright pulse does not raise its own threshold.
    Channels without variation (dead or flagged) become zero.

    Args:
        x (array): Dynamic spectrum, NumPy or CuPy.
        axis (int): Time axis.

    Returns:
        array: float32 array of the same shape.
    """
    from .gpu import cp, is_cupy_array
    xp = cp if is_cupy_array(x) else np
    x = x.astype('float32')
    q1, mid, q3 = xp.percentile(x, xp.asarray([25.0, 50.0, 75.0]), axis=axis, keepdims=True)
    sigma = (q3 - q1) / 1.349
    return xp.where(sigma > 0, (x - mid) / xp.where(sigma > 0, sigma, 1), 0).astype('float32')
