"""Narrowband technosignature searches: drifting, accelerating, pulsed and multi-line tones."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .bank import MaskBank
from .config import ConfigMixin
from .plan import EsamPlan, plan_masks
from .signals import Sweeps, greedy_prune


@dataclass
class NarrowbandConfig(ConfigMixin):
    """Settings of a narrowband search.

    Trials are laid out in two parameters that are nearly independent: the total shift over
    the observation, in channels, and the sag, the largest departure of an accelerating track
    from a straight line, also in channels.

    Args:
        n_time (int): Integrations (rows) per observation.
        tsamp (float): Length of an integration, s.
        foff (float): Channel width, Hz (signed, as in filterbank headers).
        max_drift (float): Largest mean drift rate, Hz/s.
        min_drift (float): Smallest mean drift rate, Hz/s (default: ``-max_drift``).
        max_accel (float): Largest drift acceleration of either sign, Hz/s^2. Zero searches
            straight tracks only.
        smearing (bool): Widen the mask in each integration to the channels that the tone
            crosses during it. False sums one channel per integration.
        plan (str): Drift trials: 'optimal' (every whole-channel shift, times ``step``) or
            'stepped' (hyperseti's plan, in which the step doubles every ``n_time`` trials).
        step (float): Spacing of candidate trials, in channels.
        threshold (float): Thin the candidates, keeping at least this fraction of the S/N of
            each candidate's own mask (see ``cuesam.signals.greedy_prune``). None keeps all.
        n_boxcar (int): Search intrinsic signal widths of 1, 2, 4, ... 2^(n_boxcar-1) channels.
        pulse_period (float): Period of a pulsed beacon, s. None means a continuous tone.
        pulse_duty (float): Fraction of the period for which the beacon is on.
        pulse_phases (int): Number of pulse phases (default: enough to overlap by half a pulse).
        lines (tuple of float): Offsets of the lines of a multi-line signal, Hz, relative to
            the reported frequency. Their powers are added.
    """
    n_time: int
    tsamp: float
    foff: float
    max_drift: float = 4.0
    min_drift: float | None = None
    max_accel: float = 0.0
    smearing: bool = True
    plan: str = 'optimal'
    step: float = 1.0
    threshold: float | None = None
    n_boxcar: int = 1
    pulse_period: float | None = None
    pulse_duty: float = 0.5
    pulse_phases: int | None = None
    lines: tuple[float, ...] = (0.0,)

    def __post_init__(self) -> None:
        if self.n_time < 2 or self.tsamp <= 0 or self.foff == 0:
            raise ValueError("n_time must be at least 2, tsamp positive and foff non-zero")
        if self.min_drift is None:
            if self.max_drift < 0:
                raise ValueError("max_drift must be non-negative when min_drift is not given")
        elif self.min_drift > self.max_drift:
            raise ValueError("min_drift is larger than max_drift")
        if self.plan not in ('optimal', 'stepped'):
            raise ValueError("plan must be 'optimal' or 'stepped'")
        if self.step <= 0 or self.max_accel < 0 or self.n_boxcar < 1:
            raise ValueError("step must be positive, max_accel non-negative and n_boxcar at least 1")
        if self.threshold is not None and not self.smearing:
            raise ValueError("threshold needs smearing=True: S/N recovery is computed for swept tones")
        if self.pulse_period is not None and not 0 < self.pulse_duty <= 1:
            raise ValueError("pulse_duty must be in (0, 1]")

    @property
    def span(self) -> float:
        """Time between the centres of the first and last integrations, s."""
        return (self.n_time - 1) * self.tsamp

    @property
    def drift_step(self) -> float:
        """Drift rate that moves a tone by one channel over ``span``, Hz/s (positive)."""
        return abs(self.foff) / self.span

    @property
    def accel_step(self) -> float:
        """Drift acceleration that bends a track by one channel, Hz/s^2 (positive)."""
        return 8 * abs(self.foff) / self.span**2


#: Starting points for common searches; pass any other setting as a keyword.
NARROWBAND_PRESETS: dict[str, dict] = {
    # The same trials and sums as hyperseti's brute-force dedoppler with plan='optimal'
    'hyperseti': dict(smearing=False),
    # Straight tracks with drift smearing matched in every integration, thinned to 95 % of the S/N
    'smeared': dict(smearing=True, step=0.5, threshold=0.95),
    # Curved tracks: transmitters on close-in planets, satellites, long observations
    'accelerated': dict(smearing=True, step=0.5, threshold=0.9, max_accel=1e-3),
    # Continuous-wave beacon that is on for a quarter of the time
    'pulsed': dict(smearing=True, threshold=0.9, pulse_duty=0.25),
}


def narrowband_preset(name: str, **settings) -> NarrowbandConfig:
    """Configuration from ``NARROWBAND_PRESETS``, with any setting overridden by keyword.

    Args:
        name (str): 'hyperseti', 'smeared', 'accelerated' or 'pulsed'.
        **settings: Any ``NarrowbandConfig`` setting. ``n_time``, ``tsamp`` and ``foff`` are
            required.
    """
    if name not in NARROWBAND_PRESETS:
        raise ValueError(f"unknown preset '{name}': expected one of {tuple(NARROWBAND_PRESETS)}")
    return NarrowbandConfig(**{**NARROWBAND_PRESETS[name], **settings})


def _shift_grid(cfg: NarrowbandConfig) -> np.ndarray:
    """Total shifts of the drift trials, in channels, in order of increasing drift rate."""
    hi = cfg.max_drift / cfg.drift_step
    lo = -hi if cfg.min_drift is None else cfg.min_drift / cfg.drift_step
    if cfg.plan == 'stepped':
        first, last = int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9))
        n_max, pos, at, step = max(abs(first), abs(last)), [], 0, 1
        while at <= n_max:                      # n_time trials at each step size, then double it
            pos.append(at + step * np.arange(cfg.n_time))
            at += step * cfg.n_time
            step *= 2
        grid = np.concatenate([-np.concatenate(pos), *pos, [first, last]])
        grid = np.unique(grid[(grid >= first) & (grid <= last)]).astype(float)
    else:
        k = np.arange(np.ceil(lo / cfg.step - 1e-9), np.floor(hi / cfg.step + 1e-9) + 1)
        grid = k * cfg.step
    if grid.size == 0:
        raise ValueError("no drift trials lie in the requested range")
    # Positive drift moves to lower channels when foff is negative
    return grid if cfg.foff > 0 else -grid


def _track(cfg: NarrowbandConfig, shift: np.ndarray, sag: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Channel offset from the start frequency at time ``t`` (in integrations), shape (n_trial, len(t))."""
    n = cfg.n_time - 1
    curve = np.where(sag == 0, 0, 1)[:, None] * 4 * sag[:, None] * (t / n) * (1 - t / n)
    return shift[:, None] * t / n - curve


def tone_sweeps(cfg: NarrowbandConfig, shift: np.ndarray, sag: np.ndarray | float = 0.0,
                active: np.ndarray | None = None) -> Sweeps:
    """Channels swept in each integration by tones that start at the centre of a channel.

    Args:
        cfg (NarrowbandConfig): Observation parameters.
        shift (array): Total shift of each tone over the observation, in channels.
        sag (array): Sag of each track, in channels.
        active (array): Integrations in which each tone is on.
    """
    shift = np.atleast_1d(np.asarray(shift, float))
    sag = np.broadcast_to(np.asarray(sag, float), shift.shape)
    i = np.arange(cfg.n_time)
    a, b = _track(cfg, shift, sag, i - 0.5) + 0.5, _track(cfg, shift, sag, i + 0.5) + 0.5
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    # A curved track may turn around within an integration: include its extreme point
    with np.errstate(divide='ignore', invalid='ignore'):
        turn = np.where(sag != 0, (cfg.n_time - 1) * (0.5 - shift / (8 * sag)), np.nan)
    inside = np.abs(i - turn[:, None]) < 0.5
    if inside.any():
        tt = np.where(np.isfinite(turn), turn, 0)
        n = cfg.n_time - 1
        ext = (shift * tt / n - 4 * sag * (tt / n) * (1 - tt / n))[:, None] + 0.5
        lo, hi = np.where(inside, np.minimum(lo, ext), lo), np.where(inside, np.maximum(hi, ext), hi)
    return Sweeps(lo, hi, active)


class NarrowbandSearch:
    """Trials and mask bank of a narrowband search.

    Args:
        config (NarrowbandConfig): Settings of the search.

    Attributes:
        trials (dict of arrays): One entry per mask: ``drift_rate`` (mean drift, Hz/s),
            ``drift_start`` (drift at the first integration, Hz/s), ``accel`` (Hz/s^2),
            ``shift`` and ``sag`` (channels), and ``pulse_phase`` (fraction of a period).
        bank (MaskBank): Masks; the summation axis is time and the shift axis is frequency.
        n_candidate (int): Number of trials before thinning.
    """

    def __init__(self, config: NarrowbandConfig):
        self.config = cfg = config
        n_sag = int(np.floor(cfg.max_accel / cfg.accel_step / cfg.step + 1e-9))
        sags = np.arange(-n_sag, n_sag + 1) * cfg.step
        phases = self._phases()
        shift, sag, phase = (a.ravel() for a in np.meshgrid(_shift_grid(cfg), sags, phases, indexing='ij'))
        active = None
        if cfg.pulse_period is not None:
            t = np.arange(cfg.n_time) * cfg.tsamp / cfg.pulse_period
            # Round before the comparison, so that an edge on a sample is not decided by rounding error
            active = np.round((t[None, :] - phase[:, None]) % 1.0, 9) % 1.0 < cfg.pulse_duty
            some = active.any(axis=1)
            shift, sag, phase, active = shift[some], sag[some], phase[some], active[some]
        self.n_candidate = len(shift)

        if cfg.smearing:
            sweeps = tone_sweeps(cfg, shift, sag, active)
            bank = sweeps.masks('snr')
            if cfg.threshold is not None:
                # Phases differ by large shifts in S/N: keep them apart in the neighbour search
                keep = greedy_prune(sweeps, bank, np.stack([shift, sag, phase * 1e6], axis=1), cfg.threshold)
                shift, sag, phase, bank = shift[keep], sag[keep], phase[keep], bank.subset(keep)
        else:
            offset = _track(cfg, shift, sag, np.arange(cfg.n_time))
            # Round half away from zero, as hyperseti does, so that +/- drift are symmetric
            starts = (np.sign(offset) * np.floor(np.abs(offset) + 0.5)).astype(np.int64)
            bank = MaskBank.from_tracks(starts, 1 if active is None else active.astype(int))

        lines = np.round(np.asarray(cfg.lines, float) / cfg.foff).astype(int)
        if lines.size != 1 or lines[0] != 0:
            bank = MaskBank.stack(bank, lines)
        self.bank = bank
        to_drift, to_accel = cfg.foff / cfg.span, 8 * cfg.foff / cfg.span**2
        # Adding 0.0 turns -0.0 into 0.0
        self.trials = {'drift_rate': shift * to_drift + 0.0, 'drift_start': (shift - 4 * sag) * to_drift + 0.0,
                       'accel': sag * to_accel + 0.0, 'shift': shift + 0.0, 'sag': sag + 0.0, 'pulse_phase': phase}

    def _phases(self) -> np.ndarray:
        cfg = self.config
        if cfg.pulse_period is None:
            return np.zeros(1)
        n = cfg.pulse_phases or int(np.ceil(2 / cfg.pulse_duty))
        return np.arange(n) / n

    @property
    def widths(self) -> tuple[int, ...]:
        """Boxcar widths searched, in channels."""
        return tuple(2**i for i in range(self.config.n_boxcar))

    def plan(self, n_chan: int, n_beam: int | None = 1, output: str = 'max', **kwargs) -> EsamPlan:
        """Plan the search for data of shape (n_time, n_beam, n_chan), hyperseti's axis order.

        Args:
            n_chan (int): Channels per gulp.
            n_beam (int): Beams, or None for data of shape (n_time, n_chan).
            output (str): 'max' for the best trial in each channel, 'plane' for all trials.
            **kwargs: Passed to ``plan_masks``. The output is normalized to S/N by default.
        """
        kwargs.setdefault('normalize', True)
        if output == 'max':
            kwargs.setdefault('widths', self.widths)
        return plan_masks(self.bank, n_chan, n_beam, output=output, **kwargs)

    def summary(self) -> str:
        """Description of the trials."""
        cfg, t = self.config, self.trials
        lines = [f"Narrowband search: {self.bank.n_mask} trials"
                 + (f" ({self.n_candidate} before thinning to {cfg.threshold:.0%} S/N)" if cfg.threshold else ''),
                 f"  data          {cfg.n_time} x {cfg.tsamp:g} s, channels of {cfg.foff:g} Hz",
                 f"  drift rate    {t['drift_rate'].min():g} to {t['drift_rate'].max():g} Hz/s "
                 f"(one channel: {cfg.drift_step:.3g} Hz/s)"]
        if cfg.max_accel:
            lines.append(f"  acceleration  {t['accel'].min():.3g} to {t['accel'].max():.3g} Hz/s^2 "
                         f"(one channel: {cfg.accel_step:.3g} Hz/s^2)")
        if cfg.pulse_period is not None:
            lines.append(f"  pulses        period {cfg.pulse_period:g} s, duty cycle {cfg.pulse_duty:g}, "
                         f"{len(self._phases())} phases")
        if len(cfg.lines) > 1:
            lines.append(f"  lines         {len(cfg.lines)} at {', '.join(f'{x:g}' for x in cfg.lines)} Hz")
        lines.append(f"  boxcar widths {self.widths} channels; masks span {self.bank.extent} channels")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<NarrowbandSearch: {self.bank.n_mask} trials, {self.config.n_time} integrations>"


def with_settings(config: NarrowbandConfig, **changes) -> NarrowbandConfig:
    """Copy of a configuration with some settings changed."""
    return replace(config, **changes)
