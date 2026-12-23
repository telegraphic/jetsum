"""Test vectors: simulated data with known contents, and reference outputs for the kernels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bank import MaskBank
from .frb import DMPlan, FRBConfig, frb_preset, pulse_sweeps
from .narrowband import NarrowbandConfig, NarrowbandSearch, tone_sweeps
from .reference import brute_force
from .signals import Sweeps


def add_signal(x: np.ndarray, sweeps: Sweeps, snr: float, start: float, index: int = 0) -> None:
    """Add a swept signal to data of shape (n_slice, n_shift), in place.

    Args:
        x (array): Data with unit-variance noise.
        sweeps (Sweeps): Signal shapes.
        snr (float): S/N that a perfect matched filter would recover from noise-free data.
        start (float): Position of the signal's origin on the shift axis.
        index (int): Which of the signals to add.
    """
    # The position within a sample decides how the power is divided between samples
    whole = int(np.floor(start))
    lo, hi, active = (a[index:index + 1] for a in (sweeps.lo, sweeps.hi, sweeps.active))
    placed = Sweeps(lo + start - whole, hi + start - whole, active)
    x += (snr / placed.ideal_snr[0]) * placed.render(0, x.shape[1], whole)


def narrowband_vector(cfg: NarrowbandConfig, n_chan: int, signals: list[dict], noise: float = 1.0,
                      seed: int = 0) -> np.ndarray:
    """Simulated spectrogram with drifting tones, shape (n_time, 1, n_chan), float32.

    Args:
        cfg (NarrowbandConfig): Observation parameters.
        n_chan (int): Channels.
        signals (list of dict): Each has ``channel`` (start channel) and ``snr``, and may have
            ``drift`` (mean drift, Hz/s), ``accel`` (Hz/s^2) and ``active`` (integrations in
            which the tone is on).
        noise (float): Standard deviation of the Gaussian noise.
        seed (int): Seed of the noise.
    """
    x = np.random.default_rng(seed).normal(0, noise, (cfg.n_time, n_chan)).astype(np.float32)
    for s in signals:
        shift = s.get('drift', 0.0) * cfg.span / cfg.foff
        sag = s.get('accel', 0.0) * cfg.span**2 / (8 * cfg.foff)
        active = None if s.get('active') is None else np.asarray(s['active'], bool)[None]
        add_signal(x, tone_sweeps(cfg, np.array([shift]), sag, active), s['snr'], s['channel'])
    return x[:, None, :]


def frb_vector(cfg: FRBConfig, n_time: int, pulses: list[dict], noise: float = 1.0, seed: int = 0,
               dtype: str = 'float32') -> np.ndarray:
    """Simulated dynamic spectrum with dispersed pulses, shape (n_chan, n_time).

    Args:
        cfg (FRBConfig): Observing setup.
        n_time (int): Samples.
        pulses (list of dict): Each has ``dm``, ``time`` (arrival at the top of the band, s) and
            ``snr`` (of the whole pulse, even if it runs past the end of the data), and may have
            ``width`` (samples, a top-hat).
        noise (float): Standard deviation of the Gaussian noise.
        seed (int): Seed of the noise.
        dtype (str): 'float32', or 'uint8' for data scaled to mean 96 and standard deviation 16.
    """
    x = np.random.default_rng(seed).normal(0, noise, (cfg.n_chan, n_time)).astype(np.float32)
    for p in pulses:
        w = int(p.get('width', 1))
        sweep = pulse_sweeps(cfg, p['dm'], phase=p['time'] / cfg.tsamp)
        n = max(n_time, int(np.ceil(sweep.hi.max())) + w)      # render all of it, even if the data end sooner
        shape = sweep.render(0, n)
        if w > 1:                                    # running sum over the last w samples
            total = np.cumsum(shape, axis=1, dtype=np.float64)
            shape = total - np.pad(total, ((0, 0), (w, 0)))[:, :-w]
        x += (p['snr'] / np.sqrt(np.sum(shape**2)) * shape[:, :n_time]).astype(np.float32)
    if dtype == 'uint8':
        return np.clip(np.round(x * 16 + 96), 0, 255).astype(np.uint8)
    return x


def random_bank(rng: np.random.Generator, n_mask: int = 48, n_slice: int = 24, binary: bool = True,
                empty: float = 0.1) -> MaskBank:
    """Random-walk tracks with random kernels and some empty slices, to exercise every code path."""
    starts = rng.integers(-20, 20, (n_mask, 1)) + np.cumsum(rng.integers(-3, 4, (n_mask, n_slice)), axis=1)
    kernels = [np.ones(w) if binary else rng.integers(1, 5, w).astype(float) for w in (1, 2, 3, 7, 12)]
    kid = rng.integers(0, len(kernels), (n_mask, n_slice))
    kid[rng.random(kid.shape) < empty] = -1
    kid[:, 0] = np.maximum(kid[:, 0], 0)
    return MaskBank(starts, kid, kernels)


def kernel_vectors(seed: int = 0) -> dict[str, tuple[MaskBank, np.ndarray, np.ndarray]]:
    """Banks, data and exact (float64, brute-force) outputs for checking an implementation.

    Returns:
        dict: name -> (bank, data of shape (n_row, n_shift), output of shape (n_mask, n_shift)).
    """
    rng = np.random.default_rng(seed)
    out = {}
    for name, binary, n_slice, dtype in (('binary', True, 24, 'float32'), ('weighted', False, 24, 'float32'),
                                         ('uint8', True, 32, 'uint8'), ('single_slice', True, 1, 'float32'),
                                         ('odd', True, 13, 'int16')):
        bank = random_bank(rng, n_slice=n_slice, binary=binary)
        x = (rng.normal(size=(n_slice, 700)).astype(np.float32) if dtype == 'float32'
             else rng.integers(0, 200, (n_slice, 700)).astype(dtype))
        out[name] = bank, x, brute_force(bank, x)
    comb = MaskBank.stack(random_bank(rng, n_mask=20, n_slice=8, empty=0), [0, 60, -45])
    x = rng.normal(size=(8, 700)).astype(np.float32)
    out['comb'] = comb, x, brute_force(comb, x)
    return out


def write_suite(path: str | Path, seed: int = 0) -> list[Path]:
    """Write kernel vectors and simulated searches to a directory of ``.npz`` files.

    Every file holds its arrays and a JSON string ``meta`` that describes them, so that other
    implementations can use the suite without this package.

    Returns:
        list of Path: Files written.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    files = []

    def save(name: str, meta: dict, **arrays) -> None:
        files.append(path / f'{name}.npz')
        np.savez_compressed(files[-1], meta=json.dumps(meta), **arrays)

    for name, (bank, x, y) in kernel_vectors(seed).items():
        lens = bank.kernel_len
        save(f'kernel_{name}', {'kind': 'kernel', 'seed': seed}, starts=bank.starts, kernel_id=bank.kernel_id,
             rows=bank.rows, kernel_ptr=np.concatenate([[0], np.cumsum(lens)]), kernel_weights=np.concatenate(bank.kernels),
             data=x, expected=y)

    nb = NarrowbandConfig(n_time=16, tsamp=18.253611, foff=-2.7939677, max_drift=2.0, threshold=0.95, step=0.5)
    tones = [dict(channel=1000, drift=0.0, snr=30.0), dict(channel=4000, drift=0.367, snr=40.0),
             dict(channel=7000, drift=-1.7, snr=30.0)]
    save('search_narrowband', {'kind': 'narrowband', 'config': nb.to_dict(), 'signals': tones, 'seed': seed},
         data=narrowband_vector(nb, 8192, tones, seed=seed))
    frb = frb_preset('askap_low', dm_max=300.0, n_boxcar=5)
    pulses = [dict(dm=56.7, time=1.0, snr=20.0), dict(dm=250.0, time=3.0, snr=25.0, width=8)]
    save('search_frb', {'kind': 'frb', 'config': frb.to_dict(), 'signals': pulses, 'seed': seed},
         data=frb_vector(frb, 8192, pulses, seed=seed))
    return files


def read_bank(file: np.lib.npyio.NpzFile) -> MaskBank:
    """Mask bank stored in a kernel vector file."""
    ptr = file['kernel_ptr']
    kernels = [file['kernel_weights'][a:b] for a, b in zip(ptr[:-1], ptr[1:])]
    return MaskBank(file['starts'], file['kernel_id'], kernels, rows=file['rows'], n_row=file['data'].shape[0])


def verify_suite(path: str | Path) -> dict[str, float]:
    """Run the GPU kernels on a suite written by ``write_suite``.

    Returns:
        dict: File name -> error. For kernel vectors this is the largest absolute difference
        divided by the largest absolute output. For searches it is the largest fractional S/N
        shortfall of any injected signal, relative to its injected S/N (noise makes it scatter
        around the planned loss); infinity means that a signal was missed.
    """
    from .gpu import cp
    from .peaks import find_hits
    from .plan import plan_masks
    out = {}
    for f in sorted(Path(path).glob('*.npz')):
        z = np.load(f)
        meta = json.loads(str(z['meta']))
        x = cp.asarray(z['data'])
        if meta['kind'] == 'kernel':
            y, worst = z['expected'], 0.0
            for flags in ('estimate', 'measure'):
                got = plan_masks(read_bank(z), x.shape[1], dtype=x.dtype.name, flags=flags)(x).get()
                worst = max(worst, float(np.abs(got - y).max() / np.abs(y).max()))
            out[f.name] = worst
        elif meta['kind'] == 'narrowband':
            search = NarrowbandSearch(NarrowbandConfig.from_dict(meta['config']))
            hits = find_hits(search.plan(x.shape[2])(x), 10.0, 400)
            out[f.name] = max(_shortfall(hits['snr'][np.abs(hits['channel'] - s['channel']) <= 2], s['snr'])
                              for s in meta['signals'])
        else:
            search = DMPlan(FRBConfig.from_dict(meta['config'])).plan(x.shape[1])
            c = search.candidates(search(x), 8.0)
            out[f.name] = max(_shortfall(c['snr'][np.abs(c['time'] - s['time']) <= 0.02], s['snr'])
                              for s in meta['signals'])
    return out


def _shortfall(found: np.ndarray, injected: float) -> float:
    return float(1 - found.max() / injected) if found.size else float('inf')
