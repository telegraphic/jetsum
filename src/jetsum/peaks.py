"""Peak picking for the best-trial output of a narrowband search."""
from __future__ import annotations

import numpy as np

from .gpu import cp, to_numpy
from .plan import LorentzianResult, SearchResult


def find_hits(result: SearchResult, threshold: float, min_distance: int = 1,
              widths: tuple[int, ...] = (1,)) -> dict[str, np.ndarray]:
    """Channels where the best trial exceeds a threshold, keeping one hit per neighbourhood.

    Hits are taken brightest first, and each suppresses fainter ones closer than
    ``min_distance`` in the same beam. A strong signal also raises the S/N of its neighbours,
    at the wrong drift rates, over about as many channels as the search spans; that is a good
    choice for ``min_distance``.

    Args:
        result (SearchResult): Output of a plan with ``output='max'``.
        threshold (float): Smallest S/N to report.
        min_distance (int): Suppression radius in channels.
        widths (tuple of int): Boxcar widths of the plan.

    Returns:
        dict of arrays: ``channel``, ``beam``, ``snr``, ``mask`` and ``width``, brightest first. Hits of a
        Lorentzian search also have ``centred``, all True: ``channel`` is their middle, not their start.
    """
    where = cp.nonzero(result.snr >= threshold)
    snr, mask, width = (to_numpy(a[where]) for a in result)
    where = [to_numpy(w) for w in where]
    channel, beam = where[-1], where[0] if len(where) == 2 else np.zeros(len(snr), int)
    keep = []
    alive = np.ones(len(snr), bool)
    for i in np.argsort(-snr, kind='stable'):
        if alive[i]:
            keep.append(i)
            alive &= (np.abs(channel - channel[i]) >= min_distance) | (beam != beam[i])
    keep = np.array(keep, dtype=int)
    hits = {'channel': channel[keep], 'beam': beam[keep], 'snr': snr[keep], 'mask': mask[keep],
            'width': np.asarray(widths)[width[keep]]}
    if isinstance(result, LorentzianResult):
        hits['centred'] = np.ones(keep.size, bool)
    return hits
