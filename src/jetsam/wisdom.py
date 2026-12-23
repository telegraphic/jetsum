"""Wisdom: tuned plans that can be saved and reused, as in FFTW."""
from __future__ import annotations

import json
from pathlib import Path

WISDOM_VERSION = 1
_wisdom: dict[str, dict] = {}


def recall(key: str) -> dict | None:
    """Stored tuning for a problem, or None."""
    return _wisdom.get(key)


def remember(key: str, entry: dict) -> None:
    """Store the tuning of a problem."""
    _wisdom[key] = entry


def export_wisdom(path: str | Path | None = None) -> str:
    """Return all accumulated wisdom as a JSON string, and write it to a file if one is given.

    Wisdom is specific to a mask bank, a data shape and a GPU model. It accumulates whenever
    a plan is made with the 'measure' or 'patient' flag.

    Args:
        path (str or Path): Optional file to write.
    """
    text = json.dumps({'jetsam_wisdom': WISDOM_VERSION, 'plans': _wisdom}, indent=1, sort_keys=True)
    if path is not None:
        Path(path).write_text(text)
    return text


def import_wisdom(source: str | Path) -> int:
    """Add wisdom from a file or a JSON string. Returns the number of plans read.

    Raises:
        ValueError: If the source is not wisdom of a supported version.
    """
    text = str(source)
    if not text.lstrip().startswith('{'):
        text = Path(source).read_text()
    data = json.loads(text)
    if data.get('jetsam_wisdom') != WISDOM_VERSION:
        raise ValueError("not jetsam wisdom, or written by an incompatible version")
    _wisdom.update(data['plans'])
    return len(data['plans'])


def forget_wisdom() -> None:
    """Discard all accumulated wisdom."""
    _wisdom.clear()
