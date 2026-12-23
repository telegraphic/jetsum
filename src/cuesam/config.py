"""Shared behaviour of the search configurations."""
from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Self

import yaml


class ConfigMixin:
    """Dictionary and YAML input/output for configuration dataclasses."""

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Self:
        """Build a configuration from a dictionary.

        Raises:
            ValueError: If a key is not a setting of this configuration.
        """
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown setting(s) {sorted(unknown)}: expected some of {sorted(known)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read a configuration from a YAML file."""
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def to_dict(self) -> dict[str, Any]:
        """All settings as a dictionary of plain values."""
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Settings as YAML text, also written to ``path`` if one is given."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text)
        return text
