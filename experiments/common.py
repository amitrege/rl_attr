"""Shared helpers for experiment scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rl_attr.utils import configure_matplotlib, ensure_output_dir


def init_plotting():
    """Import Matplotlib only after configuring its writable cache."""
    configure_matplotlib()
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    return plt


def make_output_dir(name: str, base_dir: str = "outputs") -> Path:
    """Create an experiment-specific output directory."""
    return ensure_output_dir(Path(base_dir) / name)


def save_json(path: str | Path, payload: Any) -> None:
    """Persist a JSON summary."""
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
