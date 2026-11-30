"""Where live predictions and model versions live. Env overrides exist so tests use temp dirs."""
from __future__ import annotations

import os
from pathlib import Path

from pipeline import config


def live_dir() -> Path:
    return Path(os.environ.get("LIVE_DIR", config.DATA / "live"))


def models_root() -> Path:
    """Holds versions/vN/ and the `current` symlink."""
    return Path(os.environ.get("LIVE_MODELS_ROOT", config.MODELS))


def versions_dir() -> Path:
    return models_root() / "versions"


def current_link() -> Path:
    return models_root() / "current"


def current_dir() -> Path | None:
    c = current_link()
    if c.is_symlink() or c.exists():
        r = c.resolve()
        if not all((r / f"xgb_{name}.json").is_file() for name in ("price", "price_news")):
            return None
        baseline = config.MODELS / "metrics.json"
        metadata = r / "meta.json"
        # A completed run_all can supersede the latest live version without removing its history.
        if baseline.is_file() and metadata.is_file() and baseline.stat().st_mtime_ns > metadata.stat().st_mtime_ns:
            return None
        return r
    return None
