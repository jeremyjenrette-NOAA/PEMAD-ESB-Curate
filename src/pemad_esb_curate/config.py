"""Settings read from the environment, so nothing machine-specific is
written into the code."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DSN = "postgresql://localhost:5432/curate"
DEFAULT_IMAGE_ROOT = "/Volumes/PortableSSD/saltnoaa/images"


def dsn() -> str:
    return os.environ.get("CURATE_DSN", DEFAULT_DSN)


def image_root() -> Path:
    return Path(os.environ.get("CURATE_IMAGE_ROOT", DEFAULT_IMAGE_ROOT))


def migrations_dir() -> Path:
    # db/migrations at the repo root (two levels above src/pemad_esb_curate)
    return Path(__file__).resolve().parents[2] / "db" / "migrations"
