"""
Packaged data assets for VAMOS (reference fronts, weight vectors, etc.).
"""

from __future__ import annotations

import os
import re
import sys
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

ResourceLocation = Path | Traversable


def user_reference_fronts_dir() -> Path:
    """The per-user directory of the reference fronts that VAMOS does not package.

    VAMOS 1.5.1: ``vamos zoo fetch-fronts`` writes the fronts it downloads there, and
    :func:`reference_front_path` searches it after the packaged fronts, so such a front never replaces a packaged
    one. The directory is ``reference_fronts`` under ``VAMOS_DATA_DIR`` when that variable is set, and otherwise under
    the platform's per-user data directory: ``%LOCALAPPDATA%\\vamos`` on Windows, ``~/Library/Application
    Support/vamos`` on macOS, and ``$XDG_DATA_HOME/vamos`` (by default ``~/.local/share/vamos``) elsewhere.
    """
    root = os.environ.get("VAMOS_DATA_DIR")
    if root:
        return Path(root) / "reference_fronts"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "vamos" / "reference_fronts"


def _reference_front_locations() -> list[ResourceLocation]:
    """Return candidate locations containing reference front CSV files."""
    locations: list[ResourceLocation] = []

    # Explicit override for external runs (e.g., remote servers).
    override = os.environ.get("VAMOS_REFERENCE_FRONTS_DIR")
    if override:
        override_path = Path(override)
        if override_path.exists():
            locations.append(override_path)

    # Packaged fronts are the canonical built-in source.
    packaged = resources.files(__name__) / "reference_fronts"
    if packaged.is_dir():
        locations.append(packaged)

    # Downloaded fronts come last: they add fronts and never replace a packaged one.
    try:
        downloaded = user_reference_fronts_dir()
    except RuntimeError:  # Path.home() without a home directory
        return locations
    if downloaded.is_dir():
        locations.append(downloaded)

    return locations


def reference_front_path(name: str) -> Path:
    """
    Return a filesystem path to a reference front CSV by key (e.g., "zdt1").

    The locations are searched in order: ``VAMOS_REFERENCE_FRONTS_DIR`` when set, the packaged fronts, and
    (VAMOS 1.5.1) the downloaded fronts of :func:`user_reference_fronts_dir`.
    """
    target = f"{name.lower()}.csv"
    for base in _reference_front_locations():
        if not base.is_dir():
            continue
        # Development after 1.5.3: the path names the file as its directory lists it. A case-insensitive
        # filesystem (Windows, macOS) also opens ZDT1.csv as zdt1.csv, which then named the front differently
        # on each platform.
        try:
            names = sorted(entry.name for entry in base.iterdir())
        except OSError:
            continue
        candidates = (f"{name}.csv", f"{name.lower()}.csv", f"{name.upper()}.csv")
        matches = [cand for cand in candidates if cand in names] + [listed for listed in names if listed.lower() == target]
        for listed in matches:
            path = base / listed
            if path.is_file():
                return Path(str(path))

    raise ValueError(f"Unknown reference front '{name}'.")


def weight_path(filename: str) -> Path:
    """
    Return a filesystem path to a packaged weight vector file.
    """
    path = resources.files(__name__) / "weights" / filename
    if not path.is_file():
        raise ValueError(f"Unknown weights file '{filename}'.")
    return Path(str(path))


def weight_files(n_obj: int) -> dict[int, Path]:
    """The packaged weight vector files for ``n_obj`` objectives, jMetal's ``W{n_obj}D_{size}.dat``, by ``size``.

    ``size`` is the number of vectors that the file's name gives, and the sizes are in increasing order.
    Each path is the one :func:`weight_path` returns. Development after 1.5.3: new.
    """
    pattern = re.compile(rf"W{int(n_obj)}D_(\d+)\.dat")
    names = (entry.name for entry in (resources.files(__name__) / "weights").iterdir())
    sizes = sorted(int(match.group(1)) for name in names if (match := pattern.fullmatch(name)))
    return {size: weight_path(f"W{int(n_obj)}D_{size}.dat") for size in sizes}


__all__ = ["reference_front_path", "user_reference_fronts_dir", "weight_files", "weight_path"]
