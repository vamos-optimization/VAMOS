"""Reuse of values computed from files, for as long as the files stay the same.

Saving or verifying a run hashes the VAMOS sources and data and reads the metadata of every installed package.
That takes a few hundred milliseconds and gives the same answer until a file changes, so a process that saves
many runs keeps the last answer next to the size and times of each file. Reading those takes a few milliseconds.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Hashable, Iterable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")
#: One file: its path, size, modification time and change time (creation time on Windows), in nanoseconds.
Stamp = tuple[str, int, int, int]

_NO_FILE = (-1, -1, -1)
# Two writes this close can leave the same times, so a value computed right after a write is not kept.
_SETTLED_NS = 2_000_000_000
_KEPT: dict[Hashable, tuple[tuple[Stamp, ...], Any]] = {}


def reuse_while_unchanged(key: Hashable, stamps: tuple[Stamp, ...], compute: Callable[[], T]) -> T:
    """Return ``compute()``, or its last value for ``key`` when every stamp is the one it had then.

    Take ``stamps`` before the call: a file that changes while ``compute`` reads it then shows in the next stamps.
    """
    kept = _KEPT.get(key)
    if kept is not None and kept[0] == stamps:
        value: T = kept[1]
        return value
    now = time.time_ns()
    value = compute()
    if all(now - max(changed, status) > _SETTLED_NS for _, _, changed, status in stamps):
        _KEPT[key] = (stamps, value)
    else:
        _KEPT.pop(key, None)
    return value


def tree_stamps(root: Path) -> tuple[Stamp, ...]:
    """The stamp of every file under ``root``, except those in ``__pycache__`` directories."""
    stamps: list[Stamp] = []
    pending = [str(root)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if not entry.is_dir(follow_symlinks=False):
                        stamps.append(_stamp(entry.path))
                    elif entry.name != "__pycache__":
                        pending.append(entry.path)
        except OSError:
            continue
    return tuple(sorted(stamps))


def file_stamps(paths: Iterable[str]) -> tuple[Stamp, ...]:
    """The stamp of each file, in the order given; a missing file has a stamp too."""
    return tuple(_stamp(path) for path in paths)


def package_metadata_stamps() -> tuple[Stamp, ...]:
    """The stamp of the metadata of each distribution that ``importlib.metadata`` finds on ``sys.path``, in its order."""
    stamps: list[Stamp] = []
    for directory in sys.path:
        try:
            with os.scandir(directory or ".") as entries:
                for entry in entries:
                    name = entry.name.lower()
                    if name.endswith("dist-info"):
                        stamps.append(_stamp(os.path.join(entry.path, "METADATA")))
                    elif name.endswith("egg-info"):
                        stamps.append(_stamp(os.path.join(entry.path, "PKG-INFO") if entry.is_dir() else entry.path))
        except OSError:  # Not a directory: a missing one, or a zip archive, which can hold distributions.
            stamps.append(_stamp(directory))
    return tuple(stamps)


def _stamp(path: str) -> Stamp:
    try:
        status = os.stat(path)
    except OSError:
        return (path, *_NO_FILE)
    return (path, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


__all__ = ["file_stamps", "package_metadata_stamps", "reuse_while_unchanged", "tree_stamps"]
