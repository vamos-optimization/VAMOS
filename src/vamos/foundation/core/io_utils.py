"""Small filesystem helpers that do not define an artifact format."""

from __future__ import annotations

import os
from pathlib import Path

from vamos.foundation.exceptions import ConfigurationError

_WINDOWS = os.name == "nt"


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def folder_inside(root: str | Path, name: str, *, what: str) -> Path:
    """Return ``root / name``, a folder that the user names, or refuse a name that leads out of ``root``.

    ``name`` can have separators: ``pilot/run1`` stays inside. ``what`` says in the error what the name is.
    """
    folder = Path(root) / name
    base = os.path.abspath(root)
    # Windows gives no name to a folder with these characters; elsewhere only the null one is impossible.
    impossible = "\0" in name
    if not impossible:
        inside = _relative_inside(base, os.path.abspath(folder))
        if inside is None:
            raise ConfigurationError(
                f"{what} {name!r} leads to {os.path.abspath(folder)}, outside the output folder {base}.",
                suggestion="Use a name that stays inside the output folder, without '..' or an absolute path.",
            )
        impossible = _WINDOWS and any(character in '<>:"|?*' or ord(character) < 32 for character in inside)
    if impossible:
        raise ConfigurationError(
            f"{what} {name!r} has a character that the name of a folder cannot have on this system.",
            suggestion="Use letters, digits, spaces, '.', '-' and '_'.",
        )
    return folder


def _relative_inside(base: str, path: str) -> str | None:
    """The part of ``path`` below ``base``, both absolute and normalized, or None when it is not inside."""
    try:
        if os.path.normcase(os.path.commonpath([base, path])) != os.path.normcase(base):
            return None
    except ValueError:  # Another drive.
        return None
    return path[len(base) :]


__all__ = ["ensure_dir", "folder_inside"]
