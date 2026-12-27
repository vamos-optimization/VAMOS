"""The revision of a Git checkout, read from its files without running Git."""

from __future__ import annotations

from pathlib import Path


def read_git_head(root: Path | None) -> str | None:
    """Read the current checkout revision directly from Git metadata."""
    if root is None:
        return None
    directories = _git_directories(root)
    if directories is None:
        return None
    git_dir, common_dir = directories
    head = _read_text(git_dir / "HEAD", encoding="ascii")
    if head is None:
        return None
    if not head.startswith("ref:"):
        return head if _is_git_digest(head) else None
    reference = head.split(":", 1)[1].strip()
    return _read_loose_reference(git_dir, common_dir, reference) or _read_packed_reference(common_dir, reference)


def _git_directories(root: Path) -> tuple[Path, Path] | None:
    marker = root / ".git"
    git_dir = marker
    if marker.is_file():
        text = _read_text(marker)
        if text is None:
            return None
        if not text.startswith("gitdir:"):
            return None
        candidate = Path(text.split(":", 1)[1].strip())
        git_dir = candidate if candidate.is_absolute() else (root / candidate).resolve()
    common_dir = git_dir
    common_value = _read_text(git_dir / "commondir")
    if common_value is not None:
        candidate = Path(common_value)
        common_dir = candidate if candidate.is_absolute() else (git_dir / candidate).resolve()
    return git_dir, common_dir


def _read_text(path: Path, *, encoding: str = "utf-8") -> str | None:
    try:
        return path.read_text(encoding=encoding).strip()
    except OSError:
        return None


def _read_loose_reference(git_dir: Path, common_dir: Path, reference: str) -> str | None:
    for candidate in (git_dir / reference, common_dir / reference):
        value = _read_text(candidate, encoding="ascii")
        if value is not None and _is_git_digest(value):
            return value
    return None


def _read_packed_reference(common_dir: Path, reference: str) -> str | None:
    packed = _read_text(common_dir / "packed-refs", encoding="ascii")
    if packed is None:
        return None
    for line in packed.splitlines():
        if line.startswith(("#", "^")):
            continue
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[1] == reference and _is_git_digest(parts[0]):
            return parts[0]
    return None


def _is_git_digest(value: str) -> bool:
    return len(value) in {40, 64} and all(character in "0123456789abcdef" for character in value)


__all__ = ["read_git_head"]
