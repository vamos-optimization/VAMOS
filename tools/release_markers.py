"""Replace the markers "Development after X.Y.Z" by the version that publishes the changes.

A page, docstring or comment marks what the published version lacks with "Development after X.Y.Z". A release turns
every marker into "VAMOS A.B.C":

    python tools/release_markers.py X.Y.Z A.B.C --write

Without ``--write`` it changes nothing. Both report what a person must resolve, and exit with 1 while something is left:
the markers not replaced yet, other mentions of a version after X.Y.Z, and the gaps "PENDING A.B.C" of the release notes.
A second ``--write`` finds nothing to replace.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A marker can continue on the next line, after its indentation and a comment, list or quote prefix.
_GAP = r"(?:[ \t]+|[ \t]*\r?\n[ \t]*(?:(?:#|>|\*)[ \t]+)*)"


def _marker(previous: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:the{_GAP}development{_GAP}version|development)(?P<before>{_GAP})after(?P<after>{_GAP})(?:VAMOS{_GAP})?{_exactly(previous)}",
        re.IGNORECASE,
    )


def _exactly(version: str) -> str:
    return rf"{re.escape(version)}(?!\.?\d)"


def replace_markers(text: str, previous: str, version: str) -> tuple[str, int]:
    """The text with its markers replaced, and how many there were. A line break inside a marker stays inside it."""

    def replacement(match: re.Match[str]) -> str:
        gap = next((gap for gap in (match["before"], match["after"]) if "\n" in gap), " ")
        return f"VAMOS{gap}{version}"

    return _marker(previous).subn(replacement, text)


def left_to_resolve(text: str, previous: str, version: str) -> list[tuple[int, str]]:
    """The line and the text of each mention that no rule replaces."""
    pattern = re.compile(
        rf"after{_GAP}(?:VAMOS{_GAP})?{_exactly(previous)}|development{_GAP}version|PENDING{_GAP}{_exactly(version)}", re.IGNORECASE
    )
    lines = text.splitlines()
    numbers = [text.count("\n", 0, match.start()) for match in pattern.finditer(text)]
    return [(number + 1, lines[number].strip()) for number in numbers]


def tracked_texts(root: Path) -> list[tuple[Path, str]]:
    """Every tracked UTF-8 file, with its line endings, except this tool and its test."""
    own = {"tools/release_markers.py", "tests/test_release_markers.py"}
    names = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    texts = []
    for name in names.split("\0"):
        if not name or name in own or not (root / name).is_file():
            continue
        try:
            texts.append((root / name, (root / name).read_bytes().decode("utf-8")))
        except UnicodeDecodeError:
            continue
    return texts


def run(root: Path, previous: str, version: str, *, write: bool) -> int:
    """Report, and with ``write`` replace, the markers; the number of mentions left."""
    replaced = left = 0
    for path, text in tracked_texts(root):
        new, count = replace_markers(text, previous, version)
        if count and write:
            path.write_bytes(new.encode("utf-8"))
        replaced += count
        if count and not write:
            left += count
            print(f"{path.relative_to(root).as_posix()}: {count} marker(s)")
        for line, content in left_to_resolve(new, previous, version):
            left += 1
            print(f"{path.relative_to(root).as_posix()}:{line}: {content[:160]}")
    print(f"{'Replaced' if write else 'Found'} {replaced} markers; {left} mentions left.")
    return left


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("previous", help="The published version that the markers name, X.Y.Z")
    parser.add_argument("version", help="The version to publish, A.B.C")
    parser.add_argument("--write", action="store_true", help="Replace the markers")
    args = parser.parse_args(argv)
    return 1 if run(ROOT, args.previous, args.version, write=args.write) else 0


if __name__ == "__main__":
    raise SystemExit(main())
