"""The tutorials and the algorithm pages name the VAMOS version that recorded their results, and Foundations the same one."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
VERSION = r"(\d+\.\d+\.\d+)"
STATED = re.compile(
    rf"(?:Measured with |pins |published \*\*|come from |\| )VAMOS (?:\*\*)?{VERSION}"
    rf"|vamos-optimization=={VERSION}|VAMOS {VERSION} (?:requires|resolved)|installed {VERSION} wheel"
)
PAGES = [*sorted((DOCS / "tutorials").glob("*.md")), *sorted((DOCS / "algorithms").glob("*.md")), DOCS / "foundations" / "index.md"]


def _recorded_versions() -> set[str]:
    files = [DOCS / "assets" / folder / "evidence.json" for folder in ("tutorials", "studies", "coverage")]
    return {json.loads(file.read_text(encoding="utf-8"))["packages"]["vamos-optimization"] for file in files}


def _stated_versions(page: Path) -> list[str]:
    found = STATED.findall(page.read_text(encoding="utf-8"))
    return [version for groups in found for version in groups if version]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.relative_to(DOCS).as_posix())
def test_lessons_name_the_version_that_recorded_them(page: Path) -> None:
    assert set(_stated_versions(page)) <= _recorded_versions()


def test_the_stated_versions_are_found() -> None:
    assert len(_recorded_versions()) == 1
    assert sum(len(_stated_versions(page)) for page in PAGES) >= 31
