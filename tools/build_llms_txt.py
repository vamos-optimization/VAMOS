"""Write ``docs/llms.txt``, the index of the documentation for AI assistants, or check that it is up to date.

The file has the format of https://llmstxt.org. Its entries are the title and the ``description`` of each page, so a page
that changes them needs a new file: ``python tools/build_llms_txt.py --write``. The site build copies it to the root of
the site, and ``tools/check_docs_site.py`` checks its addresses against the built pages.

The tool uses only the standard library and PyYAML, a dependency of VAMOS.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path("docs/llms.txt")
SITE = "https://vamos-optimization.org/"

INTRODUCTION = """\
# VAMOS

> VAMOS is a Python library for optimization with several objectives, and with one: evolutionary algorithms, benchmark \
problems, quality indicators, statistics and reproducible studies.

- Install `vamos-optimization` from PyPI and import `vamos`. It needs Python 3.11 or later.
- `vamos.optimize(problem, algorithm=..., pop_size=..., max_evaluations=..., seed=...)` runs an algorithm on the name of a
  problem or on one of your own, from `vamos.make_problem`.
- Every objective is minimized, and a constraint is satisfied when `g(x) <= 0`.
- Its names are not those of pymoo or jMetal. The first page below has the equivalents, examples that run, and how to
  compare algorithms fairly.
"""

#: The pages of each section, relative to ``docs/``. An assistant with little context can skip the section "Optional".
SECTIONS: dict[str, tuple[str, ...]] = {
    "Start here": (
        "guide/ai-assistants.md",
        "guide/installation.md",
        "tutorials/t01-first-result.md",
        "guide/troubleshooting.md",
    ),
    "Define and solve a problem": (
        "guide/custom-problem.md",
        "reference/constraints.md",
        "guide/single-objective.md",
        "guide/understanding-results.md",
        "tutorials/t03-pareto-decision.md",
        "guide/cookbook.md",
    ),
    "Algorithms and problems": (
        "reference/algorithms.md",
        "reference/api/algorithms/index.md",
        "reference/problems.md",
        "experiment/stopping_and_archive.md",
    ),
    "Experiments": (
        "guide/studies.md",
        "tutorials/t06-fair-study.md",
        "foundations/advanced/performance-assessment.md",
        "reference/statistics.md",
        "reference/api/reference-fronts.md",
        "guide/run-artifacts.md",
        "guide/cli.md",
    ),
    "Interfaces and versions": (
        "reference/api_reference.md",
        "project/stability-and-versioning.md",
        "project/migrating-to-2.0.md",
        "project/known-limitations.md",
    ),
    "Optional": (
        "tutorials/index.md",
        "foundations/index.md",
        "examples.md",
        "topics/analysis.md",
        "topics/tuning.md",
        "topics/extending.md",
    ),
}


def page_address(page: str) -> str:
    """The published address of a page of ``docs/``."""
    return SITE + re.sub(r"(^|/)index$", r"\1", page.removesuffix(".md")).rstrip("/") + "/"


def page_entry(root: Path, page: str) -> str:
    """The line of a page: its title, its address and its description."""
    text = (root / "docs" / page).read_text(encoding="utf-8")
    front_matter = re.match(r"---\n(.*?)\n---\n", text, flags=re.DOTALL)
    description = (yaml.safe_load(front_matter[1]) or {}).get("description") if front_matter else None
    if not description:
        raise ValueError(f"docs/{page} needs a description in its front matter to be in {TARGET.as_posix()}")
    title = re.search(r"^# (.+?)\s*(?:\{.*\})?$", text, flags=re.MULTILINE)
    if title is None:
        raise ValueError(f"docs/{page} has no title")
    return f"- [{title[1].replace('`', '')}]({page_address(page)}): {' '.join(str(description).split())}"


def build(root: Path = ROOT) -> str:
    """The text of the file for the pages under ``root``."""
    blocks = [INTRODUCTION.rstrip("\n")]
    for section, pages in SECTIONS.items():
        blocks.append("\n".join([f"## {section}", "", *(page_entry(root, page) for page in pages)]))
    return "\n\n".join(blocks) + "\n"


def main(arguments: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="write the file")
    action.add_argument("--check", action="store_true", help="fail when the file is not the one that --write writes")
    options = parser.parse_args(arguments)
    text = build(root)
    target = root / TARGET
    if options.write:
        target.write_text(text, encoding="utf-8", newline="\n")
        return 0
    if not target.is_file() or target.read_text(encoding="utf-8") != text:
        print(f"{TARGET.as_posix()} is out of date. Run: python tools/build_llms_txt.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
