"""Prepare the part of ``docs/`` that the website publishes, and check the site built from it.

Some pages and passages are not published for now. Their sources stay in ``docs/`` as they are: ``build_release_docs.py``
builds the site from a temporary copy without them. Three parts decide what the copy leaves out:

- ``HELD_ROUTES`` in ``check_docs_portal.py``: whole pages and downloads, which every published version leaves out;
- ``tools/docs_publication_edits/``: the passages of the other pages, one file for each source file. An edit whose text is
  not in its source exactly the stated number of times stops the build;
- ``TERMS`` and ``ALLOWED``: what the built site must not mention, and the mentions that stay, with their reason.

To publish everything again, empty ``HELD_ROUTES`` and delete this module, its edits and its calls.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from check_docs_portal import HELD_ROUTES, is_withdrawn

EDITS = Path(__file__).with_name("docs_publication_edits")


class PublicationError(RuntimeError):
    """The published copy of the documentation cannot be prepared, or its site mentions a held subject."""


class Allowed(NamedTuple):
    """A mention that stays: the site paths, the text, and why."""

    pages: str
    text: str
    reason: str


TERMS = re.compile(
    r"\bToP\b|ToPConfig|(?i:constrain|feasib|violat|\bccmo|\bc-?taea|cmoea|\bpps(?!n)|\bcdp\b|cmop|(?:algorithms|advanced)/top\b"
    r"|\bc\d?-?dtlz|dc-?dtlz|\bctp\d?\b|\bmw\d*\b|(?<![0-9a-f]{4}-)\bcf\d{0,2}\b(?!-[0-9a-f]{4}-)|cec2009_?cf|\brcm\d*|modact|osyczka|tanaka|\bsrn\b|\bbnh\b)"
)

_LESSON_CODE = (
    r'if getattr\(problem, "n_constraints", 0\) and G is None:'
    r'|raise ValueError\("Declared constraints are missing from the returned result\."\)'
    r'|\bfeasible_rows\b|\bfeasible = OptimizationResult\(|\bfeasible\.front\(|label="Feasible non-dominated rows"|>Feasible non-dominated rows<'
    r'|\.constraint_mode\("feasibility"\)|Feasible rows: \S+; feasible non-dominated rows: \S+'
)
_LESSON_REASON = "recorded lessons: the code that ran and what it printed"

_DECISION_CODE = (
    r"\bprocess_constraints\b|\bconstraints=|\bn_constraints=1\b|\bfeasible_rows\b|No feasible candidates: revisit the model or budget"
    r"|\bfeasible = OptimizationResult\(|\"feasible\": feasible,|\bfeasible\.front\(|# Normalize over this feasible non-dominated candidate set only"
    r"|Feasible non-dominated candidates|Constraint g:"
)

ALLOWED: tuple[Allowed, ...] = (
    Allowed("*", r'layout="constrained"', "the name of a Matplotlib layout"),
    Allowed("*", r"constraints/ci\.txt", "the file with the versions of the packages"),
    Allowed("*", r"NO_FEASIBLE_SOLUTION|non_dominated_feasible", "values in the files of a study"),
    Allowed("*.json", r'"constraint_mode": "(?:feasibility|none)"|"constraint_handling": null', "fields in the configuration of a run"),
    Allowed("dev/run_artifact_examples/*", r'"constraint_convention": "g_lte_0"', "a field in the files of a run"),
    Allowed("dev/add_problem/*", r"\bn_constraints\b", "an attribute that every problem has"),
    Allowed("dev/architecture_health/*", r"\bviolations\b", "breaches of the rules of the code"),
    Allowed("dev/run_artifact_contract/*", r"\bviolation\b|\bfeasible\b", "fields in the files of a run"),
    Allowed("dev/study_manifest_acceptance_tests/*", r"ownership violation", "breaches of a contract"),
    Allowed("dev/testing/*", r"the same constraints rather", "the versions of the packages"),
    Allowed("dev/typing/*", r"dependency constraint set", "the versions of the packages"),
    Allowed("*", r"[Ss]peed[ -]constrain(?:ed|t)", "what the S and the C of SMPSO mean"),
    Allowed("*", r"Part I: Solving [Pp]roblems [Ww]ith [Bb]ox [Cc]onstraints", "the title of the paper of NSGA-III"),
    Allowed("*", r"Part II: Handling [Cc]onstraints and [Ee]xtending to an [Aa]daptive [Aa]pproach", "the title of the paper of IDTLZ"),
    Allowed("*", r"A test suite of box-constrained real-world problems", "the title of the paper of RWA"),
    Allowed("*", r"\bTanaka, K\.", "an author of the paper of ZCAT"),
    Allowed("algorithms/*", _LESSON_CODE, _LESSON_REASON),
    Allowed("tutorials/*", _LESSON_CODE, _LESSON_REASON),
    Allowed("assets/coverage/*", _LESSON_CODE, _LESSON_REASON),
    Allowed("tutorials/t03-pareto-decision/*", _DECISION_CODE, _LESSON_REASON),
    Allowed("assets/tutorials/*", _DECISION_CODE, _LESSON_REASON),
    Allowed("reference/api/problem-definition/*", r"\bconstraints=None\b|\bn_constraints=0\b", "parameters in a generated signature"),
    Allowed("reference/api/results/*", r"\bfeasible_only(?:=True\b|: bool = True)", "parameters in a generated signature"),
    Allowed("assets/javascripts/lunr/*", r"\bmw\b|\bBNH\b", "the code of the theme's search"),
    Allowed("tutorials/encodings/*", r"violates? the representation", "variables outside their domain"),
    Allowed("assets/coverage/*", r"violates? the representation", "variables outside their domain"),
)

# Inline tags split words and code tokens, so they leave no space.
_INLINE_TAG_RE = re.compile(r"</?(?:a|b|code|em|i|kbd|mark|span|strong|sub|sup|wbr)\b[^>]*>")
_TAG_RE = re.compile(r"<[^>]*>")
_TEXT_SUFFIXES = {".csv", ".html", ".js", ".json", ".md", ".py", ".svg", ".txt", ".xml", ".yaml", ".yml"}


def is_held(relative: str) -> bool:
    """Return whether a source of ``docs/`` is not published."""
    return is_withdrawn(relative.removesuffix(".md"))


def _end_of(lines: list[str], start: int, old: list[str]) -> int | None:
    """Where the old lines of an edit end when they are at ``start``: ``-`` is a line, and ``~`` how many are not shown."""
    end = start
    for line in old:
        if line.startswith("~"):
            end += int(line[1:])
        elif end < len(lines) and lines[end] == line[1:]:
            end += 1
        else:
            return None
    return end if end <= len(lines) else None


def apply_edits(source: str, edits: str, *, name: str) -> str:
    """Return ``source`` with the edits of one file.

    Every block is ``@@ count``, the old lines (``-``, and ``~ n`` for ``n`` lines that are not shown) and the new ones (``+``).
    """
    lines = source.split("\n")
    for number, block in enumerate(re.split(r"^@@ ", edits, flags=re.MULTILINE)[1:], start=1):
        header, *body = block.removesuffix("\n").split("\n")
        old = [line for line in body if re.match(r"-|~ \d+$", line)]
        new = [line[1:] for line in body if line.startswith("+")]
        if not header.isdecimal() or not old or old[0].startswith("~") or old + [f"+{line}" for line in new] != body:
            raise PublicationError(f"{name}: edit {number} is not a count, the old lines and the new ones")
        found = [(start, end) for start in range(len(lines)) if (end := _end_of(lines, start, old)) is not None]
        if len(found) != int(header):
            raise PublicationError(f"{name}: edit {number} expects its text {header} time(s), but it is there {len(found)}: {old[0][1:]!r}")
        for start, end in reversed(found):
            lines[start:end] = new
    return "\n".join(lines)


def write_published_sources(root: Path, target: Path, *, edits: Path = EDITS) -> None:
    """Copy what the site is built from to ``target``, without the held pages and with the edits applied."""
    shutil.copy2(root / "mkdocs.yml", target / "mkdocs.yml")

    def held(directory: str, names: list[str]) -> set[str]:
        parent = Path(directory).relative_to(root / "docs")
        return {name for name in names if is_held((parent / name).as_posix())}

    shutil.copytree(root / "docs", target / "docs", ignore=held)
    # The API pages come from the docstrings, which are edited in the copy too.
    for module in (root / "src" / "vamos").rglob("*.py"):
        copied = target / module.relative_to(root)
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(module, copied)
    for path in sorted(edits.rglob("*.txt")):
        relative = path.relative_to(edits).as_posix().removesuffix(".txt")
        page = target / relative
        if not page.is_file():
            raise PublicationError(f"{relative}: there are edits for a file that is not published")
        edited = apply_edits(page.read_text(encoding="utf-8"), path.read_text(encoding="utf-8"), name=relative)
        page.write_text(edited, encoding="utf-8", newline="\n")


@contextmanager
def published_sources(root: Path) -> Iterator[Path]:
    """Yield a temporary directory with the sources of the site that is published."""
    with TemporaryDirectory(prefix="vamos-docs-published-") as temporary:
        write_published_sources(root, Path(temporary))
        yield Path(temporary)


def published_navigation(items: list[Any]) -> list[Any]:
    """Return the navigation of ``mkdocs.yml`` without the held pages and the sections that they leave empty."""
    kept: list[Any] = []
    for item in items:
        if isinstance(item, str):
            if not is_held(item):
                kept.append(item)
            continue
        entry: dict[str, Any] = {}
        for title, value in item.items():
            if isinstance(value, list):
                value = published_navigation(value)
            elif is_held(value):
                value = None
            if value:
                entry[title] = value
        if entry:
            kept.append(entry)
    return kept


def _documents(path: Path, relative: str) -> Iterator[tuple[str, str]]:
    """The texts of a built file, each with the site path that its exceptions name."""
    content = path.read_text(encoding="utf-8")
    if relative == "search/search_index.json":
        for entry in json.loads(content)["docs"]:
            page = entry["location"].split("#", 1)[0]
            yield f"{page}index.html" if page == "" or page.endswith("/") else page, f"{entry['title']}\n{_plain(entry['text'])}"
    elif path.suffix == ".html":
        yield relative, _plain(content) + "\n" + html.unescape("\n".join(_TAG_RE.findall(content)))
    else:
        yield relative, content


def _plain(content: str) -> str:
    return html.unescape(_TAG_RE.sub(" ", _INLINE_TAG_RE.sub("", content)))


def held_mentions(site: Path, *, allowed: tuple[Allowed, ...] = ALLOWED) -> list[str]:
    """Return every mention of a held subject in a built site, apart from the allowed ones."""
    found = []
    for path in sorted(site.rglob("*")):
        if path.suffix not in _TEXT_SUFFIXES or not path.is_file():
            continue
        for page, text in _documents(path, path.relative_to(site).as_posix()):
            for exception in allowed:
                if fnmatchcase(page, exception.pages):
                    text = re.sub(exception.text, " ", text)
            for match in TERMS.finditer(text):
                context = " ".join(text[max(0, match.start() - 50) : match.end() + 50].split())
                found.append(f"{path.relative_to(site).as_posix()} ({page}): {context}")
    return found


def check_published_site(site: Path) -> None:
    """Fail when a built site has a held page or mentions a held subject outside the allowed texts."""
    held = [route for route in HELD_ROUTES if (site / route).exists()]
    if held:
        raise PublicationError(f"The site has pages that are not published for now: {held}")
    mentions = held_mentions(site)
    if mentions:
        shown = "\n".join(mentions[:50])
        raise PublicationError(f"The site has {len(mentions)} mention(s) of what is not published for now:\n{shown}")
