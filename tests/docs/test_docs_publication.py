"""The filter that builds the website without the pages in ``HELD_ROUTES``."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "https://vamos-optimization.org/"


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))


@pytest.fixture
def publication(tools: None) -> ModuleType:
    return importlib.import_module("docs_publication")


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The sources of the real site, with every edit applied: an edit that no longer fits its page fails here."""
    target = tmp_path_factory.mktemp("published")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "tools"))
        importlib.import_module("docs_publication").write_published_sources(ROOT, target)
    return target


def _site(root: Path, files: dict[str, str]) -> Path:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _project(root: Path, index: str) -> Path:
    """A repository with one held page, one page that is not, and the module that the API pages read."""
    (root / "src" / "vamos").mkdir(parents=True)
    return _site(
        root,
        {
            "mkdocs.yml": "site_name: test\nnav:\n  - Home: index.md\n  - Held:\n      - PPS: algorithms/pps.md\n"
            "validation:\n  links:\n    not_found: warn\n",
            "docs/index.md": index,
            "docs/algorithms/pps.md": "# PPS\n",
            "src/vamos/__init__.py": "",
        },
    )


SOURCE = "first\nold one\nold two\nold three\nlast\nfirst"


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        ("@@ 1\n-old one\n+new one\n", "first\nnew one\nold two\nold three\nlast\nfirst"),
        ("@@ 2\n-first\n+changed\n", "changed\nold one\nold two\nold three\nlast\nchanged"),
        ("@@ 1\n-old one\n~ 1\n-old three\n", "first\nlast\nfirst"),
        ("@@ 1\n-old one\n@@ 1\n-last\n+end\n+again\n", "first\nold two\nold three\nend\nagain\nfirst"),
    ],
    ids=["replaced", "twice", "lines not shown", "two blocks"],
)
def test_edits_replace_the_text_as_many_times_as_they_say(publication: ModuleType, edits: str, expected: str) -> None:
    assert publication.apply_edits(SOURCE, edits, name="page.md") == expected


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ("@@ 1\n-gone\n+new\n", r"expects its text 1 time\(s\), but it is there 0"),
        ("@@ 1\n-first\n+new\n", r"expects its text 1 time\(s\), but it is there 2"),
        ("@@ 1\n-old one\n~ 2\n-old three\n", r"but it is there 0"),
        ("@@ 1\n+new\n", "is not a count, the old lines and the new ones"),
        ("@@ 1\n+new\n-first\n", "is not a count, the old lines and the new ones"),
        ("@@ one\n-old one\n", "is not a count, the old lines and the new ones"),
    ],
    ids=["missing", "repeated", "another number of lines", "without old text", "new before old", "without a count"],
)
def test_an_edit_that_does_not_fit_stops_the_build(publication: ModuleType, edits: str, message: str) -> None:
    with pytest.raises(publication.PublicationError, match=message):
        publication.apply_edits(SOURCE, edits, name="page.md")


def test_the_copy_leaves_out_held_pages_and_the_sources_as_they_are(publication: ModuleType, tmp_path: Path) -> None:
    root = _project(tmp_path / "repository", "# Home\n\nOne\n")
    edits = _site(tmp_path / "edits", {"docs/index.md.txt": "@@ 1\n-One\n+Another\n"})
    target = tmp_path / "copy"
    target.mkdir()

    publication.write_published_sources(root, target, edits=edits)

    assert (target / "docs" / "index.md").read_text(encoding="utf-8") == "# Home\n\nAnother\n"
    assert not (target / "docs" / "algorithms" / "pps.md").exists()
    assert (root / "docs" / "index.md").read_text(encoding="utf-8") == "# Home\n\nOne\n"
    assert (root / "docs" / "algorithms" / "pps.md").is_file()


def test_edits_of_a_page_that_is_not_published_stop_the_build(publication: ModuleType, tmp_path: Path) -> None:
    root = _project(tmp_path / "repository", "# Home\n")
    edits = _site(tmp_path / "edits", {"docs/algorithms/pps.md.txt": "@@ 1\n-# PPS\n+# Other\n"})
    target = tmp_path / "copy"
    target.mkdir()
    with pytest.raises(publication.PublicationError, match=r"docs/algorithms/pps\.md: there are edits for a file that is not published"):
        publication.write_published_sources(root, target, edits=edits)


def test_the_navigation_loses_held_pages_and_the_sections_that_they_leave_empty(publication: ModuleType) -> None:
    navigation = [
        {"Home": "index.md"},
        {"Algorithms": ["algorithms/nsgaii.md", "algorithms/pps.md", {"More": [{"ToP": "algorithms/top.md"}]}]},
        {"Constraints": [{"Handling": "reference/constraints.md"}]},
    ]
    assert publication.published_navigation(navigation) == [{"Home": "index.md"}, {"Algorithms": ["algorithms/nsgaii.md"]}]


def test_a_link_to_a_held_page_stops_the_build(tools: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    exceptions = pytest.importorskip("mkdocs.exceptions")
    builder = importlib.import_module("build_release_docs")
    publication = importlib.import_module("docs_publication")
    monkeypatch.setattr(publication.write_published_sources, "__kwdefaults__", {"edits": tmp_path / "no-edits"})

    linked = _project(tmp_path / "linked", "# Home\n\n[Another page](algorithms/pps.md)\n")
    with pytest.raises(exceptions.Abort):
        builder._build_site(linked, "mkdocs.yml", tmp_path / "linked-site", BASE_URL)

    plain = _project(tmp_path / "plain", "# Home\n\nText.\n")
    builder._build_site(plain, "mkdocs.yml", tmp_path / "plain-site", BASE_URL)
    assert (tmp_path / "plain-site" / "index.html").is_file()
    assert not (tmp_path / "plain-site" / "algorithms").exists()


@pytest.mark.parametrize(
    ("relative", "content", "where"),
    [
        ("guide/index.html", "<p>It is a con<b>strained</b> problem.</p>", "guide/index.html (guide/index.html)"),
        ("guide/index.html", '<img src="x.svg" alt="The feasible region">', "guide/index.html (guide/index.html)"),
        ("assets/run.py", "problem = 'lircmop1'\n", "assets/run.py (assets/run.py)"),
        ("javascripts/foundations.js", "// C-TAEA\n", "javascripts/foundations.js (javascripts/foundations.js)"),
        (
            "search/search_index.json",
            json.dumps({"docs": [{"location": "guide/#a", "title": "A", "text": "<p>infeasible</p>"}]}),
            "search/search_index.json (guide/index.html)",
        ),
    ],
    ids=["page", "attribute", "download", "script", "search index"],
)
def test_a_forgotten_mention_stops_the_build(publication: ModuleType, tmp_path: Path, relative: str, content: str, where: str) -> None:
    site = _site(tmp_path / "site", {"index.html": "<p>Nothing here: the top of a list.</p>", relative: content})
    assert [mention.split(": ", 1)[0] for mention in publication.held_mentions(site)] == [where]
    with pytest.raises(publication.PublicationError, match=r"1 mention\(s\) of what is not published for now"):
        publication.check_published_site(site)


def test_an_exception_only_covers_its_text_in_its_pages(publication: ModuleType, tmp_path: Path) -> None:
    allowed = (publication.Allowed("reference/*", r"\bn_constraints=0\b", "a signature"),)
    signature = "<code>make_problem(n_constraints=0)</code>"
    site = _site(tmp_path / "site", {"reference/index.html": signature, "guide/index.html": signature})
    assert [mention.split(" ", 1)[0] for mention in publication.held_mentions(site, allowed=allowed)] == ["guide/index.html"]


def test_a_held_page_in_the_site_stops_the_build(publication: ModuleType, tmp_path: Path) -> None:
    site = _site(tmp_path / "site", {"algorithms/pps/index.html": "<p>Page</p>"})
    with pytest.raises(publication.PublicationError, match=r"not published for now: \['algorithms/pps'\]"):
        publication.check_published_site(site)


def test_every_held_route_and_every_exception_is_still_needed(publication: ModuleType) -> None:
    for route in publication.HELD_ROUTES:
        source = ROOT / "docs" / route
        assert source.is_file() or source.with_name(f"{source.name}.md").is_file(), route
    assert all(exception.reason for exception in publication.ALLOWED)


def test_the_published_index_for_assistants_has_the_published_descriptions(tools: None, published: Path) -> None:
    index = importlib.import_module("build_llms_txt")
    entries = [line for line in (published / "docs" / "llms.txt").read_text(encoding="utf-8").splitlines() if re.match(r"- \[", line)]
    pages = [page for pages in index.SECTIONS.values() for page in pages if (published / "docs" / page).is_file()]
    assert entries == [index.page_entry(published, page) for page in pages]


def test_no_edit_leaves_a_table_without_rows_or_an_empty_section(published: Path) -> None:
    for path in sorted((published / "docs").rglob("*.md")):
        text = re.sub(r"^ *(`{3,}).*?^ *\1 *$", "code", path.read_text(encoding="utf-8"), flags=re.MULTILINE | re.DOTALL)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line, following in zip(lines, [*lines[1:], "# end"], strict=True):
            if re.fullmatch(r"\|(?: *:?-+:? *\|)+", line):
                assert following.startswith("|"), f"{path.name}: a table without rows"
            heading, next_heading = (re.match(r"(#+) ", candidate) for candidate in (line, following))
            if heading and next_heading:
                assert len(next_heading[1]) > len(heading[1]), f"{path.name}: an empty section, {line}"
