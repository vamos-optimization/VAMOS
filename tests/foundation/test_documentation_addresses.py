"""An installed VAMOS has no ``docs`` directory: a message that sends to the documentation gives an address that exists."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.experiment.benchmark.suites import get_benchmark_suite
from vamos.foundation.exceptions import InvalidAlgorithmError, InvalidProblemError
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.registry import make_problem_selection

ROOT = Path(__file__).resolve().parents[2]
SITE = "https://vamos-optimization.org/"


def _messages() -> Iterator[tuple[str, str]]:
    """Every string of ``src/vamos`` that is not a docstring, with its place."""
    for path in sorted((ROOT / "src" / "vamos").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        prose = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
                yield f"{path.relative_to(ROOT).as_posix()}:{node.lineno}", node.value


def test_no_message_names_a_file_of_the_repository_documentation() -> None:
    assert [(place, text) for place, text in _messages() if re.search(r"\bdocs/[\w/-]+\.md\b", text)] == []


def test_every_address_of_the_site_is_a_page_of_the_documentation() -> None:
    pages = {place: address for place, text in _messages() for address in re.findall(re.escape(SITE) + r"[^\s\"')]*", text)}
    assert pages
    missing = {}
    for place, address in pages.items():
        page = address.removeprefix(SITE)
        name = page.rstrip("/")
        built = page == "" or (page.endswith("/") and ((ROOT / f"docs/{name}.md").is_file() or (ROOT / f"docs/{name}/index.md").is_file()))
        if not built:
            missing[place] = address
    assert missing == {}


def _raises(call: Callable[[], object]) -> str:
    with pytest.raises((ValueError, KeyError)) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize(
    ("call", "page"),
    [
        (lambda: resolve_algorithm("nsga2x"), "reference/algorithms/"),
        (lambda: resolve_kernel("numbax"), "reference/algorithms/"),
        (lambda: make_problem_selection("zdt99"), "reference/problems/"),
        (lambda: get_benchmark_suite("zdtx"), "guide/cli/"),
    ],
    ids=["algorithm", "engine", "problem", "suite"],
)
def test_an_unknown_name_sends_to_the_published_pages(call: Callable[[], object], page: str) -> None:
    message = _raises(call)
    # Spaces around an address, so that a terminal links to the page and not to the page and a full stop.
    assert f"{SITE}{page} " in message
    assert message.rstrip("'\"").endswith(f"{SITE}guide/troubleshooting/")


def test_the_exceptions_send_to_the_published_pages() -> None:
    assert f"{SITE}reference/algorithms/ " in str(InvalidAlgorithmError("nsga2x"))
    assert f"{SITE}reference/problems/ " in str(InvalidProblemError("zdt99", ["zdt1"]))
