from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    return importlib.import_module("check_docs_site")


def make_site(root: Path) -> None:
    head = '<html lang="en"><head><meta name="description" content="Learn"><meta property="og:title" content="Lesson"><meta property="og:description" content="Learn"></head>'
    (root / "index.html").write_text(
        head + '<body><main><h1 id="learn">Learn</h1><a href="example.py" download>Example</a></main></body></html>'
    )
    (root / "404.html").write_text(
        head
        + '<meta name="robots" content="noindex, follow"><main><h1>Missing</h1><input id="recovery-query"><a href="/">Home</a></main></html>'
    )
    (root / "example.py").write_text("print('example')\n")
    (root / "search").mkdir()
    (root / "search/search_index.json").write_text(json.dumps({"docs": [{"location": "#learn"}]}))
    (root / "llms.txt").write_text("# Example\n\n## Pages\n\n- [Learn](https://docs.example/): Learn\n")


def test_site_gate_accepts_a_complete_reader_journey(checker, tmp_path):
    make_site(tmp_path)
    assert checker.check_site(tmp_path, base_url="https://docs.example/")["downloads"] == 1


@pytest.mark.parametrize("defect", ["download", "bookmark", "search", "language", "alt", "recovery", "llms", "llms page"])
def test_site_gate_rejects_reader_failures(checker, tmp_path, defect):
    make_site(tmp_path)
    if defect == "download":
        (tmp_path / "example.py").unlink()
    elif defect == "search":
        (tmp_path / "search/search_index.json").write_text('{"docs": []}')
    elif defect == "llms":
        (tmp_path / "llms.txt").unlink()
    elif defect == "llms page":
        path = tmp_path / "llms.txt"
        path.write_text(path.read_text().replace("docs.example/", "docs.example/moved/"))
    elif defect == "recovery":
        path = tmp_path / "404.html"
        path.write_text(path.read_text().replace("noindex", "index"))
    else:
        path = tmp_path / "index.html"
        replacements = {
            "bookmark": ('id="learn"', 'id="moved"'),
            "language": ('lang="en"', 'lang=""'),
            "alt": ("</main>", '<img src="example.py"></main>'),
        }
        path.write_text(path.read_text().replace(*replacements[defect]))
    with pytest.raises(checker.SiteCheckError):
        checker.check_site(tmp_path, base_url="https://docs.example/")


def test_site_gate_rejects_removed_public_bookmarks(checker, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    make_site(old)
    make_site(new)
    path = old / "index.html"
    path.write_text(path.read_text().replace("</main>", '<h2 id="older-heading">More</h2></main>'))
    with pytest.raises(checker.SiteCheckError, match="Removed public route or bookmark"):
        checker.check_site(new, base_url="https://docs.example/", baseline=old)


def test_llms_index_is_the_one_its_tool_writes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    tool = importlib.import_module("build_llms_txt")
    assert (ROOT / tool.TARGET).read_text(encoding="utf-8") == tool.build(), "Run: python tools/build_llms_txt.py --write"


def test_llms_index_reports_a_page_without_a_description_and_an_old_file(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    tool = importlib.import_module("build_llms_txt")
    monkeypatch.setattr(tool, "SECTIONS", {"Pages": ("guide/index.md",)})
    page = tmp_path / "docs/guide/index.md"
    page.parent.mkdir(parents=True)
    page.write_text("# Guides\n", encoding="utf-8")
    with pytest.raises(ValueError, match="docs/guide/index.md needs a description"):
        tool.build(tmp_path)

    page.write_text("---\ndescription: Steps for one task.\n---\n\n# `vamos` guides {#guides}\n", encoding="utf-8")
    assert tool.main(["--check"], root=tmp_path) == 1
    assert "python tools/build_llms_txt.py --write" in capsys.readouterr().err
    assert tool.main(["--write"], root=tmp_path) == 0
    assert tool.main(["--check"], root=tmp_path) == 0
    entry = "- [vamos guides](https://vamos-optimization.org/guide/): Steps for one task.\n"
    assert (tmp_path / "docs/llms.txt").read_text(encoding="utf-8").endswith(f"## Pages\n\n{entry}")


def test_learning_path_metadata_points_to_real_pages_and_downloads():
    for path in (ROOT / "docs/tutorials").glob("t0*.md"):
        metadata = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        assert metadata["description"] and metadata["lesson"]["position"]
        for direction in ("previous", "next"):
            route = metadata["lesson"][direction]["url"].rstrip("/")
            assert (ROOT / "docs" / f"{route}.md").is_file()
        for download in metadata["downloads"]:
            assert (ROOT / "docs" / download["url"]).is_file()


def test_preview_and_production_enforce_site_and_artifact_checks():
    preview = (ROOT / ".github/workflows/docs-preview.yml").read_text(encoding="utf-8")
    production = (ROOT / ".github/workflows/docs-cloudflare.yml").read_text(encoding="utf-8")
    for text in (preview, production):
        assert "python tools/check_docs_site.py" in text
        assert "python tools/check_docs_artifact.py create" in text
        assert "python tools/check_docs_artifact.py verify" in text
    assert "--output preview-evidence/browser" in preview
    assert "if: always()" in preview
    assert "expected_source_sha:" in production
    assert "python tools/check_docs_artifact.py live" in production
    assert (
        production.index("check_docs_artifact.py create")
        < production.index("wrangler deploy --config wrangler.jsonc")
        < production.index("check_docs_artifact.py live")
    )
