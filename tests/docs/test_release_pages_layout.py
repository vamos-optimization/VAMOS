from __future__ import annotations

import gzip
import importlib
import json
import re
import subprocess
import sys
import tarfile
import zlib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "https://vamos-optimization.org/"
ARCHIVED_URL = f"{BASE_URL}docs/1.0.0/"


def test_versioned_pages_canonical_urls_resolve_to_deployed_files(tmp_path: Path) -> None:
    pytest.importorskip("mkdocs")
    archive = tmp_path / "previous"
    frozen = archive / "docs" / "1.0.0" / "guide" / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "index.html").write_text("frozen release", encoding="utf-8")
    (archive / "docs" / "1.0.0" / "asset.txt").write_text("frozen asset", encoding="utf-8")

    output = tmp_path / "public"
    result = subprocess.run(
        [
            sys.executable,
            "tools/build_release_docs.py",
            "--version",
            "1.1.0",
            "--output",
            str(output),
            "--archive-from",
            str(archive),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    count = 0
    for page in output.rglob("*.html"):
        for canonical in re.findall(r'<link\s+rel="canonical"\s+href="([^"]+)"', page.read_text(encoding="utf-8")):
            url = urlsplit(canonical)
            assert url.scheme == "https" and url.netloc == "vamos-optimization.org"
            assert not url.path.startswith("/docs/stable/")
            assert not url.path.startswith("/latest/")
            target = output / unquote(url.path.lstrip("/"))
            if url.path.endswith("/"):
                target /= "index.html"
            assert target.is_file(), canonical
            count += 1
    assert count > 80

    manifest = json.loads((output / "docs" / "versions.json").read_text(encoding="utf-8"))
    assert manifest == {"stable": "1.1.0", "versions": ["1.0.0", "1.1.0"]}

    assert (output / "docs" / "1.0.0" / "guide" / "frozen" / "index.html").read_text(encoding="utf-8") == "frozen release"
    assert (output / "docs" / "1.0.0" / "asset.txt").read_text(encoding="utf-8") == "frozen asset"
    assert "docs/1.0.0/guide/frozen/" in (output / "1.0.0" / "guide" / "frozen" / "index.html").read_text(encoding="utf-8")

    current_home = (output / "index.html").read_text(encoding="utf-8")
    assert f'rel="canonical" href="{BASE_URL}"' in current_home
    assert 'http-equiv="refresh"' not in current_home

    assert f"url={BASE_URL}" in (output / "docs" / "index.html").read_text(encoding="utf-8")
    assert f"url={BASE_URL}" in (output / "latest" / "index.html").read_text(encoding="utf-8")
    assert f"url={BASE_URL}" in (output / "docs" / "stable" / "index.html").read_text(encoding="utf-8")
    assert "docs/1.1.0/" in (output / "1.1.0" / "index.html").read_text(encoding="utf-8")

    legacy_api = (output / "docs" / "stable" / "reference" / "api_reference" / "index.html").read_text(encoding="utf-8")
    assert 'const redirectBase = "https://vamos-optimization.org/reference/api_reference/";' in legacy_api
    assert "window.location.search" in legacy_api
    assert "window.location.hash" in legacy_api
    assert "window.location.replace" in legacy_api

    immutable_home = (output / "docs" / "1.1.0" / "index.html").read_text(encoding="utf-8")
    assert 'rel="canonical" href="https://vamos-optimization.org/docs/1.1.0/"' in immutable_home
    assert (output / "docs" / "stable" / "index.html").read_bytes() != (output / "docs" / "1.1.0" / "index.html").read_bytes()

    assert "https://github.com/vamos-optimization/VAMOS/blob/main/CITATION.cff" in immutable_home
    assert "https://github.com/vamos-optimization/VAMOS/blob/main/SECURITY.md" in immutable_home


def _portal_tarball(source: Path, tarball: Path, *, prefix: str = ".") -> Path:
    """Pack a portal tree the way the production workflow does (``tar -C public .``)."""
    with tarfile.open(tarball, "w:gz") as bundle:
        bundle.add(source, arcname=prefix)
    return tarball


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _build_from_archive(archive: Path, output: Path, version: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "tools/build_release_docs.py",
            "--version",
            version,
            "--output",
            str(output),
            "--archive-from",
            str(archive),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _check_error_page_resources(site: Path, prefix: str) -> None:
    """The theme files that ``404.html`` names exist on any origin, whatever missing page shows it."""
    resources: list[str] = []

    class Resources(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            data = dict(attrs)
            if tag == "link" and data.get("rel") == "stylesheet":
                resources.append(str(data["href"]))
            if tag in {"script", "img"} and data.get("src"):
                resources.append(str(data["src"]))

    Resources().feed((site / "404.html").read_text(encoding="utf-8"))
    checked = 0
    for resource in resources:
        if urlsplit(resource).scheme:
            assert urlsplit(resource).netloc == "fonts.googleapis.com"
            continue
        resolved = urlsplit(urljoin("https://preview.example" + prefix + "missing/nested/page/", resource))
        assert resolved.netloc == "preview.example"
        assert resolved.path.startswith(prefix)
        assert (site / resolved.path.removeprefix(prefix)).is_file(), resource
        checked += 1
    assert checked >= 7


def test_nested_404_keeps_theme_resources_under_a_version_prefix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("mkdocs")
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    builder = importlib.import_module("build_release_docs")
    builder._build_site(ROOT, "mkdocs.yml", tmp_path / "site", BASE_URL + "docs/1.0.1/")
    _check_error_page_resources(tmp_path / "site", "/docs/1.0.1/")


_SITEMAP_GUIDE = f"    <url>\n         <loc>{ARCHIVED_URL}guide/</loc>\n    </url>\n"
_SITEMAP_WITHDRAWN = f"    <url>\n         <loc>{ARCHIVED_URL}audit/commands_used/</loc>\n    </url>\n"


_HELD_OBJECT = "vamos.algorithms.PPSConfig py:class 1 reference/api/algorithms/pps/#$ -\n"


def _inventory(*objects: str) -> bytes:
    return b"# Sphinx inventory version 2\n# Project: VAMOS\n# Version: 0.0.0\n# zlib\n" + zlib.compress(
        "".join(objects).encode("utf-8"), 9
    )


def _write_release_with_withdrawn_routes(immutable: Path) -> None:
    files = {
        "index.html": f'<link rel="canonical" href="{ARCHIVED_URL}">\n',
        "guide/index.html": f'<link rel="canonical" href="{ARCHIVED_URL}guide/">\n',
        "audit/commands_used/index.html": f'<link rel="canonical" href="{ARCHIVED_URL}audit/commands_used/">\n',
        "audit/findings.csv": "id,severity\n",
        "topics/engineering_audit/index.html": f'<link rel="canonical" href="{ARCHIVED_URL}topics/engineering_audit/">\n',
        "topics/tuning/index.html": f'<link rel="canonical" href="{ARCHIVED_URL}topics/tuning/">\n',
        "algorithms/pps/index.html": f'<link rel="canonical" href="{ARCHIVED_URL}algorithms/pps/">\n',
        "assets/coverage/engineering.py": "print()\n",
        "assets/coverage/mixed.py": "print()\n",
        "reference/api/legacy-bookmarks.json": json.dumps(
            {"source_commit": "abc", "bookmarks": {"a": "../api/results/#a", "b": "../api/internal/constraints/#b"}}, indent=2
        )
        + "\n",
        "sitemap.xml": f"<urlset>\n{_SITEMAP_GUIDE}{_SITEMAP_WITHDRAWN}</urlset>\n",
        "search/search_index.json": json.dumps(
            {
                "config": {"lang": ["en"]},
                "docs": [
                    {"location": "guide/", "title": "Guide", "text": ""},
                    {"location": "audit/software_engineering_audit/#summary", "title": "Audit", "text": ""},
                    {"location": "topics/engineering_audit/", "title": "Audit", "text": ""},
                ],
            }
        ),
    }
    for relative, content in files.items():
        path = immutable / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (immutable / "sitemap.xml.gz").write_bytes(gzip.compress(files["sitemap.xml"].encode("utf-8")))
    (immutable / "objects.inv").write_bytes(_inventory("vamos.a py:function 1 reference/api/results/#$ -\n", _HELD_OBJECT))
    (immutable / "dev" / "adr").mkdir(parents=True)
    (immutable / "dev" / "adr" / "index.html").write_text(f'<link rel="canonical" href="{ARCHIVED_URL}dev/adr/">\n', encoding="utf-8")
    studies = immutable / "dev" / "studies" / "index.html"
    studies.parent.mkdir(parents=True)
    studies.write_bytes(
        (
            f'<head><link rel="canonical" href="{ARCHIVED_URL}dev/studies/">\n'
            '<link rel="prev" href="../testing/">\n'
            '<link rel="next" href="../adr/">\n'
            "</head><body>\n"
            '<ul class="md-nav__list">\n'
            '<li class="md-nav__item"><a href="../testing/" class="md-nav__link">Testing</a></li>\n'
            '<li class="md-nav__item md-nav__item--nested"><label>Architecture Decisions</label><ul>'
            '<li class="md-nav__item"><a href="../adr/" class="md-nav__link">ADR Index</a></li>'
            '<li class="md-nav__item"><a href="../adr/0008-durable-study-manifest-contract/" class="md-nav__link">0008</a></li>'
            "</ul></li>\n"
            "</ul>\n"
            '<p>Decision record: <a href="../adr/0008-durable-study-manifest-contract/#decision">ADR 0008</a>.</p>\n'
            '<ul><li>Read <a href="../adr/">the records</a> first.</li></ul>\n'
            "</body>\n"
        ).encode()
    )


def _check_withdrawn_routes(immutable: Path, output: Path) -> None:
    carried = output / "docs" / "1.0.0"
    assert not (carried / "audit").exists()
    assert not (carried / "topics" / "engineering_audit").exists()
    assert not (carried / "dev" / "adr").exists()
    assert not (carried / "algorithms" / "pps").exists()
    assert [path.name for path in (carried / "assets" / "coverage").iterdir()] == ["mixed.py"]
    assert not (output / "1.0.0" / "algorithms" / "pps").exists()
    bookmarks = {"source_commit": "abc", "bookmarks": {"a": "../api/results/#a"}}
    assert json.loads((carried / "reference" / "api" / "legacy-bookmarks.json").read_text(encoding="utf-8")) == bookmarks
    assert (carried / "objects.inv").read_bytes() == _inventory("vamos.a py:function 1 reference/api/results/#$ -\n")
    assert not (output / "1.0.0" / "audit").exists()
    assert not (output / "1.0.0" / "dev" / "adr").exists()
    assert (carried / "dev" / "studies" / "index.html").read_bytes().decode("utf-8") == (
        f'<head><link rel="canonical" href="{ARCHIVED_URL}dev/studies/">\n'
        '<link rel="prev" href="../testing/">\n'
        "\n"
        "</head><body>\n"
        '<ul class="md-nav__list">\n'
        '<li class="md-nav__item"><a href="../testing/" class="md-nav__link">Testing</a></li>\n'
        "\n"
        "</ul>\n"
        "<p>Decision record: ADR 0008.</p>\n"
        "<ul><li>Read the records first.</li></ul>\n"
        "</body>\n"
    )
    assert not (output / "website").exists()
    for relative in ("index.html", "guide/index.html", "topics/tuning/index.html"):
        assert (carried / relative).read_bytes() == (immutable / relative).read_bytes()

    sitemap = (carried / "sitemap.xml").read_text(encoding="utf-8")
    assert sitemap == f"<urlset>\n{_SITEMAP_GUIDE}</urlset>\n"
    assert gzip.decompress((carried / "sitemap.xml.gz").read_bytes()) == (carried / "sitemap.xml").read_bytes()
    index = json.loads((carried / "search" / "search_index.json").read_text(encoding="utf-8"))
    assert index["config"] == {"lang": ["en"]}
    assert [entry["location"] for entry in index["docs"]] == ["guide/"]


def test_republishing_a_version_from_its_portal_carries_the_archived_releases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """One build of the current site, which takes most of the time, serves every check of a republication."""
    pytest.importorskip("mkdocs")
    previous = tmp_path / "previous"
    frozen_home = f'<link rel="canonical" href="{BASE_URL}docs/1.1.0/">\n<!-- frozen production archive -->\n'
    files = {
        "index.html": "current home is rebuilt, not carried",
        "docs/stable/index.html": "moving alias is rebuilt, not carried",
        "docs/1.0.0/guide/frozen/index.html": "frozen 1.0.0 page",
        "docs/1.1.0/index.html": frozen_home,
        "docs/1.1.0/frozen-marker.txt": "do not rebuild",
    }
    for relative, content in files.items():
        path = previous / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
    (previous / "docs" / "1.0.0" / "figure.bin").write_bytes(bytes(range(256)) + b"\r\n\x00")
    _write_release_with_withdrawn_routes(previous / "docs" / "1.0.0")
    tarball = _portal_tarball(previous, tmp_path / "vamos-docs-portal-1.1.0.tar.gz")

    output = tmp_path / "public"
    result = _build_from_archive(tarball, output, "1.1.0")
    assert result.returncode == 0, result.stdout + result.stderr

    # The published 1.1.0 is not built again; the home and the moving aliases are.
    frozen = {"index.html": frozen_home.encode("utf-8"), "frozen-marker.txt": b"do not rebuild"}
    assert _tree_bytes(output / "docs" / "1.1.0") == frozen
    for page in ("index.html", "docs/stable/index.html"):
        text = (output / page).read_text(encoding="utf-8")
        assert "frozen production archive" not in text and "not carried" not in text
    manifest = json.loads((output / "docs" / "versions.json").read_text(encoding="utf-8"))
    assert manifest == {"stable": "1.1.0", "versions": ["1.0.0", "1.1.0"]}
    _check_error_page_resources(output, "/")

    # The tarball carries the same immutable trees as the directory it was packed from.
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    builder = importlib.import_module("build_release_docs")
    from_directory = tmp_path / "from-directory"
    from_directory.mkdir()
    builder._copy_archived_versions(previous, from_directory, base_url=BASE_URL)
    for version in ("1.0.0", "1.1.0"):
        assert _tree_bytes(output / "docs" / version) == _tree_bytes(from_directory / version)
    assert (output / "docs" / "1.0.0" / "figure.bin").read_bytes() == bytes(range(256)) + b"\r\n\x00"
    _check_withdrawn_routes(previous / "docs" / "1.0.0", output)


@pytest.mark.parametrize("layout", ["wrapped", "escaping"])
def test_portal_tarball_without_root_docs_is_rejected(tmp_path: Path, layout: str) -> None:
    pytest.importorskip("mkdocs")
    tarball = tmp_path / "vamos-docs-portal-1.1.0.tar.gz"
    if layout == "wrapped":
        # A portal packed with its directory name has no docs/ at the archive root.
        portal = tmp_path / "public"
        (portal / "docs" / "1.0.0").mkdir(parents=True)
        (portal / "docs" / "1.0.0" / "index.html").write_text("frozen", encoding="utf-8")
        _portal_tarball(portal, tarball, prefix="public")
        expected = "has no docs/ directory at its root"
    else:
        outside = tmp_path / "outside.html"
        outside.write_text("planted", encoding="utf-8")
        with tarfile.open(tarball, "w:gz") as bundle:
            bundle.add(outside, arcname="../escaped.html")
        expected = "outside the destination"

    output = tmp_path / "out"
    result = _build_from_archive(tarball, output, "1.1.0")
    assert result.returncode != 0
    assert expected in result.stderr
    assert not output.exists()
    assert not (tmp_path / "escaped.html").exists()
