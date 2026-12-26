"""Provenance reuses its file hashes and package list, and still sees every change to the files."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vamos.experiment.artifacts import file_stamps, provenance

_HOUR_NS = 3_600_000_000_000


@pytest.fixture(autouse=True)
def _nothing_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_stamps, "_KEPT", {})
    monkeypatch.setattr(provenance, "_TREE_HASHES", {})


def _write(path: Path, text: str, *, hours_ago: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    when = path.stat().st_mtime_ns - hours_ago * _HOUR_NS
    os.utime(path, ns=(when, when))


def _settle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat files written a moment ago as settled: their change time cannot be set back."""
    monkeypatch.setattr(file_stamps, "_SETTLED_NS", -1)


def test_a_value_is_reused_until_a_file_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _settle(monkeypatch)
    _write(tmp_path / "a.py", "x = 1", hours_ago=3)
    _write(tmp_path / "pkg" / "b.py", "y = 1", hours_ago=3)
    calls: list[int] = []

    def value() -> int:
        return file_stamps.reuse_while_unchanged("key", file_stamps.tree_stamps(tmp_path), lambda: calls.append(1) or len(calls))

    assert [value(), value()] == [1, 1]
    _write(tmp_path / "pkg" / "b.py", "y = 2", hours_ago=2)  # The same size.
    assert [value(), value()] == [2, 2]
    _write(tmp_path / "c.py", "", hours_ago=2)
    assert [value(), value()] == [3, 3]
    (tmp_path / "a.py").unlink()
    assert [value(), value()] == [4, 4]
    _write(tmp_path / "__pycache__" / "b.pyc", "compiled", hours_ago=2)
    assert value() == 4


def test_a_value_computed_right_after_a_write_is_not_kept(tmp_path: Path) -> None:
    # A second write in the same clock tick could leave the same size and times.
    _write(tmp_path / "a.py", "x = 1", hours_ago=0)
    calls: list[int] = []
    for _ in range(2):
        file_stamps.reuse_while_unchanged("key", file_stamps.tree_stamps(tmp_path), lambda: calls.append(1))
    assert len(calls) == 2


def test_the_package_list_follows_the_installed_distributions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _settle(monkeypatch)
    monkeypatch.setattr(sys, "path", [*sys.path, str(tmp_path)])

    def version() -> str | None:
        packages: dict[str, str] = provenance.capture_environment(backend="numpy")["packages"]
        return packages.get("vamos-probe")

    metadata = tmp_path / "vamos_probe-1.0.dist-info" / "METADATA"
    assert [version(), version()] == [None, None]
    _write(metadata, "Metadata-Version: 2.1\nName: vamos-probe\nVersion: 1.0\n", hours_ago=3)
    assert [version(), version()] == ["1.0", "1.0"]
    _write(metadata, "Metadata-Version: 2.1\nName: vamos-probe\nVersion: 1.1\n", hours_ago=2)
    assert version() == "1.1"
    shutil.rmtree(metadata.parent)
    assert version() is None


def test_a_captured_package_list_does_not_change_the_kept_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _settle(monkeypatch)
    provenance.capture_environment(backend="numpy")["packages"].clear()
    assert provenance.capture_environment(backend="numpy")["packages"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_source_metadata_follows_the_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def git(*args: str) -> bytes:
        identity = ("-c", "user.name=VAMOS tests", "-c", "user.email=tests@example.invalid", "-c", "commit.gpgsign=false")
        return subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True).stdout

    def commit() -> str:
        git("add", "-A")
        git("commit", "-q", "-m", "change")
        return git("rev-parse", "HEAD").decode().strip()

    monkeypatch.setattr(provenance, "_installed_source_kind", lambda: "checkout")
    monkeypatch.setattr(provenance, "_source_checkout_root", lambda: tmp_path)
    git("init", "-q")
    for text in ("one", "two"):
        (tmp_path / "file.txt").write_text(text, encoding="utf-8")
        head = commit()
        source = provenance._source_metadata()
        assert (source["git_sha"], source["dirty"], source["diff_sha256"]) == (head, False, None)
        assert source["tree_hash"] == hashlib.sha256(git("ls-tree", "-r", "--full-tree", "HEAD")).hexdigest()
        assert source == provenance._source_metadata()

    (tmp_path / "file.txt").write_text("edited", encoding="utf-8")
    first = provenance._source_metadata()
    (tmp_path / "file.txt").write_text("edited again", encoding="utf-8")
    second = provenance._source_metadata()
    assert first["dirty"] is second["dirty"] is True
    assert first["git_sha"] == second["git_sha"] == head
    assert first["diff_sha256"] != second["diff_sha256"]
