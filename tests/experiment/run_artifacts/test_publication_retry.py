"""Publishing a run renames its staging directory; Windows may refuse that for a moment."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("windows", [True, False], ids=["windows", "elsewhere"])
def test_publication_waits_out_a_brief_sharing_violation_only_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    from vamos.experiment.artifacts import storage

    source, target = tmp_path / "staging", tmp_path / "run"
    source.mkdir()
    (source / "manifest.json").write_bytes(b"{}")
    rename = os.rename
    refusals = [PermissionError(13, "held open by a scanner"), PermissionError(13, "held open by a scanner")]

    def refuse_then_rename(src: Path, dst: Path) -> None:
        if refusals:
            raise refusals.pop()
        rename(src, dst)

    monkeypatch.setattr(storage, "_RETRY_SHARING_VIOLATIONS", windows)
    monkeypatch.setattr(storage.os, "rename", refuse_then_rename)

    if windows:
        storage._rename_directory(source, target)
        assert (target / "manifest.json").read_bytes() == b"{}" and not source.exists()
    else:
        with pytest.raises(PermissionError):
            storage._rename_directory(source, target)
        assert source.is_dir() and not target.exists()
