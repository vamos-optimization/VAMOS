"""Publishing a run or a study replaces files and renames a directory; Windows may refuse either for a moment."""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.api import save_result
from vamos.experiment.artifacts import sharing

HELD_OPEN = "held open by a scanner"


def _save_run(output: Path) -> object:
    result = vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=20, pop_size=10, seed=1, engine="numpy")
    return save_result(result, output)


def _create_study(output: Path) -> object:
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[1], max_evaluations=20, pop_size=10, engine="numpy")
    return vamos.create_study(spec, output=output)


# How to publish, the function of ``os`` that is refused and the name it leaves (that of the output directory if None).
STEPS: dict[str, tuple[Callable[[Path], object], str, str | None]] = {
    "run-environment": (_save_run, "replace", "environment.json"),
    "run-result": (_save_run, "replace", "result.npz"),
    "run-manifest": (_save_run, "replace", "manifest.json"),
    "run-directory": (_save_run, "rename", None),
    "study-manifest": (_create_study, "replace", "study-manifest.json"),
    "study-directory": (_create_study, "rename", None),
}


def _refuse(monkeypatch: pytest.MonkeyPatch, function: str, name: str, times: int) -> list[str]:
    """Refuse the first calls of ``os.<function>`` that would leave ``name``, and list every such call."""
    real: Callable[..., None] = getattr(os, function)
    calls: list[str] = []

    def refuse_then_run(source: Any, target: Any, **options: Any) -> None:
        if Path(target).name == name:
            calls.append(name)
            if len(calls) <= times:
                raise PermissionError(13, HELD_OPEN)
        real(source, target, **options)

    monkeypatch.setattr(os, function, refuse_then_run)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return calls


@pytest.mark.parametrize("step", STEPS)
def test_publication_waits_out_a_brief_sharing_violation_on_windows(step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish, function, name = STEPS[step]
    monkeypatch.setattr(sharing, "RETRY_SHARING_VIOLATIONS", True)
    calls = _refuse(monkeypatch, function, name or "output", times=2)

    publish(tmp_path / "output")

    assert len(calls) >= 3
    assert [path.name for path in tmp_path.iterdir()] == ["output"]


@pytest.mark.parametrize("step", STEPS)
def test_publication_does_not_retry_elsewhere(step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish, function, name = STEPS[step]
    monkeypatch.setattr(sharing, "RETRY_SHARING_VIOLATIONS", False)
    calls = _refuse(monkeypatch, function, name or "output", times=1)

    with pytest.raises(Exception, match=HELD_OPEN):
        publish(tmp_path / "output")

    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("publish", [_save_run, _create_study])
def test_a_failed_cleanup_does_not_hide_why_the_publication_failed(
    publish: Callable[[Path], object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse_removal(path: Any, *args: Any, **options: Any) -> None:
        raise PermissionError(13, "the staging directory is in use")

    monkeypatch.setattr(sharing, "RETRY_SHARING_VIOLATIONS", True)
    _refuse(monkeypatch, "rename", "output", times=1000)
    monkeypatch.setattr(shutil, "rmtree", refuse_removal)

    with caplog.at_level(logging.WARNING), pytest.raises(Exception, match=HELD_OPEN):
        publish(tmp_path / "output")

    assert "Could not remove owned staging directory" in caplog.text


@pytest.mark.parametrize("publish", [_save_run, _create_study])
def test_the_cleanup_waits_out_a_brief_sharing_violation(
    publish: Callable[[Path], object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remove = shutil.rmtree
    refusals = [PermissionError(13, "in use"), PermissionError(13, "in use")]

    def refuse_then_remove(path: Any, *args: Any, **options: Any) -> None:
        if refusals:
            raise refusals.pop()
        remove(path, *args, **options)

    monkeypatch.setattr(sharing, "RETRY_SHARING_VIOLATIONS", True)
    _refuse(monkeypatch, "rename", "output", times=1000)
    monkeypatch.setattr(shutil, "rmtree", refuse_then_remove)

    with pytest.raises(Exception, match=HELD_OPEN):
        publish(tmp_path / "output")

    assert not refusals and list(tmp_path.iterdir()) == []
