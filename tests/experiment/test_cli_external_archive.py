"""The command says when a run does not use the external archive that its options or its config file ask for."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.experiment.cli import orchestration
from vamos.experiment.cli.main import _run_standard_cli

# The algorithms that the option reaches.
WITH_ARCHIVE = ("nsgaii", "smpso", "spea2")
SIZE = {"external_archive_size": 15}


Warnings = Callable[..., list[str]]


@pytest.fixture
def warned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Warnings:
    """Give a command its options and its config file, and return its warnings about the external archive. Nothing runs."""
    monkeypatch.setattr(orchestration, "execute_problem_suite", lambda *_args, **_kwargs: None)
    path = tmp_path / "config.json"

    def _warned(*options: str, defaults: dict[str, Any] | None = None, problems: dict[str, Any] | None = None) -> list[str]:
        path.write_text(json.dumps({"version": "1", "defaults": defaults or {}, "problems": problems or {}}), encoding="utf-8")
        caplog.clear()
        _run_standard_cli([f"--config={path}", "--problem=zdt1", f"--output-root={tmp_path / 'results'}", *options])
        return [record.getMessage() for record in caplog.records if "external_archive" in record.getMessage()]

    return _warned


@pytest.mark.parametrize("algorithm", [name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=2, encoding="real")])
def test_an_archive_that_the_algorithm_does_not_use_warns(algorithm: str, warned: Warnings) -> None:
    chosen = f"--algorithm={algorithm}"
    found = [
        warned(chosen, "--external-archive-size=15"),
        warned(chosen, defaults=SIZE),
        warned(chosen, problems={"zdt1": SIZE}),
        warned(defaults=SIZE, problems={"zdt1": {"algorithm": algorithm}}),
    ]
    if algorithm in WITH_ARCHIVE:
        assert found == [[]] * 4
    else:
        assert found[0] == found[1] == found[2] == found[3]
        (message,) = found[0]
        assert "nsgaii, smpso and spea2" in message and f"{algorithm} on zdt1" in message


def test_both_warns_about_the_other_algorithms_once(warned: Warnings) -> None:
    (message,) = warned("--algorithm=both", defaults=SIZE)
    assert "the other algorithms on zdt1" in message


@pytest.mark.parametrize("policy", ["hv", "crowding"])
def test_the_pruning_without_a_size_warns(policy: str, warned: Warnings) -> None:
    asked = {"external_archive_pruning": policy}
    for found in (
        warned(f"--external-archive-pruning={policy}"),
        warned(defaults=asked),
        warned(problems={"zdt1": asked}),
    ):
        assert found == ["external_archive_pruning has no effect on zdt1 without external_archive_size: the run has no external archive."]
    assert warned(defaults={**SIZE, **asked}) == []
    assert warned(defaults=SIZE, problems={"zdt1": asked}) == []
    # Nobody asked for an archive.
    assert warned() == []


@pytest.mark.parametrize("pruning", [None, "crowding", "knn"])
def test_the_archive_prunes_by_crowding_unless_told_otherwise(pruning: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archives: list[Any] = []
    monkeypatch.setattr(orchestration, "execute_problem_suite", lambda args, *_args, **_kwargs: archives.append(args.external_archive))
    path = tmp_path / "config.json"
    asked = {} if pruning is None else {"external_archive_pruning": pruning}
    for defaults, block in (({**SIZE, **asked}, {}), (SIZE, asked), (asked, SIZE), ({}, {**SIZE, **asked})):
        path.write_text(json.dumps({"version": "1", "defaults": defaults, "problems": {"zdt1": block}}), encoding="utf-8")
        _run_standard_cli([f"--config={path}", "--problem=zdt1", f"--output-root={tmp_path / 'results'}"])
    assert [(archive.capacity, archive.pruning) for archive in archives] == [(15, pruning or "crowding")] * 4


def test_validating_the_config_warns_too(warned: Warnings, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(SystemExit) as stopped:
        warned("--validate-config", defaults={**SIZE, "algorithm": "moead"})
    assert stopped.value.code == 0
    assert any("moead on zdt1" in record.getMessage() for record in caplog.records)
