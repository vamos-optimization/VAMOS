"""The processor model in ``environment.json``: how it is read, and that replay does not depend on it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.experiment.artifacts import cpu, provenance


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    cpu.cpu_model.cache_clear()
    yield
    cpu.cpu_model.cache_clear()


def _save(path: Path) -> vamos.StoredRun:
    return vamos.save_result(vamos.optimize("zdt1", algorithm="nsgaii", pop_size=6, max_evaluations=12, seed=3), path)


def test_a_saved_run_records_the_processor_model(tmp_path: Path) -> None:
    _save(tmp_path / "run")
    recorded = vamos.load_run(tmp_path / "run").environment["platform"]["cpu_model"]

    assert recorded == cpu.cpu_model()
    assert recorded and recorded == " ".join(recorded.split())


def test_the_model_is_the_first_model_name_of_cpuinfo(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel\t\t: 1\nmodel name\t: AMD EPYC 7643 48-Core Processor  \n\n"
        "processor\t: 1\nmodel name\t: Another\n",
        encoding="utf-8",
    )
    assert cpu.linux_name(cpuinfo).strip() == "AMD EPYC 7643 48-Core Processor"
    cpuinfo.write_text("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd0c\n", encoding="utf-8")
    assert cpu.linux_name(cpuinfo) == ""


@pytest.mark.parametrize("system", ["linux", "win32", "darwin"])
def test_an_unreadable_processor_model_is_unknown(system: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any) -> str:
        raise OSError("not available")

    monkeypatch.setattr(cpu.sys, "platform", system)
    for reader in ("linux_name", "_windows_name", "_macos_name"):
        monkeypatch.setattr(cpu, reader, fail)
    assert cpu.cpu_model() == "unknown"


def test_a_different_processor_does_not_change_verification_or_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    here = vamos.verify_run(_save(tmp_path / "here").root)
    with monkeypatch.context() as other_machine:
        other_machine.setattr(provenance, "cpu_model", lambda: "Another processor")
        stored = _save(tmp_path / "there")
    assert stored.environment["platform"]["cpu_model"] == "Another processor"

    there = vamos.verify_run(stored.root)
    assert there.effective_replayability == here.effective_replayability
    assert there.environment.as_dict() == here.environment.as_dict()


def test_a_run_saved_without_the_processor_model_loads_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    here = vamos.verify_run(_save(tmp_path / "here").root)
    capture = provenance.capture_environment

    def capture_as_1_6_0(*, backend: str) -> dict[str, Any]:
        environment = capture(backend=backend)
        del environment["platform"]["cpu_model"]
        return environment

    with monkeypatch.context() as earlier_version:
        earlier_version.setattr(provenance, "capture_environment", capture_as_1_6_0)
        stored = _save(tmp_path / "earlier")

    assert "cpu_model" not in vamos.load_run(stored.root).environment["platform"]
    assert vamos.verify_run(stored.root).effective_replayability == here.effective_replayability
