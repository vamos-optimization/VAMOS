"""The single-objective guide runs as written, in order."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from vamos.algorithms import available_algorithms, objective_range
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "single-objective.md"


def test_the_guide_runs_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    blocks = re.findall(r"```python\n(.*?)\n```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)
    namespace: dict[str, Any] = {}
    seen = []
    for block in blocks:
        exec(compile(block, str(GUIDE), "exec"), namespace)
        seen.append(namespace["result"])

    assert len(blocks) == 4 and capsys.readouterr().out
    first, _, stopped, traced = seen
    assert first.incumbent["feasible"] and first.optimum_gap == first.incumbent["value"]
    assert stopped.meta["stopped_by"] == "target" and stopped.incumbent["value"] <= 1e-8
    assert traced.trace.evaluations_to(1.0) is not None


def test_the_guide_states_how_many_algorithms_accept_one_objective() -> None:
    ranges = {name: objective_range(name) for name in ENABLED_ALGORITHMS}
    accepting = [name for name, limits in ranges.items() if limits.minimum == 1 and limits.maximum is None]

    assert set(ENABLED_ALGORITHMS) <= set(available_algorithms())
    assert len(accepting) == 12 and "the twelve multi-objective ones" in GUIDE.read_text(encoding="utf-8")
