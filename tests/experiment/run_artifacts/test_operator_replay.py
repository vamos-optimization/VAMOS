"""Exact replay rebuilds a run with any of VAMOS's own operators, under any of their names."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import NSGAIIConfig
from vamos.engine.algorithm.config.base import _STATIC_OPERATOR_NAMES
from vamos.engine.variation import helpers
from vamos.experiment.artifacts.component_support import BUILT_IN_OPERATORS
from vamos.experiment.artifacts.errors import ReplayUnavailableError
from vamos.experiment.artifacts.specs import _OPERATOR_ALIASES

PROBLEMS = {"real": "zdt1", "binary": "bin_knapsack", "integer": "int_alloc", "permutation": "tsp6", "mixed": "mixed_design"}
TABLES = {"real": "REAL", "binary": "BINARY", "integer": "INT", "permutation": "PERM", "mixed": "MIXED"}
REPAIRS = ("clip", "clamp", "reflect", "random", "resample", "round", "wrap", "wrapping", "midpoint", "midpoint_base")
# An array of the caller's, and a repair that needs the constraint functions of the caller.
NOT_REPLAYABLE = {"custom", "gradient"}


def _names(encoding: str, role: str) -> list[str]:
    return sorted(str(name) for name in getattr(helpers, f"{TABLES[encoding]}_{role.upper()}").keys())


CASES = [
    *[(encoding, role, name) for encoding in PROBLEMS for role in ("crossover", "mutation") for name in _names(encoding, role)],
    *[("real", "selection", name) for name in sorted(_STATIC_OPERATOR_NAMES["selection"])],
    *[("real", "initializer", name) for name in sorted(_STATIC_OPERATOR_NAMES["initializer"] - NOT_REPLAYABLE)],
    *[("real", "repair", name) for name in REPAIRS],
]


# More than the 20 reference points of the scatter-search initializer, which otherwise is the Latin hypercube.
POP_SIZE = 24


def _config(encoding: str, role: str, name: str) -> Any:
    builder = NSGAIIConfig.builder().pop_size(POP_SIZE)
    default = NSGAIIConfig.default(pop_size=POP_SIZE, encoding=encoding)
    for own in ("crossover", "mutation", "selection"):
        operator, params = getattr(default, own)
        getattr(builder, own)(operator, **params)
    return getattr(builder, role)(name).build()


@pytest.mark.parametrize(("encoding", "role", "name"), CASES)
def test_a_run_with_a_built_in_operator_replays(encoding: str, role: str, name: str, tmp_path: Path) -> None:
    config = _config(encoding, role, name)
    result = vamos.optimize(
        PROBLEMS[encoding], algorithm="nsgaii", algorithm_config=config, max_evaluations=2 * POP_SIZE, engine="numpy", seed=3
    )
    source = vamos.save_result(result, tmp_path / "source")
    recorded = source.manifest.resolved_spec["operators"][role]
    assert recorded["component_id"] == f"vamos.operator:{_OPERATOR_ALIASES[name]}@1"
    assert vamos.verify_run(source.root).effective_replayability == "exact"

    assert vamos.reproduce(source.root, output=tmp_path / "replay").exact is True


def test_every_name_of_an_operator_is_replayable() -> None:
    names = {name for _, _, name in CASES}
    # `neighborhood` is MOEA/D's selection, and `differential_evolution` the recorded name of `de`.
    assert names | {"neighborhood", "differential_evolution"} == set(_OPERATOR_ALIASES)
    assert set(_OPERATOR_ALIASES.values()) == set(BUILT_IN_OPERATORS)
    # A recorded name is one of the operator's own, which replay hands back to the configuration.
    assert all(_OPERATOR_ALIASES[name] == name for name in BUILT_IN_OPERATORS)


def _middle() -> np.ndarray[Any, Any]:
    return np.full((8, 30), 0.5)


def test_the_operator_of_the_caller_stays_out_of_replay(tmp_path: Path) -> None:
    builder = NSGAIIConfig.builder().pop_size(8).crossover("sbx").mutation("pm").selection("tournament")
    config = builder.initializer("custom", fn=_middle).build()
    result = vamos.optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=16, engine="numpy", seed=3)
    source = vamos.save_result(result, tmp_path / "source")
    assert vamos.verify_run(source.root).effective_replayability != "exact"
    with pytest.raises(ReplayUnavailableError):
        vamos.reproduce(source.root, output=tmp_path / "replay")
