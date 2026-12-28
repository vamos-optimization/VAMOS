"""C-TAEA's normalize: the subregions of the truncation of the convergence archive on normalized objectives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import CTAEAConfig
from vamos.exceptions import ConfigurationError
from vamos.foundation.problem.registry import make_problem_selection

from . import _ctaea_reference as reference


class _ScaledC2DTLZ2:
    """C2-DTLZ2 with its objectives multiplied by 1, 10 and 100."""

    def __init__(self) -> None:
        self.problem = make_problem_selection("c2dtlz2", n_var=12, n_obj=3).instantiate()
        self.n_var, self.n_obj, self.n_constraints = self.problem.n_var, self.problem.n_obj, self.problem.n_constraints
        self.xl, self.xu, self.encoding = self.problem.xl, self.problem.xu, self.problem.encoding

    def evaluate(self, X: np.ndarray, out: dict[str, np.ndarray]) -> None:
        self.problem.evaluate(X, out)
        out["F"] = np.asarray(out["F"]) * [1.0, 10.0, 100.0]


def _config(normalize: bool, pop_size: int = 30) -> CTAEAConfig:
    # BLX-alpha and uniform mutation: no np.power, whose rounding depends on the platform's maths library.
    builder = (
        CTAEAConfig.builder().pop_size(pop_size).crossover("blx_alpha", alpha=0.5, prob=0.9).mutation("uniform", prob="1/n", perturb=0.2)
    )
    return builder.normalize(normalize).build()


def _run(normalize: bool, *, engine: str = "numpy", max_evaluations: int = 28 * 12) -> dict[str, Any]:
    result = vamos.optimize(
        _ScaledC2DTLZ2(), algorithm="ctaea", algorithm_config=_config(normalize), max_evaluations=max_evaluations, seed=3, engine=engine
    )
    data: dict[str, Any] = result.data
    return data


def _same(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return all(
        np.array_equal(first[key][array], second[key][array]) for key in ("population", "diversity_archive") for array in ("X", "F", "G")
    )


def test_the_option_is_off_by_default_and_serialized_only_when_it_is_on() -> None:
    default = CTAEAConfig.default(n_var=7)
    on = CTAEAConfig.from_dict({**default.to_dict(), "normalize": True})

    assert default.normalize is False and "normalize" not in default.to_dict()
    assert on.normalize is True and on.to_dict() == {**default.to_dict(), "normalize": True}
    for config in (default, on):
        assert CTAEAConfig.from_dict(json.loads(config.to_json())) == config
    assert _config(True).normalize is True and _config(False).normalize is False


@pytest.mark.parametrize("value", ["false", 1, None, "yes"])
def test_a_value_that_is_not_a_boolean_is_rejected(value: Any) -> None:
    with pytest.raises(ConfigurationError, match="normalize must be True or False"):
        CTAEAConfig.from_dict({**CTAEAConfig.default(n_var=7).to_dict(), "normalize": value})
    with pytest.raises(ConfigurationError, match="normalize must be True or False"):
        CTAEAConfig.builder().normalize(value)


@pytest.mark.parametrize("normalize", [False, True])
def test_a_run_truncates_the_convergence_archive_with_its_option(normalize: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _run(normalize)
    assert not _same(expected, _run(not normalize))

    def convergence_update(F: np.ndarray, violation: np.ndarray, weights: np.ndarray, **_: Any) -> np.ndarray:
        return np.array(reference.convergence_update(F.tolist(), violation.tolist(), weights.tolist(), normalize=normalize))

    monkeypatch.setattr("vamos.engine.algorithm.ctaea.ctaea.convergence_archive_update", convergence_update)

    assert _same(_run(normalize), expected)


@pytest.mark.parametrize("engine", ["numba", "moocore"])
def test_every_engine_gives_the_same_run_with_the_option(engine: str) -> None:
    pytest.importorskip(engine)
    assert _same(_run(True, engine=engine), _run(True))


def test_the_option_spreads_the_solutions_when_the_ranges_of_the_objectives_differ() -> None:
    """Without it, most weight vectors are closest to no solution, and the front is covered worse."""

    def distance(data: dict[str, Any]) -> float:
        F = data["population"]["F"] / [1.0, 10.0, 100.0]
        front = vamos.problems.reference_front("c2dtlz2", 3).points
        return float(np.linalg.norm(front[:, None, :] - F[None, :, :], axis=2).min(axis=1).mean())

    budget = 28 * 80
    assert distance(_run(True, max_evaluations=budget)) < 0.75 * distance(_run(False, max_evaluations=budget))


def _study(configs: dict[str, Any] | None) -> Any:
    return vamos.StudySpec(
        problems=["c1dtlz1"],
        algorithms=["ctaea"],
        seeds=[0],
        pop_size=20,
        n_obj=3,
        max_evaluations=60,
        engine="numpy",
        algorithm_configs=configs,
    )


def test_a_study_plans_and_runs_the_option(tmp_path: Path) -> None:
    from vamos.experiment.artifacts.resolved_reconstruction import reconstruct_resolved_run

    default = vamos.plan_study(_study(None)).plan.tasks[0]
    off = vamos.plan_study(_study({"ctaea": {"normalize": False}})).plan.tasks[0]
    on = vamos.plan_study(_study({"ctaea": {"normalize": True}})).plan.tasks[0]

    # False is the default, so it plans the same task.
    assert off.task_id == default.task_id and "normalize" not in default.resolved_run_spec["algorithm"]["config"]
    assert on.task_id != default.task_id and on.resolved_run_spec["algorithm"]["config"]["normalize"] is True
    reconstructed = reconstruct_resolved_run(on.resolved_run_spec, root=tmp_path).algorithm_config
    assert isinstance(reconstructed, CTAEAConfig) and reconstructed.normalize is True

    completed = vamos.create_study(_study({"ctaea": {"normalize": True}}), output=tmp_path / "study").run()
    reference_ = completed.attempts[0].run_reference
    assert completed.status == "completed" and reference_ is not None
    run = completed.root / "runs" / str(reference_["run_id"])
    assert vamos.load_run(run, verify="all").manifest.resolved_spec["algorithm"]["config"]["normalize"] is True


def test_the_command_line_builder_reads_the_option() -> None:
    from vamos.engine.algorithm.factory import build_algorithm
    from vamos.foundation.core.experiment_config import ExperimentConfig

    problem = make_problem_selection("c1dtlz1", n_var=7, n_obj=3).instantiate()

    def config(block: dict[str, Any]) -> CTAEAConfig:
        _, built = build_algorithm("ctaea", "numpy", problem, ExperimentConfig(population_size=20), variations={"ctaea": block})
        assert isinstance(built, CTAEAConfig)
        return built

    assert config({"normalize": True}).normalize is True
    assert config({}).normalize is False
    with pytest.raises(ConfigurationError, match="normalize must be True or False"):
        config({"normalize": "yes"})
