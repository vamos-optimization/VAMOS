"""A task that cannot run again does not keep the others from being resumed or retried."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.exceptions import ConfigurationError
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import RetryLimitError, RetryNotAllowedError

_Outcome = Callable[[], None]


def _raise(error: BaseException) -> _Outcome:
    def outcome() -> None:
        raise error

    return outcome


_TRANSIENT = _raise(RuntimeError("transient"))
_DETERMINISTIC = _raise(ConfigurationError("not a valid configuration"))
_KILLED = _raise(SystemExit(9))


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[vamos.Study, dict[int, _Outcome]]]:
    """A study of three tasks, whose optimizations end as ``outcomes`` says for their place in the execution."""
    import vamos.experiment.study.execution as execution

    outcomes: dict[int, _Outcome] = {}
    seeds: list[int] = []

    def optimize(reconstructed: Any, *, root: Path) -> OptimizationResult:
        outcomes.get(seeds.index(reconstructed.seed), lambda: None)()
        shapes = {"F": reconstructed.n_obj, "X": reconstructed.n_var}
        return OptimizationResult({**{name: np.zeros((1, size)) for name, size in shapes.items()}, "evaluations": 8, "generations": 2})

    monkeypatch.setattr(execution, "_execute_optimization", optimize)

    def create(*, max_attempts: int = 3, **by_place: _Outcome) -> tuple[vamos.Study, dict[int, _Outcome]]:
        outcomes.update({("first", "second").index(place): outcome for place, outcome in by_place.items()})
        spec = vamos.StudySpec(
            problems=["zdt1"],
            algorithms=["nsgaii"],
            seeds=(0, 1, 2),
            max_evaluations=8,
            pop_size=4,
            on_error="continue",
            max_attempts_per_task=max_attempts,
        )
        created = vamos.create_study(spec, output=tmp_path / "study")
        seeds.extend(int(task.resolved_run_spec["seed"]) for task in sorted(created.plan.tasks, key=lambda task: task.task_id))
        return created, outcomes

    return create


def _states(study: vamos.Study) -> dict[int, tuple[str, int]]:
    """The state and the number of attempts of each task, in execution order."""
    return {place: (task.state, len(task.attempts)) for place, task in enumerate(sorted(study.tasks, key=lambda task: task.task_id))}


def _crashed(created: vamos.Study, times: int) -> vamos.Study:
    """The study after its first task ended the process that many times: in its run and in the resumes that follow."""
    for operation in ["run", *["resume"] * (times - 1)]:
        with pytest.raises(SystemExit):
            getattr(vamos.load_study(created.root), operation)()
    return vamos.load_study(created.root)


@pytest.mark.parametrize("operation", ["retry", "resume"])
def test_a_deterministic_failure_does_not_block_the_retry_of_a_transient_one(
    study: Any, operation: str, caplog: pytest.LogCaptureFixture
) -> None:
    created, outcomes = study(first=_DETERMINISTIC, second=_TRANSIENT)
    failed = created.run()
    assert _states(failed) == {0: ("failed", 1), 1: ("failed", 1), 2: ("succeeded", 1)}
    assert len(failed.inspect().retryable_task_ids) == 1
    outcomes.clear()

    with caplog.at_level(logging.WARNING, logger="vamos"):
        retried = failed.retry() if operation == "retry" else failed.resume(retry_failed=True)

    assert _states(retried) == {0: ("failed", 1), 1: ("succeeded", 2), 2: ("succeeded", 1)}
    assert retried.status == "completed_with_failures"
    assert [record.getMessage() for record in caplog.records if "cannot run again" in record.getMessage()] != []
    with pytest.raises(RetryNotAllowedError, match="NONRETRYABLE_FAILURE"):
        retried.retry()


def test_nothing_is_logged_when_every_failed_task_runs_again(study: Any, caplog: pytest.LogCaptureFixture) -> None:
    created, outcomes = study(first=_TRANSIENT, second=_TRANSIENT)
    failed = created.run()
    outcomes.clear()

    with caplog.at_level(logging.WARNING, logger="vamos"):
        retried = failed.retry()

    assert retried.status == "completed"
    assert [record.getMessage() for record in caplog.records if "cannot run again" in record.getMessage()] == []


def test_a_task_without_attempts_left_does_not_block_the_retry_of_another(study: Any) -> None:
    created, outcomes = study(max_attempts=2, first=_KILLED, second=_TRANSIENT)
    with pytest.raises(SystemExit):
        created.run()
    outcomes[0] = _TRANSIENT
    failed = vamos.load_study(created.root).resume()
    assert _states(failed) == {0: ("failed", 2), 1: ("failed", 1), 2: ("succeeded", 1)}
    outcomes.clear()

    retried = failed.retry()

    assert _states(retried) == {0: ("failed", 2), 1: ("succeeded", 2), 2: ("succeeded", 1)}
    with pytest.raises(RetryLimitError, match="RETRY_LIMIT_REACHED"):
        retried.retry()


def test_a_task_that_always_kills_the_process_does_not_block_the_pending_ones(study: Any) -> None:
    created, _ = study(max_attempts=2, first=_KILLED)
    crashed = _crashed(created, 2)

    resumed = crashed.resume()

    # The study stays paused: the interrupted task never got a result.
    assert _states(resumed) == {0: ("interrupted", 2), 1: ("succeeded", 1), 2: ("succeeded", 1)}
    assert resumed.status == "paused"
    report = resumed.inspect()
    assert (report.runnable_task_ids, report.runnable_work, report.next_actions) == ((), False, ("summarize",))
    for operation in (resumed.resume, resumed.retry, lambda: resumed.retry(failed_only=False)):
        with pytest.raises(RetryLimitError, match="RETRY_LIMIT_REACHED"):
            operation()


def test_retry_says_that_an_interrupted_task_has_no_attempts_left_while_others_are_pending(study: Any) -> None:
    created, _ = study(max_attempts=1, first=_KILLED)
    crashed = _crashed(created, 1)

    with pytest.raises(RetryLimitError, match="RETRY_LIMIT_REACHED"):
        crashed.retry()

    report = vamos.load_study(created.root).inspect()
    assert (len(report.runnable_task_ids), report.next_actions) == (2, ("resume",))


def test_an_interrupted_task_with_attempts_left_is_still_to_resume(study: Any) -> None:
    created, outcomes = study(max_attempts=2, first=_KILLED)
    crashed = _crashed(created, 1)

    # No task failed, so the retry only records that the attempt was interrupted.
    reconciled = crashed.retry()

    assert _states(reconciled) == {0: ("interrupted", 1), 1: ("pending", 0), 2: ("pending", 0)}
    assert (len(reconciled.inspect().runnable_task_ids), reconciled.inspect().next_actions) == (3, ("resume",))
    outcomes.clear()
    assert reconciled.resume().status == "completed"
