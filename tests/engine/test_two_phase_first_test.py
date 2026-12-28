"""When the race of ``TwoPhaseTuner`` makes its first elimination."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from vamos.engine.tuning import EvalContext, Instance, ParamSpace, Real, TuningTask, TwoPhaseScenario, TwoPhaseTuner

CONFIGS = 6


def _blocks_with_everyone(**phase2: Any) -> int:
    """The blocks on which the race evaluated all its configurations, whose scores are far apart."""
    task = TuningTask("t", ParamSpace({"x": Real("x", 0.0, 1.0)}), [Instance("a", 1)], list(range(12)), 10)
    # The screening keeps everyone without evaluating anything.
    screening: dict[str, Any] = {"phase1_configs": CONFIGS, "phase1_budgets": (5,), "phase1_min_survivors": CONFIGS}
    runs: Counter[int] = Counter()

    def evaluate(config: dict[str, Any], ctx: EvalContext) -> float:
        runs[ctx.seed] += 1
        return float(config["x"])

    TwoPhaseTuner(task, TwoPhaseScenario(**screening, **phase2, verbose=False), seed=1).run(evaluate)
    return sum(count == CONFIGS for count in runs.values())


@pytest.mark.parametrize(
    ("first_test", "min_blocks", "expected"),
    [(None, None, 5), (None, 2, 5), (None, 8, 8), (3, None, 3), (4, 2, 4), (2, 4, 4), (7, 2, 7)],
)
def test_the_first_elimination_waits_for_both_settings(first_test: int | None, min_blocks: int | None, expected: int) -> None:
    given = {"phase2_first_test": first_test, "phase2_min_blocks_before_elimination": min_blocks}
    assert _blocks_with_everyone(**{name: value for name, value in given.items() if value is not None}) == expected


@pytest.mark.parametrize("name", ["phase2_first_test", "phase2_min_blocks_before_elimination"])
def test_a_wait_below_one_block_is_rejected_before_the_screening(name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} must be >= 1"):
        TwoPhaseScenario(**{name: 0})
