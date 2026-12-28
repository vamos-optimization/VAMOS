"""The known optimum of a problem with one objective, always with its source."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos import Problem, make_problem, optimize
from vamos.exceptions import ConfigurationError
from vamos.problems import KnownOptimum


def _sphere(n_obj: int = 1, **kwargs: Any) -> Any:
    return make_problem(lambda x: [float(x @ x)] * n_obj, n_var=2, n_obj=n_obj, bounds=[(-1.0, 1.0)] * 2, encoding="real", **kwargs)


def test_the_value_is_a_float_and_the_source_is_kept() -> None:
    optimum = KnownOptimum(np.int64(426), "TSPLIB 1.2 (Reinelt 1991)", proven=False)

    assert type(optimum.value) is float and optimum.value == 426.0
    assert optimum.source == "TSPLIB 1.2 (Reinelt 1991)" and optimum.proven is False


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((float("nan"), "paper"), "finite"),
        ((True, "paper"), "finite"),
        (("0", "paper"), "finite"),
        ((0.0, " "), "source"),
        ((0.0, "paper", 1), "proven"),
    ],
)
def test_a_value_without_meaning_or_source_is_rejected(arguments: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        KnownOptimum(*arguments)


def test_make_problem_rejects_an_optimum_with_several_objectives() -> None:
    with pytest.raises(ConfigurationError, match="one objective"):
        _sphere(n_obj=2, known_optimum=KnownOptimum(0.0, "analytical"))


def test_optimize_rejects_a_bare_number() -> None:
    problem = _sphere()
    problem.known_optimum = 0.0

    with pytest.raises(ConfigurationError, match="KnownOptimum"):
        optimize(problem, algorithm="nsgaii", max_evaluations=20, pop_size=10)


def test_the_gap_uses_the_optimum_of_a_problem_class() -> None:
    class Shifted(Problem):
        known_optimum = KnownOptimum(3.0, "analytical")

        def __init__(self) -> None:
            self.n_var, self.n_obj, self.xl, self.xu = 2, 1, -1.0, 1.0

        def objectives(self, X: np.ndarray) -> np.ndarray:
            return np.sum(X**2, axis=1) + 3.0

    result = optimize(Shifted(), algorithm="nsgaii", max_evaluations=400, pop_size=20, seed=1)

    assert result.incumbent is not None and result.optimum_gap == result.incumbent["value"] - 3.0
    assert 0.0 <= result.optimum_gap < 0.1
