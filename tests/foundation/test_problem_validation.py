"""The checks of a problem object that ``optimize``, studies and the command line run before a run."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.exceptions import ConfigurationError
from vamos.foundation.problem.validation import validate_problem

_MIXED = {
    "real_idx": np.array([0]),
    "real_lower": np.array([0.0]),
    "real_upper": np.array([1.0]),
    "int_idx": np.array([1]),
    "int_lower": np.array([0]),
    "int_upper": np.array([5]),
    "cat_idx": np.array([2]),
    "cat_cardinality": np.array([3]),
}


class _Problem:
    n_var = 3
    n_obj = 2
    xl: Any = 0.0
    xu: Any = 1.0

    def __init__(self, **attributes: Any) -> None:
        for name, value in attributes.items():
            setattr(self, name, value)

    def evaluate(self, X: np.ndarray, out: dict[str, np.ndarray]) -> None:
        out["F"] = np.zeros((X.shape[0], self.n_obj))


@pytest.mark.parametrize(
    ("attributes", "message"),
    [
        ({"n_var": 0}, "n_var must be a positive integer"),
        ({"n_obj": 0}, "n_obj must be a positive integer"),
        ({"n_constraints": -1}, "n_constraints must be a non-negative integer"),
        ({"xl": [1.0, 0.0, 0.0], "xu": [0.0, 1.0, 1.0]}, "xl must not exceed xu"),
        ({"xl": [0.0, 0.0]}, r"shape \(3,\)"),
        ({"xu": np.inf}, "xu must be finite"),
        ({"encoding": "octal"}, "encoding"),
    ],
    ids=lambda value: "-".join(value) if isinstance(value, dict) else None,
)
def test_a_problem_that_breaks_the_contract_is_rejected(attributes: dict[str, Any], message: str) -> None:
    validate_problem(_Problem())
    with pytest.raises(ConfigurationError, match=message):
        validate_problem(_Problem(**attributes))


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (None, "must describe them in a mixed_spec mapping"),
        ({"cardinality": 3}, "at least one of perm_idx, real_idx, int_idx, cat_idx"),
        ({key: value for key, value in _MIXED.items() if key != "real_upper"}, "real_idx without real_upper"),
        (
            {key: value for key, value in _MIXED.items() if not key.startswith("int_l") and key != "int_upper"},
            "int_idx without int_lower, int_upper",
        ),
        ({key: value for key, value in _MIXED.items() if key != "cat_cardinality"}, "cat_idx without cat_cardinality"),
    ],
    ids=["missing", "without-groups", "real", "integer", "categorical"],
)
def test_a_problem_with_mixed_variables_describes_them(spec: object, message: str) -> None:
    validate_problem(_Problem(encoding="mixed", mixed_spec=_MIXED))
    with pytest.raises(ConfigurationError, match=message):
        validate_problem(_Problem(encoding="mixed") if spec is None else _Problem(encoding="mixed", mixed_spec=spec))
