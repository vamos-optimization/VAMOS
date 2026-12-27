"""The options that each operator takes, for the operators whose builders read them one by one.

The other real-coded operators are classes, whose constructors reject an unknown option.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vamos.foundation.checks import check_finite, check_options

#: MOEA/D's DE crossover.
DE_CROSSOVER_OPTIONS = ("cr", "f", "scheme", "base", "CR", "F")
#: SMPSO's polynomial mutation.
POLYNOMIAL_MUTATION_OPTIONS = ("prob", "eta", "prob_factor", "mutation_prob_factor")


def check_de_options(method: str, params: Mapping[str, Any]) -> None:
    """Raise ``ConfigurationError`` for an option that MOEA/D's DE crossover does not take, or an invalid ``f``."""
    check_options(f"{method} crossover", params, DE_CROSSOVER_OPTIONS)
    for key in ("f", "F"):
        if key in params:
            check_finite(f"crossover {method!r} parameter {key}", params[key], minimum=0.0)


__all__ = ["DE_CROSSOVER_OPTIONS", "POLYNOMIAL_MUTATION_OPTIONS", "check_de_options"]
