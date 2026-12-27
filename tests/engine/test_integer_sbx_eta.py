"""The integer SBX crossover and the polynomial mutation each use their own ``eta``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.operators.impl.integer import integer_polynomial_mutation, integer_sbx_crossover
from vamos.engine.operators.policies.moead import build_variation_operators as build_moead
from vamos.engine.operators.policies.nsgaiii import build_variation_operators as build_nsgaiii
from vamos.engine.operators.policies.smsemoa import build_variation_operators as build_smsemoa
from vamos.engine.operators.policies.spea2 import build_variation_operators as build_spea2

LOWER, UPPER = np.zeros(6), np.full(6, 1000.0)


@pytest.mark.parametrize("mutation", ["pm", "polynomial"])
@pytest.mark.parametrize("build", [build_moead, build_nsgaiii, build_smsemoa, build_spea2])
def test_each_operator_uses_its_own_eta(build: Any, mutation: str) -> None:
    X = np.random.default_rng(0).integers(0, 1001, size=(200, 6))
    config = {"crossover": ("sbx", {"prob": 1.0, "eta": 2.0}), "mutation": (mutation, {"prob": 1.0, "eta": 50.0})}
    crossover, mutate = [part for part in build(config, "integer", 6, LOWER, UPPER, np.random.default_rng(1)) if callable(part)][:2]

    expected = integer_sbx_crossover(X.copy(), 1.0, 2.0, LOWER, UPPER, np.random.default_rng(5))
    assert np.array_equal(np.reshape(crossover(X.copy(), np.random.default_rng(5)), expected.shape), expected)
    mutated = X.copy()
    integer_polynomial_mutation(mutated, 1.0, 50.0, LOWER, UPPER, np.random.default_rng(5))
    assert np.array_equal(mutate(X.copy(), np.random.default_rng(5)), mutated)
