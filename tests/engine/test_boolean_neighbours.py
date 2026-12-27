"""Racing varies and learns boolean parameters as it does the categorical ones."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.tuning import Boolean, Categorical, ModelBasedSampler, ParamSpace, Real
from vamos.engine.tuning.racing.refill import make_neighbor_config

SPACE = ParamSpace({"flag": Boolean("flag"), "kind": Categorical("kind", ["u", "v"]), "x": Real("x", 0.0, 1.0)})
DRAWS = 5000


def _good(share: float, count: int = 20) -> list[dict[str, Any]]:
    """Good configurations with the flag on in a ``share`` of them, and ``kind`` equal to "u" in the same ones."""
    return [{"flag": i < share * count, "kind": "u" if i < share * count else "v", "x": 0.5} for i in range(count)]


@pytest.mark.parametrize("flag", [False, True])
def test_a_neighbour_changes_a_boolean_as_often_as_a_category(flag: bool) -> None:
    rng = np.random.default_rng(0)
    neighbours = [make_neighbor_config({"flag": flag, "kind": "u", "x": 0.5}, SPACE, rng) for _ in range(DRAWS)]
    assert all(type(neighbour["flag"]) is bool for neighbour in neighbours)
    changed = np.mean([neighbour["flag"] is not flag for neighbour in neighbours])
    assert changed == pytest.approx(0.3, abs=0.04)
    assert changed == pytest.approx(np.mean([neighbour["kind"] == "v" for neighbour in neighbours]), abs=0.05)


def test_the_marginal_model_learns_the_share_of_a_boolean() -> None:
    sampler = ModelBasedSampler(SPACE, exploration_prob=0.0, joint_sampling_prob=0.0)
    sampler.update(_good(0.9))
    rng = np.random.default_rng(0)
    drawn = [sampler.sample(rng) for _ in range(DRAWS)]
    assert all(type(config["flag"]) is bool for config in drawn)
    assert np.mean([config["flag"] for config in drawn]) == pytest.approx(0.9, abs=0.03)


def test_the_joint_model_varies_a_boolean_around_its_anchor() -> None:
    sampler = ModelBasedSampler(SPACE, exploration_prob=0.0, joint_sampling_prob=1.0)
    sampler.update(_good(0.5))
    rng = np.random.default_rng(0)
    drawn = [sampler.sample(rng) for _ in range(DRAWS)]
    # Flag and kind agree in every anchor. Each one is drawn again with probability 0.2, and half of those draws change it.
    assert np.mean([config["flag"] == (config["kind"] == "u") for config in drawn]) == pytest.approx(0.82, abs=0.03)


def test_a_space_of_booleans_only_uses_its_model() -> None:
    sampler = ModelBasedSampler(ParamSpace({"flag": Boolean("flag")}), exploration_prob=0.0, joint_sampling_prob=0.0)
    sampler.update([{"flag": True}] * 6)
    rng = np.random.default_rng(0)
    assert all(sampler.sample(rng)["flag"] for _ in range(50))
