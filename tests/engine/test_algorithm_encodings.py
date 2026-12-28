from unittest.mock import MagicMock

import numpy as np
import pytest

from vamos.engine.algorithm._block_config import configure_algorithm
from vamos.engine.algorithm.agemoea import AGEMOEA
from vamos.foundation.kernel.backend import KernelBackend


class MockBinaryProblem:
    encoding = "binary"
    n_var = 10
    n_obj = 2
    xl = [0] * 10
    xu = [1] * 10


class MockPermutationProblem:
    encoding = "permutation"
    n_var = 10
    n_obj = 2
    xl = [0] * 10
    xu = [9] * 10


@pytest.fixture
def mock_kernel():
    return MagicMock(spec=KernelBackend)


def test_binary_defaults_follow_the_encoding():
    for algorithm in ("moead", "smsemoa"):
        config = configure_algorithm(algorithm, MockBinaryProblem(), pop_size=100)
        assert config.to_dict()["crossover"] == ("uniform", {"prob": 0.9})
        assert config.to_dict()["mutation"] == ("bitflip", {"prob": 0.1})


def test_nsgaiii_permutation_encoding_defaults():
    config = configure_algorithm("nsgaiii", MockPermutationProblem(), pop_size=100)

    assert config.to_dict()["mutation"] == ("swap", {"prob": 0.1})


class MockRealProblem:
    encoding = "real"
    n_var = 12
    n_obj = 3
    xl = [0.0] * 12
    xu = [1.0] * 12


def test_nsgaiii_real_encoding_uses_the_reference_sbx():
    # Deb and Jain (2014) run NSGA-III with SBX's distribution index 30, as NSGAIIIConfig.default() does.
    config = configure_algorithm("nsgaiii", MockRealProblem(), pop_size=92)
    tuned = configure_algorithm("nsgaiii", MockRealProblem(), pop_size=92, block={"crossover": {"method": "sbx", "eta": 15.0}})

    assert config.to_dict()["crossover"] == ("sbx", {"prob": 0.9, "eta": 30.0})
    assert tuned.to_dict()["crossover"] == ("sbx", {"prob": 0.9, "eta": 15.0})


def test_repair_override_rejected_for_binary_encoding():
    with pytest.raises(ValueError, match="Repair operators are only supported for real encoding"):
        configure_algorithm("moead", MockBinaryProblem(), pop_size=100, block={"repair": {"method": "clip"}})


def test_a_block_takes_operators_as_mappings():
    agemoea = configure_algorithm("agemoea", MockBinaryProblem(), pop_size=100, block={"crossover": {"method": "hux", "prob": 0.5}})
    rvea = configure_algorithm("rvea", MockBinaryProblem(), pop_size=100, block={"mutation": {"method": "bitflip", "prob": 0.1}})

    assert agemoea.to_dict()["pop_size"] == rvea.to_dict()["pop_size"] == 100
    assert agemoea.to_dict()["crossover"] == ("hux", {"prob": 0.5})
    assert rvea.to_dict()["mutation"] == ("bitflip", {"prob": 0.1})


# We can also keep the pipeline tests if we want to ensure run() still works
def test_agemoea_pipeline_run_integration(mock_kernel):
    problem = MockBinaryProblem()
    algo = AGEMOEA(configure_algorithm("agemoea", problem, pop_size=100).to_dict(), kernel=mock_kernel)

    from unittest.mock import patch

    from vamos.foundation.eval.backends import SerialEvalBackend

    # Mock backend
    mock_backend = MagicMock(spec=SerialEvalBackend)
    mock_backend.evaluate.return_value.F = np.full((100, 2), 0.1)
    mock_kernel.nsga2_ranking.return_value = (np.zeros(100, dtype=int), np.zeros(100, dtype=float))

    with patch("vamos.engine.algorithm.agemoea.agemoea.VariationPipeline") as MockPipeline:
        algo.run(problem, ("n_gen", 1), seed=0, eval_strategy=mock_backend)
        _, kwargs = MockPipeline.call_args
        # Should default to binary operators
        assert kwargs["encoding"] == "binary"
        assert kwargs["mut_method"] == "bitflip"


_ALGORITHMS = ("nsgaii", "moead", "smsemoa", "nsgaiii", "spea2", "ibea", "smpso", "agemoea", "rvea", "ccmo", "ctaea", "cmoeams")
_DISCRETE_PROBLEMS = ("bin_knapsack", "tsp6", "int_alloc", "mixed_design")


@pytest.mark.parametrize(
    ("algorithm", "problem_name"),
    [
        (algorithm, problem_name)
        for problem_name in _DISCRETE_PROBLEMS
        for algorithm in _ALGORITHMS
        # SMPSO supports real and mixed encodings only.
        if algorithm != "smpso" or problem_name == "mixed_design"
    ],
)
def test_default_config_follows_problem_encoding(algorithm, problem_name):
    import vamos

    problem = vamos.make_problem_selection(problem_name).instantiate()

    # CCMO's two initial populations take 2 * pop_size evaluations, up to 400 with the quick default population.
    budget = 500 if algorithm == "ccmo" else 300
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=budget, seed=1, engine="numpy")

    assert result.data["evaluations"] == budget
    assert len(result) > 0
