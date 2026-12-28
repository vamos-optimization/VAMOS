import pytest

from vamos.experiment.algorithm_run import RunRequest, prepare_run
from vamos.experiment.experiment_config import ExperimentConfig
from vamos.experiment.run_configuration import run_configuration
from vamos.foundation.problem.registry import make_problem_selection


@pytest.mark.smoke
def test_engine_can_run_nsgaii_minimal():
    selection = make_problem_selection("zdt1", n_var=4)
    config = ExperimentConfig(population_size=6, offspring_population_size=6, max_evaluations=20, seed=3)
    problem = selection.instantiate()
    request = RunRequest(problem, "nsgaii", run_configuration("nsgaii", problem, config), ("max_evaluations", 20), seed=config.seed)
    result = prepare_run(request).execute().payload
    assert result["F"].shape[0] > 0
