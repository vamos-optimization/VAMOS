"""An argument that ``optimize`` does not have raises the same ``TypeError`` as before, which now says the one to use."""

from __future__ import annotations

import inspect
import pickle

import pytest

import vamos
from vamos.experiment import _argument_hints


@pytest.mark.parametrize(
    ("argument", "hint"),
    [
        ("n_gen", "termination=('n_gen', number)"),
        ("max_generations", "termination=('n_gen', number)"),
        ("pop_sz", "Did you mean 'pop_size'?"),
        ("population_size", "Did you mean 'pop_size'?"),
        ("n_evals", "Did you mean 'max_evaluations'?"),
        ("max_evals", "Did you mean 'max_evaluations'?"),
        ("max_evaluation", "Did you mean 'max_evaluations'?"),
        ("random_state", "Did you mean 'seed'?"),
        ("callback", "Did you mean 'live_viz'?"),
        ("backend", "Did you mean 'engine'?"),
        ("n_jobs", "eval_strategy='multiprocessing'"),
        ("config", "Did you mean 'algorithm_config'?"),
        ("crossover", "pass algorithm_config"),
    ],
)
def test_optimize_says_which_argument_to_use(argument: str, hint: str) -> None:
    with pytest.raises(TypeError) as caught:
        vamos.optimize("zdt1", **{argument: 20})
    message = str(caught.value)
    assert message.startswith(f"optimize() got an unexpected keyword argument '{argument}'.")
    assert hint in message


def test_an_argument_like_no_other_has_no_hint() -> None:
    with pytest.raises(TypeError, match=r"^optimize\(\) got an unexpected keyword argument 'zzz'\.$"):
        vamos.optimize("zdt1", zzz=1)


def test_the_message_names_every_unknown_argument() -> None:
    with pytest.raises(TypeError, match=r"arguments 'n_gen', 'popsize'\. .*termination=.* Did you mean 'pop_size'\?$"):
        vamos.optimize("zdt1", n_gen=20, popsize=20)


def test_the_hints_point_to_arguments_that_exist() -> None:
    names = set(inspect.signature(vamos.optimize).parameters)
    equivalents = [name for group, _ in _argument_hints._EQUIVALENTS for name in group]
    assert len(equivalents) == len(set(equivalents))
    assert not names & set(equivalents)
    assert {"termination", "max_evaluations", "pop_size", "seed", "live_viz", "engine", "eval_strategy", "algorithm_config"} <= names


def test_optimize_keeps_its_signature_and_its_identity() -> None:
    parameters = inspect.signature(vamos.optimize).parameters
    assert next(iter(parameters)) == "problem"
    assert parameters["seed"].default == 42
    assert not any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())
    assert pickle.loads(pickle.dumps(vamos.optimize)) is vamos.optimize
