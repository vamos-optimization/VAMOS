"""What ``optimize`` says about an argument that it does not have: the name of the one that does its work."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from functools import wraps
from typing import TypeVar, cast

from vamos.foundation.checks import did_you_mean

_F = TypeVar("_F", bound=Callable[..., object])

# The names that other libraries, and the configurations of VAMOS, give to what optimize takes, without underscores.
_GENERATIONS = ("ngen", "ngens", "ngeneration", "ngenerations", "gen", "generations", "maxgen", "maxgenerations", "maxiter", "iterations")
_EVALUATIONS = (
    "neval",
    "nevals",
    "nevaluations",
    "maxevals",
    "maxeval",
    "maxfevals",
    "maxnevals",
    "evaluations",
    "budget",
    "nfe",
    "maxnfe",
)
_POPULATION = ("populationsize", "popsize", "popsz", "npop", "nindividuals")
_SEED = ("randomstate", "randomseed", "rngseed", "seeds")
_LIVE = ("callback", "callbacks", "livecallback")
_ENGINE = ("backend", "kernel")
_WORKERS = ("njobs", "nworkers", "workers", "parallel", "nprocesses")
_CONFIGURATION = ("config", "cfg", "algorithmcfg", "algorithmkwargs", "algorithmparams")
_SETTINGS = (
    "crossover",
    "mutation",
    "selection",
    "repair",
    "initializer",
    "sampling",
    "offspringsize",
    "noffsprings",
    "externalarchive",
    "constrainthandling",
    "constraintmode",
    "resultmode",
)
_EQUIVALENTS = (
    (_GENERATIONS, " For a number of generations, pass termination=('n_gen', number)."),
    (_EVALUATIONS, " Did you mean 'max_evaluations'?"),
    (_POPULATION, " Did you mean 'pop_size'?"),
    (_SEED, " Did you mean 'seed'?"),
    (_LIVE, " Did you mean 'live_viz'?"),
    (_ENGINE, " Did you mean 'engine'?"),
    (_WORKERS, " To evaluate in several processes, pass eval_strategy='multiprocessing'."),
    (_CONFIGURATION, " Did you mean 'algorithm_config'?"),
    (_SETTINGS, " It is a setting of the algorithm: pass algorithm_config, built with a class of vamos.algorithms such as NSGAIIConfig."),
)


def _hint(name: str, names: Sequence[str]) -> str:
    key = name.replace("_", "").lower()
    return next((hint for equivalents, hint in _EQUIVALENTS if key in equivalents), "") or did_you_mean(name, names)


def with_argument_hints(function: _F) -> _F:
    """``function``, whose ``TypeError`` for an unknown argument also says which one to use."""
    names = tuple(inspect.signature(function).parameters)

    @wraps(function)
    def call(*args: object, **kwargs: object) -> object:
        unknown = [name for name in kwargs if name not in names]
        if unknown:
            hints = "".join(dict.fromkeys(_hint(name, names) for name in unknown))
            what = "an unexpected keyword argument" if len(unknown) == 1 else "unexpected keyword arguments"
            raise TypeError(f"{function.__name__}() got {what} {', '.join(map(repr, unknown))}.{hints}")
        return function(*args, **kwargs)

    return cast(_F, call)


__all__ = ["with_argument_hints"]
