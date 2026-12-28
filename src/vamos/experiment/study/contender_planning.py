"""Planning checks and configurations of named contenders (VAMOS 1.6.0).

The structural checks of a contender belong to ``StudySpec``; the checks that depend on what this VAMOS
offers (its algorithms and built-in parameter spaces) run when a study is planned, so a stored study
still loads after those change.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NoReturn, cast

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.experiment.artifacts.models import deep_thaw

from .contenders import Contender, contenders
from .errors import InvalidStudySpecError, UnresolvedStudyTaskError
from .models import StudySpec

if TYPE_CHECKING:
    from vamos.engine.tuning.grammar import ParameterSpace

# The tuning grammar is imported where a contender gives a parameter space, since vamos.engine.tuning
# loads every tuner; studies without such contenders never import it.


def validate_contenders(spec: StudySpec) -> None:
    """Refuse contenders that name no algorithm or space of this VAMOS, or values outside their space."""
    if not isinstance(spec.algorithms, Mapping):
        return
    if spec.algorithm_configs:
        _refuse(
            f"algorithm_configs.{sorted(spec.algorithm_configs)[0]}",
            "INVALID_STUDY_SPEC",
            "no algorithm_configs beside named contenders",
            sorted(spec.algorithm_configs),
            "Give each contender its configuration in its own config; no study directory was published.",
        )
    for contender in contenders(spec):
        field = f"algorithms.{contender.name}"
        if contender.algorithm not in ENABLED_ALGORITHMS:
            _refuse(
                f"{field}.algorithm",
                "UNKNOWN_ALGORITHM",
                f"one of the built-in algorithms {list(ENABLED_ALGORITHMS)}",
                contender.algorithm,
                "Name a built-in algorithm; no study directory was published.",
            )
        if contender.space is not None:
            from vamos.engine.tuning.grammar import ParameterSpaceError, configuration

            space = _space(contender, field)
            try:
                configuration(space, deep_thaw(contender.values) or {})
            except ParameterSpaceError as exc:
                _refuse(
                    f"{field}.values",
                    "INVALID_PARAMETER_VALUES",
                    f"a configuration of the parameter space {space.name!r}: a value for each active parameter, in its domain",
                    str(exc),
                    "Correct the values; no study directory was published.",
                )


def refuse_name_of_another_algorithm(contender: Contender, *, n_obj: int, encoding: str) -> None:
    """Refuse a contender named after another algorithm that could run this problem, since its rows would be mislabelled.

    The name of an algorithm that cannot run the problem is accepted, so a new algorithm for one objective leaves the
    studies of several objectives as they were. Development after 1.6.0: VAMOS 1.6.0 refused the names of all algorithms.
    """
    named = contender.name.lower()
    if named in ENABLED_ALGORITHMS and named != contender.algorithm.lower() and runs_on(named, n_obj=n_obj, encoding=encoding):
        _refuse(
            f"algorithms.{contender.name}",
            "CONTENDER_NAME_COLLISION",
            f"a contender name that is not the name of another algorithm than {contender.algorithm!r}",
            contender.name,
            "Rename the contender; a name that is another algorithm's would mislabel its rows.",
        )


def _space(contender: Contender, field: str) -> ParameterSpace:
    from vamos.engine.tuning.grammar import builtin_parameter_space, builtin_parameter_space_names

    names = builtin_parameter_space_names()
    if contender.space in names:
        space = builtin_parameter_space(str(contender.space))
        if space.algorithm == contender.algorithm:
            return space
    own = [name for name in names if builtin_parameter_space(name).algorithm == contender.algorithm]
    _refuse(
        f"{field}.space",
        "UNKNOWN_PARAMETER_SPACE",
        f"a built-in parameter space of {contender.algorithm}: {own}",
        contender.space,
        "Name a built-in parameter space of the contender's algorithm; no study directory was published.",
    )


def grammar_configuration(contender: Contender, *, pop_size: int, n_obj: int, encoding: str, index: int) -> dict[str, Any]:
    """The algorithm configuration of a contender given as a configuration of a built-in parameter space.

    The space knows neither the population nor the problem, so the task's population size and number of
    objectives complete the assignment, as when tuning.
    """
    from vamos.engine.tuning.grammar import builtin_parameter_space, configuration
    from vamos.engine.tuning.racing.bridge_assignments import config_from_assignment

    space = builtin_parameter_space(str(contender.space))
    if space.encoding != encoding:
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNRESOLVED_TASK",
            field=f"$.matrix[{index}].algorithm",
            expected=f"a parameter space for {encoding} variables",
            actual={"space": space.name, "encoding": space.encoding},
            action="Use a parameter space of the problem's encoding; no study directory was published.",
        )
    values = configuration(space, deep_thaw(contender.values) or {}).to_values()
    built = config_from_assignment(space.variant, {**values, "pop_size": int(pop_size), "n_obj": int(n_obj)})
    config = dict(built.to_dict())
    if config.get("reference_directions") == {}:
        # NSGA-III's bridge leaves its directions to the run; a study freezes the lattice its default derives from the population.
        del config["reference_directions"]
    return cast(dict[str, Any], config)


def _refuse(field: str, reason: str, expected: object, actual: object, action: str) -> NoReturn:
    raise InvalidStudySpecError(
        operation="resolve study plan",
        reason=reason,
        field=field,
        expected=expected,
        actual=actual,
        action=action,
    )


__all__ = ["grammar_configuration", "refuse_name_of_another_algorithm", "validate_contenders"]
