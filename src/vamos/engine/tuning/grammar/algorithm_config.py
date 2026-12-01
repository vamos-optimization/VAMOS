"""The algorithm configuration that a configuration of a parameter space gives.

:func:`config_from_values` is :func:`vamos.algorithms.config_from_values`: it reads the space's own
parameter names only and validates them against the space, then builds the configuration with the
tuning bridges (:func:`~vamos.engine.tuning.racing.bridge_assignments.config_from_assignment`), which
also read the names of earlier spaces. Development after 1.5.3: new.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.foundation.exceptions import ConfigurationError

from ..racing.bridge_assignments import config_from_assignment
from .builtin import builtin_parameter_space
from .configuration import ParameterConfiguration, configuration
from .model import ParameterSpace, ParameterSpaceError

# The run settings that the bridges read beside the space's values: the spaces do not tune them.
RUN_SETTINGS = ("n_obj", "pop_size")


def config_from_values(
    space: str | ParameterSpace,
    values: Mapping[str, object] | ParameterConfiguration,
    *,
    n_obj: int | None = None,
    pop_size: int | None = None,
) -> AlgorithmConfigProtocol:
    """The configuration of the space's algorithm that ``values`` gives; see :func:`vamos.algorithms.config_from_values`."""
    grammar = builtin_parameter_space(space) if isinstance(space, str) else space
    if isinstance(values, ParameterConfiguration):
        if values.space != grammar.identity:
            raise ParameterSpaceError(
                "configuration",
                "space",
                f"the configuration is of {values.space.to_document()!r}, not of {grammar.identity.to_document()!r}",
            )
        values = values.to_values()
    assignment: dict[str, Any] = configuration(grammar, values).to_values()
    for name, setting in zip(RUN_SETTINGS, (n_obj, pop_size)):
        if setting is None:
            continue
        if isinstance(setting, bool) or not isinstance(setting, Integral) or int(setting) < 1:
            raise ConfigurationError(f"{name} must be a positive integer or None; got {setting!r}.")
        if name in assignment:
            raise ConfigurationError(f"{name} is both a parameter of the space {grammar.name!r} and a keyword argument.")
        assignment[name] = int(setting)
    return config_from_assignment(grammar.variant, assignment)


__all__ = ["RUN_SETTINGS", "config_from_values"]
