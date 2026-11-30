"""Stable facade for parameter spaces: the grammars of the ``vamos.parameter-space`` schema.

A space is a tree of an algorithm's parameters, each with a domain and a default; a configuration is a
derivation of the tree, the values of the parameters that its choices make active.
``builtin_parameter_space`` reads a space packaged with VAMOS and ``load_parameter_space`` a space file;
``configuration``, ``default_configuration`` and ``configuration_from_command_line`` build a checked
``ParameterConfiguration``, and ``configuration_from_document`` reads one from a
``vamos.parameter-configuration`` document. ``vamos.algorithms.config_from_values`` turns a configuration
into the algorithm's configuration class.

**Development after 1.5.3:** new. The model and the schemas ``vamos.parameter-space`` 1.0.0 and
``vamos.parameter-configuration`` 1.0.0 are stable; the built-in spaces' contents (their parameters,
ranges and defaults) are not, and each space's SHA-256 identifies its content. See
``docs/project/stability-and-versioning.md``.
"""

from vamos.engine.tuning.grammar import (
    Parameter,
    ParameterConfiguration,
    ParameterSpace,
    ParameterSpaceError,
    SpaceIdentity,
    builtin_parameter_space,
    builtin_parameter_space_names,
    configuration,
    configuration_from_command_line,
    configuration_from_document,
    default_configuration,
    load_parameter_space,
)

__all__ = [
    "Parameter",
    "ParameterConfiguration",
    "ParameterSpace",
    "ParameterSpaceError",
    "SpaceIdentity",
    "builtin_parameter_space",
    "builtin_parameter_space_names",
    "configuration",
    "configuration_from_command_line",
    "configuration_from_document",
    "default_configuration",
    "load_parameter_space",
]
