"""The checks of the operators that a configuration names, before any run: the operator and its options.

A configuration does not know the encoding of the problem, so it takes the names and the options of every encoding; the
run, and a configuration file, which do know it, take those of that encoding alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, cast

from vamos.engine.operators.impl.registry import get_operator_registry, is_program_operator
from vamos.engine.operators.policies.operator_names import REPAIR_METHODS, suggested_option, unsupported_operator
from vamos.engine.operators.policies.operator_options import MUTATION_FACTOR_OPTIONS, constructor_options, discrete_options
from vamos.engine.variation.helpers import operator_function, operator_tables
from vamos.engine.variation.protocol import RepairOperator
from vamos.foundation.checks import check_options
from vamos.foundation.exceptions import ConfigurationError

#: The operators that an algorithm reads in its own way, with the options that each one takes; ``None`` checks no option.
OwnOperators = Mapping[str, Sequence[str] | None]
# The options that the messages list, and all those accepted, or ``None`` for an operator that takes any.
_Options = tuple[tuple[str, ...], tuple[str, ...] | None]


def operator_options(kind: str, method: str) -> dict[str, tuple[str, ...]]:
    """The options of an operator, by the encodings that have it: the ones that the messages list."""
    return {encoding: listed for encoding, (listed, _) in _options(kind, method.strip().lower()).items()}


def check_operator(
    kind: str,
    method: str,
    params: Mapping[str, object],
    *,
    encoding: str | None = None,
    own: OwnOperators | None = None,
) -> None:
    """Raise ``ConfigurationError`` unless some encoding, or ``encoding``, has this operator and it takes these options.

    An option without a value (``None``) keeps its default whatever its name. A crossover or a mutation that a program
    registers without an encoding is accepted with any option: the run says that no encoding has it.
    """
    key = method.strip().lower()
    given = [name for name, value in params.items() if value is not None]
    label = f"{method} {kind}"
    if own is not None and key in own:
        allowed = own[key]
        if allowed is not None:
            check_options(label, given, allowed, suggest=partial(suggested_option, kind))
        return
    by_encoding = _options(kind, key)
    if encoding is not None and kind != "repair":
        by_encoding = {name: options for name, options in by_encoding.items() if name == encoding}
    if not by_encoding:
        if is_program_operator(key):
            return
        raise ConfigurationError(unsupported_operator(kind, method, operator_tables(), encoding=encoding))
    accepted: dict[str, None] = {}
    for _, options in by_encoding.values():
        if options is None:
            return
        accepted.update(dict.fromkeys(options))
    listed = tuple(dict.fromkeys(name for options, _ in by_encoding.values() for name in options))
    check_options(label, given, tuple(accepted), listed=_listing(by_encoding), suggest=lambda name, _: suggested_option(kind, name, listed))


def build_repair(method: str, params: Mapping[str, Any]) -> RepairOperator:
    """The repair of this name, or ``ConfigurationError`` for another name or for an option that it does not take."""
    check_operator("repair", method, params)
    operator = cast(type[Any], get_operator_registry().get(method.strip().lower()))
    try:
        return cast(RepairOperator, operator(**params))
    except TypeError as exc:
        raise ConfigurationError(f"Failed to initialize repair '{method}': {exc}") from exc


def _options(kind: str, key: str) -> dict[str, _Options]:
    """The options that the messages list and all those accepted, by the encodings that have the operator."""
    if kind == "repair":
        known = key in REPAIR_METHODS or is_program_operator(key)
        return {"real": constructor_options(get_operator_registry().get(key))} if known else {}
    found: dict[str, _Options] = {}
    for encoding, names in operator_tables()[kind].items():
        if key in names:
            operator = operator_function(kind, encoding, key)
            listed, accepted = constructor_options(operator) if encoding == "real" else discrete_options(operator)
            factors = MUTATION_FACTOR_OPTIONS if kind == "mutation" else ()
            found[encoding] = (listed, None if accepted is None else (*accepted, *factors))
    return found


def _listing(by_encoding: Mapping[str, _Options]) -> str:
    """The options, or those of each encoding when they differ: ``prob, eta, prob_var (real) or prob, eta (integer)``."""
    encodings: dict[tuple[str, ...], list[str]] = {}
    for encoding, (listed, _) in by_encoding.items():
        encodings.setdefault(listed, []).append(encoding)
    if len(encodings) == 1:
        return ", ".join(next(iter(encodings))) or "none"
    return " or ".join(f"{', '.join(options)} ({', '.join(names)})" for options, names in encodings.items())


__all__ = ["OwnOperators", "build_repair", "check_operator", "operator_options"]
