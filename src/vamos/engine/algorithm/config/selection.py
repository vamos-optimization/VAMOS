"""The parent selections that a configuration names, and their options."""

from __future__ import annotations

from collections.abc import Mapping

from vamos.foundation.exceptions import ConfigurationError

from .validation import _check_finite, _check_positive_int, did_you_mean, operator_pair

#: The parent selections and the option of each one, with its default.
#:
#: ``ranking`` is a linear ranking: the best of ``n`` solutions is a parent with probability ``sp / n`` and the worst with
#: ``(2 - sp) / n``. With ``sp = 2`` it is jMetal's, but for a term of order ``1 / n``.
_SELECTIONS: dict[str, tuple[str, float] | None] = {
    "tournament": ("size", 2),
    "random": None,
    "boltzmann": ("temperature", 2.0),
    "ranking": ("sp", 2.0),
    "sus": None,
}


def parent_selection(selection: object, algorithm: str, *, methods: tuple[str, ...] = tuple(_SELECTIONS)) -> tuple[str, float]:
    """The method of a ``(method, options)`` pair and the value of its option, its default when it is not given.

    The value is the size of ``"tournament"``, the ``temperature`` of ``"boltzmann"`` or the ``sp`` of ``"ranking"``;
    ``"random"`` and ``"sus"`` take no options, and give 2. ``methods`` are those that ``algorithm`` runs.

    Raises
    ------
    ConfigurationError
        For a method that the algorithm does not run, an option that the method does not take, or a value outside its domain.
    """
    pair = operator_pair(selection)
    if not (isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str) and isinstance(pair[1], Mapping)):
        raise ConfigurationError(f"{algorithm}'s selection must be a (method, options) pair; got {selection!r}.")
    method, options = pair[0].strip().lower(), pair[1]
    if method not in methods:
        hint = did_you_mean(method, methods)
        raise ConfigurationError(f"{algorithm} does not support selection {pair[0]!r}; use one of {', '.join(methods)}.{hint}")
    name, default = _SELECTIONS[method] or ("", 2)
    unexpected = sorted(set(options) - {name})
    if unexpected:
        takes = f"it takes {name!r}" if name else "it takes none"
        raise ConfigurationError(f"Unsupported {method} selection options: {', '.join(unexpected)}; {takes}.")
    value = options.get(name, default)
    if name == "size":
        _check_positive_int("selection 'tournament' parameter size", value)
    elif name == "temperature":
        _check_finite("selection 'boltzmann' parameter temperature", value, minimum=0.0, strict=True)
    elif name == "sp":
        _check_finite("selection 'ranking' parameter sp", value, minimum=1.0, maximum=2.0)
    return method, value


__all__ = ["parent_selection"]
