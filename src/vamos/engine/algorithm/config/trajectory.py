"""What the configurations of the algorithms that follow one solution share. Development after 1.6.0: new."""

from __future__ import annotations

from typing import Literal

from vamos.foundation.checks import did_you_mean
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.local_moves import neighborhoods

#: How a descent chooses its next move.
Improvement = Literal["first", "best"]


def check_name(algorithm: str, field: str, value: object, options: tuple[str, ...]) -> None:
    """Reject a value that is not one of ``options``, with the closest of them."""
    if value not in options:
        raise ConfigurationError(f"{algorithm}'s {field} must be one of {', '.join(options)}; got {value!r}.{did_you_mean(value, options)}")


def check_neighborhood(algorithm: str, field: str, value: object) -> None:
    """Reject a value that is not the name of a built-in neighbourhood."""
    check_name(algorithm, field, value, tuple(neighborhoods()))


def check_same_encoding(algorithm: str, neighborhood: str, field: str, change: str, encodings: tuple[str, ...]) -> None:
    """Reject a random ``change`` of a solution that does not take the solutions of the neighbourhood."""
    moves = neighborhoods()[neighborhood].encodings
    if not set(moves) & set(encodings):
        raise ConfigurationError(
            f"{algorithm}'s neighborhood '{neighborhood}' moves {' or '.join(moves)} solutions and its {field} "
            f"'{change}' changes {' or '.join(encodings)} ones."
        )


__all__ = ["Improvement", "check_name", "check_neighborhood", "check_same_encoding"]
