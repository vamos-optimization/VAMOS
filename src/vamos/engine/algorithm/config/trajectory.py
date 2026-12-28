"""What the configurations of the algorithms that follow one solution share. Development after 1.6.0: new."""

from __future__ import annotations

from vamos.foundation.checks import did_you_mean
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.local_moves import neighborhoods


def check_name(algorithm: str, field: str, value: object, options: tuple[str, ...]) -> None:
    """Reject a value that is not one of ``options``, with the closest of them."""
    if value not in options:
        raise ConfigurationError(f"{algorithm}'s {field} must be one of {', '.join(options)}; got {value!r}.{did_you_mean(value, options)}")


def check_neighborhood(algorithm: str, field: str, value: object) -> None:
    """Reject a value that is not the name of a built-in neighbourhood."""
    check_name(algorithm, field, value, tuple(neighborhoods()))


__all__ = ["check_name", "check_neighborhood"]
