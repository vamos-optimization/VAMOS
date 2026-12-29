"""Checks of named options and numbers, which raise ``ConfigurationError`` instead of falling back to a default."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from numbers import Integral, Real

from vamos.foundation.exceptions import ConfigurationError, _suggest_names


def did_you_mean(value: object, options: Sequence[str]) -> str:
    """`` Did you mean 'x'?`` for the option closest to ``value``, in any letter case, or an empty string."""
    matches = _suggest_names(str(value), list(options))
    return f" Did you mean '{matches[0]}'?" if matches else ""


def check_options(
    label: str,
    given: Iterable[object],
    allowed: Sequence[str],
    *,
    listed: str | None = None,
    suggest: Callable[[str, Sequence[str]], str] = did_you_mean,
) -> None:
    """Raise unless every name in ``given`` is one of the ``allowed`` options of ``label``.

    The message lists the allowed options, or ``listed`` in their place, and the one that ``suggest`` finds for each name.
    """
    unknown = sorted({str(name) for name in given} - set(allowed))
    if unknown:
        hints = "".join(dict.fromkeys(suggest(name, allowed) for name in unknown))
        raise ConfigurationError(
            f"Unsupported {label} options: {', '.join(unknown)}; it takes {listed or ', '.join(allowed) or 'none'}.{hints}"
        )


def check_finite(field: str, value: object, *, minimum: float, maximum: float = math.inf, strict: bool = False) -> float:
    """``value`` as a float, or raise unless it is a finite number in the domain; ``strict`` leaves ``minimum`` out."""
    number = float(value) if isinstance(value, Real) and not isinstance(value, bool) else math.nan
    below = number <= minimum if strict else number < minimum
    if not math.isfinite(number) or below or number > maximum:
        if math.isfinite(maximum):
            domain = f"in {'(' if strict else '['}{minimum:g}, {maximum:g}]"
        else:
            domain = f"finite and {'>' if strict else '>='} {minimum:g}" if math.isfinite(minimum) else "finite"
        raise ConfigurationError(f"{field} must be {domain}; got {value!r}.")
    return number


def check_positive_int(field: str, value: object, *, or_zero: bool = False) -> int:
    """``value`` as an int, or raise unless it is an integer of at least 1, or of at least 0 with ``or_zero``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < (0 if or_zero else 1):
        raise ConfigurationError(f"{field} must be {'an integer of at least 0' if or_zero else 'a positive integer'}; got {value!r}.")
    return int(value)


__all__ = ["check_finite", "check_options", "check_positive_int", "did_you_mean"]
