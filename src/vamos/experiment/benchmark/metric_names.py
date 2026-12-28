"""The metrics that a benchmark can report, checked before its first run."""

from __future__ import annotations

from collections.abc import Sequence

from vamos.foundation.quality_indicators.moocore_indicators import available_indicators, canonical_indicator_name, has_moocore

RUN_MEASURES = ("time_ms", "runtime_ms", "evals", "evaluations", "evals_per_sec", "n_feasible")
"""Measures of each run that the summary has as columns, besides the quality indicators."""

# whv_rect needs rectangles, which a benchmark does not have, and hv_contributions gives one value per solution.
_NOT_ONE_VALUE_PER_FRONT = ("whv_rect", "hv_contributions")


def resolve_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    """The metrics to report, after checking that each run can have a value of every one.

    Parameters
    ----------
    metrics : sequence of str
        Names or aliases of quality indicators, in any case, and names of ``RUN_MEASURES``.

    Returns
    -------
    tuple of str
        The names as given, without repetitions. The exception is the hypervolume, whose column is
        always ``hv``.

    Raises
    ------
    ValueError
        If a name is none of them, or if every metric needs MooCore and it is not installed.
    """
    indicators = [name for name in available_indicators() if name not in _NOT_ONE_VALUE_PER_FRONT]
    canonical = {name: name if name in RUN_MEASURES else _canonical(name) for name in metrics}
    unknown = [name for name, known in canonical.items() if known not in indicators and known not in RUN_MEASURES]
    if unknown:
        raise ValueError(
            f"a benchmark cannot report {', '.join(map(repr, unknown))}. Choose among the indicators "
            f"{', '.join(indicators)} and the measures {', '.join(RUN_MEASURES)}."
        )
    if not has_moocore() and all(known in indicators and known != "hv" for known in canonical.values()):
        raise ValueError(f'{", ".join(canonical)} need MooCore. Install it with pip install "vamos-optimization[compute]", or use hv.')
    return tuple(dict.fromkeys("hv" if known == "hv" else name for name, known in canonical.items()))


def _canonical(name: str) -> str | None:
    try:
        return canonical_indicator_name(name)
    except ValueError:
        return None


__all__ = ["RUN_MEASURES", "resolve_metrics"]
