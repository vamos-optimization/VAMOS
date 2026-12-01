"""The reference front of a registered problem, as its points and the file they come from.

:func:`reference_front` is :func:`vamos.problems.reference_front`; it reads the file that
:func:`~vamos.foundation.problem.resolver.resolve_reference_front_path` finds. Development after 1.5.3: new.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.exceptions import ConfigurationError, InvalidProblemError
from vamos.foundation.problem.registry import get_problem_specs
from vamos.foundation.problem.resolver import REFERENCE_FRONT_SOURCES, resolve_reference_front_path


@dataclass(frozen=True, eq=False)
class ReferenceFront:
    """The points of a problem's reference front and where they come from.

    Attributes
    ----------
    points : numpy.ndarray
        The front's objective vectors, a read-only ``(n_points, n_obj)`` float array; copy it to change it.
    source : str
        The packaged fronts it was looked up in, ``"vamos"`` or ``"jmetal"`` (see
        :data:`REFERENCE_FRONT_SOURCES`).
    file : pathlib.Path
        The CSV file read, named as it is packaged on every filesystem (``ZDT1.csv`` for ZDT1). Its name
        can be another problem's when two problems share a front, such as ``dtlz2.4d.csv`` for DTLZ3 and
        DTLZ4 with four objectives.

    **Development after 1.5.3:** new.
    """

    points: NDArray[np.float64]
    source: str
    file: Path


def reference_front(name: str, n_obj: int | None = None, *, source: str = "vamos") -> ReferenceFront | None:
    """The reference front of the registered problem ``name`` with ``n_obj`` objectives, or ``None`` without one.

    The front is the file ``<name>.<n_obj>d.csv`` or, failing that, ``<name>.csv``, of the packaged fronts
    of ``source``, and never a file with another number of objectives. Without ``n_obj``, the problem's
    default number of objectives is used. ``source="vamos"`` (the default) searches VAMOS's samples;
    ``"jmetal"`` searches jMetal's files, which VAMOS packages for ZDT1-4, ZDT6 and DTLZ1-7 with two and
    three objectives. A problem without a front of that source and number of objectives gives ``None``:
    the other source is never used in its place. A front is a finite sample of the true front; the
    problem reference's section on reference fronts gives the origin of each file.

    The lookup also reads the directory that ``VAMOS_REFERENCE_FRONTS_DIR`` names, before the packaged
    fronts, and the fronts that ``vamos zoo fetch-fronts`` downloads, after them; ``file`` tells which
    file was read.

    Parameters
    ----------
    name : str
        A registered problem name, as :func:`vamos.available_problem_names` lists them.
    n_obj : int, optional
        The number of objectives.
    source : str, default ``"vamos"``
        One of :data:`REFERENCE_FRONT_SOURCES`.

    Raises
    ------
    InvalidProblemError
        If ``name`` is not a registered problem (also a ``KeyError``).
    ConfigurationError
        If ``n_obj`` is not a positive integer or ``source`` is unknown.

    **Development after 1.5.3:** new.
    """
    specs = get_problem_specs()
    if name not in specs:
        raise InvalidProblemError(name, sorted(specs))
    if n_obj is not None and (isinstance(n_obj, bool) or not isinstance(n_obj, Integral) or int(n_obj) < 1):
        raise ConfigurationError(f"n_obj must be a positive integer or None; got {n_obj!r}.")
    if source not in REFERENCE_FRONT_SOURCES:
        raise ConfigurationError(f"Reference front source must be one of {', '.join(map(repr, REFERENCE_FRONT_SOURCES))}; got {source!r}.")
    path = resolve_reference_front_path(name, None, None if n_obj is None else int(n_obj), source=source)
    if path is None:
        return None
    points = np.loadtxt(path, delimiter=",", ndmin=2, dtype=float)
    points.setflags(write=False)
    return ReferenceFront(points=points, source=source, file=Path(path))


__all__ = ["REFERENCE_FRONT_SOURCES", "ReferenceFront", "reference_front"]
