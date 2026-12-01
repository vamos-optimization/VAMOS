"""Files of weight and reference vectors: reading, options, content binding and run records.

MOEA/D's ``weight_vectors``, NSGA-III's ``reference_directions`` and RVEA's ``reference_vectors`` share
these helpers through :mod:`vamos.engine.algorithm.components.weight_vectors`.

VAMOS 1.5.0: new module.
"""

import dataclasses
import hashlib
import io
import os
import re
import warnings
from collections.abc import Mapping
from difflib import get_close_matches
from numbers import Integral
from typing import Any

import numpy as np

from vamos.engine.reference_directions import FloatArray, lattice_size
from vamos.foundation.exceptions import ConfigurationError

# How far a weight file may depart from the simplex through rounding: jMetal's files round each component, so
# their rows sum to 1 only within about 2e-6, and a few components that should be zero are about -5e-17.
_ROUNDING_TOLERANCE = 1e-5


def read_weight_vectors(path: str, n_obj: int) -> FloatArray:
    """Read the weight vectors of a file, one per line, with ``n_obj`` components each.

    The components are separated by whitespace or by commas: jMetal's weight files use spaces, except
    ``W4D_165.dat``, and NSGA-III's reference-direction files have been comma-separated. Every component
    must be non-negative and every row must sum to 1, both within the rounding of jMetal's files (1e-5);
    a negative component within that rounding reads as 0. The rows are returned as they are, not
    renormalized. A path that is not a file raises :class:`~vamos.exceptions.ConfigurationError`.

    **VAMOS 1.5.0:** commas and whitespace in every file, and the rounding tolerance of 1e-5
    (1e-6 before, without the negative rounding).

    **Development after 1.5.3:** a file that repeats vectors is still read as it is, with a
    ``RuntimeWarning`` that gives how many of its rows repeat an earlier one and how many are distinct
    (see :func:`repeated_vectors`): jMetal's ``W8D_156.dat`` repeats 8 of its 156 vectors.
    """
    if not os.path.isfile(path):
        raise ConfigurationError(
            f"Weight vector file '{path}' does not exist or is not a file.",
            suggestion="Pass the path of an existing file, one weight vector per line.",
        )
    return warn_repeated_vectors(_validated_weights(_load_weights(path), n_obj), f"Weight vector file '{path}'")


def repeated_vectors(vectors: FloatArray) -> int:
    """How many rows of ``vectors`` repeat an earlier row: every component within 1e-5 of it.

    Two rows are the same vector when they differ by no more than the rounding of a file, the tolerance
    within which :func:`read_weight_vectors` takes a row as a point of the simplex, as two directions of a
    two-layer lattice are the same when they are the same point of its grid
    (:func:`~vamos.engine.reference_directions.two_layer_shared`). The distinct vectors are the rows less
    the repeats. Development after 1.5.3: new.
    """
    ordered = vectors[np.argsort(vectors[:, 0], kind="stable")]
    # Only the earlier rows whose first component is within the tolerance can be repeated by a row.
    starts = np.searchsorted(ordered[:, 0], ordered[:, 0] - _ROUNDING_TOLERANCE, side="left")
    return sum(
        bool(np.any(np.all(np.abs(ordered[start:row] - ordered[row]) <= _ROUNDING_TOLERANCE, axis=1)))
        for row, start in enumerate(starts.tolist())
        if start < row
    )


def warn_repeated_vectors(vectors: FloatArray, origin: str) -> FloatArray:
    """``vectors``, unchanged, after a ``RuntimeWarning`` when some repeat an earlier one (:func:`repeated_vectors`).

    ``origin`` names them in the message, such as ``"Weight vector file 'W8D_156.dat'"``. Development after 1.5.3: new.
    """
    repeats = repeated_vectors(vectors)
    if repeats:
        count = int(vectors.shape[0])
        warnings.warn(
            f"{origin} repeats {repeats} of its {count} vectors, {count - repeats} distinct: a repeated vector adds no "
            "direction, as MOEA/D and PPS solve its subproblem twice and NSGA-III, RVEA and C-TAEA associate no solution "
            "with it. Remove the repeated rows, or choose other vectors, such as a two-layer lattice (divisions and "
            "inner_divisions).",
            RuntimeWarning,
            stacklevel=2,
        )
    return vectors


_VECTOR_SOURCE_KEYS = ("path", "divisions", "inner_divisions", "sha256", "method", "seed")
_DIGEST_PATTERN = r"sha256:[0-9a-f]{64}"

VECTOR_METHODS = ("riesz_energy",)
"""The methods that generate vectors of any number: :func:`~vamos.engine.reference_directions.riesz_energy`."""


def vector_source(value: object, *, field: str = "reference vectors", allow_method: bool = False) -> dict[str, int | str | None] | None:
    """The options of a weight- or reference-vector source, checked.

    MOEA/D's ``weight_vectors``, NSGA-III's ``reference_directions`` and RVEA's ``reference_vectors``
    take ``None``, a path, or a mapping with these keys:

    - ``path``: a file with one vector per line, or a directory with jMetal's ``W{n_obj}D_{pop_size}.dat``
      files;
    - ``divisions``: the complete Das-Dennis lattice of that many divisions;
    - ``inner_divisions``: with ``divisions``, Deb and Jain's two-layer lattice (see
      :func:`~vamos.engine.reference_directions.two_layer_lattice`). It needs ``divisions`` and excludes ``path``;
    - ``sha256``: with ``path``, the digest of the vectors the file must hold (:func:`vector_digest`). A run
      records it, with the file that ``path`` names, so that replay runs the same vectors
      (:func:`bind_vector_file`).

    A path becomes ``{"path": path, "divisions": None}``. A mapping keeps the keys it has, so a configuration
    serializes as before, except ``inner_divisions=None``, which is left out. An unknown key, a path that is
    not a string, a count that is not a positive integer, or ``inner_divisions`` without ``divisions`` or with
    ``path`` raises :class:`~vamos.exceptions.ConfigurationError`.

    VAMOS 1.5.3: with ``allow_method``, the field of an algorithm that generates vectors also
    takes ``method``, one of :data:`VECTOR_METHODS`, and its ``seed`` (a non-negative integer, 0 when left
    out). ``"riesz_energy"`` gives the Riesz s-energy set of one vector per individual
    (:func:`~vamos.engine.reference_directions.riesz_energy`); it excludes ``path``, ``divisions``,
    ``inner_divisions`` and ``sha256``. ``method=None`` and ``seed=None`` are left out, so a configuration
    without them serializes as before. Without ``allow_method``, ``method`` raises.

    VAMOS 1.5.0: new; VAMOS 1.4.0 ignored unknown keys.
    """
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        return {"path": os.fspath(value), "divisions": None}
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{field} must be a mapping with path, divisions and inner_divisions, or a path; got {value!r}.")
    unknown = [key for key in value if key not in _VECTOR_SOURCE_KEYS]
    if unknown:
        hints = "".join(
            f" Did you mean '{match[0]}'?" for key in unknown if (match := get_close_matches(str(key), _VECTOR_SOURCE_KEYS, n=1))
        )
        raise ConfigurationError(f"Unknown {field} key(s): {', '.join(map(repr, unknown))}.{hints}")
    source: dict[str, int | str | None] = dict(value)
    path = source.get("path")
    if path is not None:
        if not isinstance(path, (str, os.PathLike)):
            raise ConfigurationError(f"{field} path must be a string path or None; got {path!r}.")
        source["path"] = str(os.fspath(path))
    for key in ("divisions", "inner_divisions"):
        count = source.get(key)
        if count is not None and (isinstance(count, bool) or not isinstance(count, Integral) or int(count) < 1):
            raise ConfigurationError(f"{field} {key} must be a positive integer or None; got {count!r}.")
    digest = source.get("sha256")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch(_DIGEST_PATTERN, digest)):
        raise ConfigurationError(f"{field} sha256 must be 'sha256:' and 64 lower-case hexadecimal digits; got {digest!r}.")
    if digest is not None and source.get("path") is None:
        raise ConfigurationError(f"{field} sha256 is the digest of the vectors of a file: it needs path.")
    _check_method(source, field, allow_method)
    if source.get("inner_divisions") is None:
        source.pop("inner_divisions", None)
    elif source.get("divisions") is None:
        raise ConfigurationError(f"{field} inner_divisions needs divisions, the boundary layer of the two-layer lattice.")
    elif source.get("path") is not None:
        raise ConfigurationError(f"{field} takes a file or a lattice: inner_divisions excludes path.")
    return source


def _check_method(source: dict[str, int | str | None], field: str, allow_method: bool) -> None:
    """Check ``method`` and ``seed`` in place, leaving out those that are ``None``. VAMOS 1.5.3: new."""
    method, seed = source.pop("method", None), source.pop("seed", None)
    if method is None:
        if seed is not None:
            raise ConfigurationError(f"{field} seed is the seed of a method that generates the vectors: it needs method.")
        return
    if not allow_method:
        raise ConfigurationError(f"{field} takes no method: the vectors come from a path or a lattice.")
    if method not in VECTOR_METHODS:
        raise ConfigurationError(f"Unknown {field} method {method!r}; expected one of: {', '.join(map(repr, VECTOR_METHODS))}.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or int(seed) < 0):
        raise ConfigurationError(f"{field} seed must be a non-negative integer or None; got {seed!r}.")
    taken = [key for key in ("path", "divisions", "inner_divisions", "sha256") if source.get(key) is not None]
    if taken:
        raise ConfigurationError(f"{field} method {method!r} generates the vectors: it excludes {', '.join(taken)}.")
    source["method"] = str(method)
    if seed is not None:
        source["seed"] = int(seed)


def vector_digest(vectors: FloatArray) -> str:
    """The digest that binds a run to the vectors it read: ``sha256:`` and the SHA-256 of their shape and values.

    The values are the float64 vectors that :func:`read_weight_vectors` returns, so a file rewritten with
    other separators or number formats keeps its digest. VAMOS 1.5.0: new.
    """
    array = np.ascontiguousarray(vectors, dtype="<f8")
    rows, columns = array.shape
    return "sha256:" + hashlib.sha256(f"{rows}x{columns}:".encode("ascii") + array.tobytes()).hexdigest()


def _checked_digest(weights: FloatArray, file: str, sha256: str | None) -> FloatArray:
    if sha256 is not None and vector_digest(weights) != sha256:
        raise ConfigurationError(
            f"Weight vector file '{file}' no longer holds the vectors this configuration records ({sha256}).",
            suggestion="Restore the file that the run read, or remove sha256 from the configuration to run the file's current vectors.",
        )
    return weights


def bind_vector_file(source: object, n_obj: int, pop_size: int) -> object:
    """``source`` with its ``path`` resolved to the file that a run reads and the ``sha256`` of its vectors.

    A directory becomes its ``W{n_obj}D_{pop_size}.dat``. A source without a path, one that already has a
    digest, or a path whose file does not exist (MOEA/D then generates the lattice; NSGA-III and RVEA raise
    when the run starts) is returned unchanged. The resolved specification then records which file the run
    read and the digest of its vectors: verification rebuilds the record from them without the file, and
    replay refuses a file whose vectors have changed. VAMOS 1.5.0: new.
    """
    if not isinstance(source, Mapping) or not source.get("path") or source.get("sha256") is not None:
        return source
    path = str(source["path"])
    file = path if os.path.isfile(path) else os.path.join(path, f"W{n_obj}D_{pop_size}.dat")
    if not os.path.isfile(file):
        return source
    return {**source, "path": file, "sha256": vector_digest(read_weight_vectors(file, n_obj))}


VECTOR_SOURCE_FIELDS = ("weight_vectors", "reference_directions", "reference_vectors")
"""The configuration fields that name the vectors of MOEA/D, NSGA-III and RVEA."""


def bind_config_vector_files(config: Any, n_obj: int) -> Any:
    """A configuration dataclass with each vector file bound by :func:`bind_vector_file`.

    MOEA/D's ``weight_vectors`` with one or two objectives are uniform and read no file, so they stay as
    they are. VAMOS 1.5.0: new. VAMOS 1.5.3: a configuration whose class sets
    ``_uniform_two_objective_weights = False`` (C-TAEA's) reads its weight file with any number of objectives,
    so it is bound with two objectives too.

    Development after 1.5.3: the ``weight_vectors`` of the other configurations, MOEA/D's and PPS's, are also
    bound by :func:`bind_default_weights`, so that the resolved configuration of a population without a
    Das-Dennis lattice names the Riesz s-energy set that the run takes.
    """
    if not dataclasses.is_dataclass(config) or isinstance(config, type):
        return config
    pop_size = getattr(config, "pop_size", None)
    if not isinstance(pop_size, int) or isinstance(pop_size, bool):
        return config
    changes: dict[str, object] = {}
    uniform_with_two = getattr(config, "_uniform_two_objective_weights", True)
    for name in VECTOR_SOURCE_FIELDS:
        if not hasattr(config, name) or (name == "weight_vectors" and n_obj <= 2 and uniform_with_two):
            continue
        value = getattr(config, name)
        bound = bind_vector_file(value, n_obj, pop_size)
        if name == "weight_vectors" and uniform_with_two:
            bound = bind_default_weights(bound, n_obj, pop_size)
        if bound is not value:
            changes[name] = bound
    return dataclasses.replace(config, **changes) if changes else config


DEFAULT_VECTOR_METHOD = "riesz_energy"
"""The method of the vectors of a population without a Das-Dennis lattice: MOEA/D's and PPS's weights without
options and RVEA's default reference vectors, with :data:`DEFAULT_VECTOR_SEED`. Development after 1.5.3: new."""

DEFAULT_VECTOR_SEED = 0
"""The seed of :data:`DEFAULT_VECTOR_METHOD`, the same for every run seed. Development after 1.5.3: new."""


def names_vectors(source: object) -> bool:
    """Whether a vector source names its vectors: a path, ``divisions``, ``inner_divisions``, a ``method`` or a ``seed``.

    A ``seed`` alone names a method's vectors without the method, which :func:`vector_source` rejects: it
    counts so that the default never replaces it. Development after 1.5.3: new.
    """
    if isinstance(source, (str, os.PathLike)):
        return True
    keys = ("path", "divisions", "inner_divisions", "method", "seed")
    return isinstance(source, Mapping) and any(source.get(key) is not None for key in keys)


def has_lattice(n_obj: int, pop_size: int) -> bool:
    """Whether a complete Das-Dennis lattice for ``n_obj`` objectives has exactly ``pop_size`` vectors.

    Development after 1.5.3: new.
    """
    divisions = 1
    while (size := lattice_size(n_obj, divisions)) < pop_size:
        divisions += 1
    return size == pop_size


def bind_default_weights(source: object, n_obj: int, pop_size: int) -> object:
    """MOEA/D's or PPS's ``weight_vectors``, with the vectors of a run without weight options made explicit.

    With three or more objectives, weight vectors that name nothing (``None``, or a mapping without ``path``,
    ``divisions``, ``inner_divisions`` and ``method``) are the Das-Dennis lattice of ``pop_size`` vectors when there
    is one, and otherwise the Riesz s-energy set of seed 0. For such a population the source gains
    ``method="riesz_energy"`` and ``seed=0``: the resolved configuration of a run then states its vectors, as
    :func:`bind_vector_file` states the file a path names, and verification and replay take them from it
    instead of choosing them again. Any other source is returned unchanged. A population outside the range of
    the Riesz s-energy set, from ``n_obj`` to 5000 vectors, is bound too, and fails when the run starts.

    Development after 1.5.3: new; VAMOS 1.5.3 ran a packaged jMetal file, such as ``W3D_100.dat``, when it had
    one for the population, and failed otherwise.
    """
    if n_obj < 3 or names_vectors(source) or has_lattice(n_obj, pop_size):
        return source
    base = dict(source) if isinstance(source, Mapping) else {"path": None, "divisions": None}
    return {**base, "method": DEFAULT_VECTOR_METHOD, "seed": DEFAULT_VECTOR_SEED}


def existing_weight_file(path: str, n_obj: int, pop_size: int) -> str:
    """The weight file that ``path`` names: itself, or ``W{n_obj}D_{pop_size}.dat`` in the directory ``path``.

    A path that does not exist, or a directory without that file, raises
    :class:`~vamos.exceptions.ConfigurationError`. VAMOS 1.5.0: new.
    """
    if os.path.isfile(path):
        return path
    name = f"W{n_obj}D_{pop_size}.dat"
    if os.path.isdir(path):
        file = os.path.join(path, name)
        if os.path.isfile(file):
            return file
        raise ConfigurationError(
            f"Weight vector directory '{path}' has no {name} for {n_obj} objectives and pop_size={pop_size}.",
            suggestion="Add the file, name the file itself, or choose a population that the directory has a file for.",
        )
    raise ConfigurationError(
        f"Weight vector path '{path}' does not exist.",
        suggestion="Pass an existing file, one vector per line, or a directory with jMetal's W<objectives>D_<size>.dat files.",
    )


def _load_weights(path: str) -> FloatArray:
    """The rows of a weight file whose components are separated by whitespace or commas."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    arr = np.loadtxt(io.StringIO(text.replace(",", " ")), ndmin=2)
    return np.asarray(arr, dtype=float)


def describe_vector_file(path: str, *, vectors: int | None = None) -> dict[str, object]:
    """The record of NSGA-III's or RVEA's vectors from ``path``: ``{"source": "file", "file": name}``.

    ``name`` is the name of the file in ``path``, which :func:`bind_vector_file` resolves when the run starts,
    and ``vectors``, when given, the number of vectors. The record comes from the configuration alone:
    verification rebuilds it from a stored configuration without the file, which may be absent or on
    another machine. VAMOS 1.5.0: new.
    """
    record: dict[str, object] = {"source": "file", "file": os.path.basename(os.path.normpath(path))}
    if vectors is not None:
        record["vectors"] = vectors
    return record


def _validated_weights(weights: FloatArray, n_obj: int) -> FloatArray:
    """``weights`` with the negative rounding of a zero component set to 0, or ``ValueError`` off the simplex."""
    if weights.ndim != 2:
        raise ValueError("Weight matrix must be 2D.")
    if weights.shape[1] != n_obj:
        raise ValueError(f"Expected weight vectors with {n_obj} columns, got {weights.shape[1]}.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("Weight vectors must be finite.")
    if np.any(weights < -_ROUNDING_TOLERANCE):
        raise ValueError("Weight vectors must be non-negative.")
    if np.any(np.abs(weights.sum(axis=1) - 1.0) > _ROUNDING_TOLERANCE):
        raise ValueError("Each weight vector must sum to 1.")
    return np.asarray(np.maximum(weights, 0.0), dtype=float)
