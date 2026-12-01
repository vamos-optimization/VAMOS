import io
import os
import stat
import warnings
from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

from vamos.engine.algorithm.components.vector_files import (
    DEFAULT_VECTOR_METHOD,
    DEFAULT_VECTOR_SEED,
    VECTOR_METHODS,
    VECTOR_SOURCE_FIELDS,
    _checked_digest,
    bind_config_vector_files,
    bind_default_weights,
    bind_vector_file,
    describe_vector_file,
    existing_weight_file,
    has_lattice,
    names_vectors,
    read_weight_vectors,
    vector_digest,
    vector_source,
)
from vamos.engine.reference_directions import (
    RIESZ_ENERGY_MAX_POINTS,
    FloatArray,
    das_dennis,
    largest_lattice_divisions,
    lattice_size,
    riesz_energy,
    two_layer_lattice,
    two_layer_shared,
    two_layer_size,
)
from vamos.foundation.exceptions import ConfigurationError


def load_or_generate_weight_vectors(
    pop_size: int,
    n_obj: int,
    *,
    path: str | None = None,
    divisions: int | None = None,
    mode: str = "auto",
    inner_divisions: int | None = None,
    sha256: str | None = None,
    method: str | None = None,
    seed: int | None = None,
) -> FloatArray:
    """
    The weight (reference) vectors of MOEA/D, NSGA-III and RVEA: those of a file, or a simplex-lattice design.

    With ``sha256``, the vectors read from the file must have that digest (:func:`vector_digest`), or
    :class:`~vamos.exceptions.ConfigurationError` is raised before any evaluation: a run records the digest of
    the vectors it read, so that replay never runs other vectors from a file that has changed.

    ``path`` names a file, read by :func:`read_weight_vectors` with whitespace or commas between the
    components, or a directory with jMetal's ``W{n_obj}D_{pop_size}.dat`` files. ``divisions`` gives the
    complete Das-Dennis lattice and, with ``inner_divisions``, Deb and Jain's two-layer lattice
    (:func:`~vamos.engine.reference_directions.two_layer_lattice`). A lattice is never truncated.

    mode="auto" (NSGA-III): the file, which must exist and may hold any number of vectors (NSGA-III checks
    that ``pop_size`` covers them); without one, the lattice of ``divisions``, or the largest lattice with at
    most ``pop_size`` vectors, so the result can have fewer rows than ``pop_size``.

    mode="exact" (RVEA): one vector per individual. The file must exist and hold ``pop_size`` vectors, and
    a lattice must have exactly ``pop_size`` vectors.

    mode="jmetalpy" (MOEA/D and PPS): uniform weights of ``pop_size`` with two objectives; with more, the file
    of ``path`` (a directory without ``W{n_obj}D_{pop_size}.dat`` gets the lattice of exactly ``pop_size``
    vectors), the lattice of ``divisions``, or without either the lattice of exactly ``pop_size`` vectors.

    VAMOS 1.5.0: mode "exact", directories and ``inner_divisions`` in every mode, and a path
    that does not exist raises :class:`~vamos.exceptions.ConfigurationError` in every mode. Mode "auto"
    no longer generates a lattice for a missing file and saves it there, and MOEA/D no longer creates a
    missing directory; it still saves the lattice in an existing directory that lacks the file.

    VAMOS 1.5.3: ``method="riesz_energy"`` gives, in every mode and for any number of
    objectives from 2, the ``pop_size`` vectors of
    :func:`~vamos.engine.reference_directions.riesz_energy` for ``seed`` (0 when ``None``), one per
    individual; it excludes ``path``, ``divisions``, ``inner_divisions`` and ``sha256``.

    **Development after 1.5.3:** mode "jmetalpy" without ``path`` or ``divisions`` runs the Riesz s-energy set of
    seed 0 for a population that no lattice has (:func:`bind_default_weights`), where VAMOS 1.5.3 ran a packaged
    jMetal file; a ``method`` outside the set's range, ``n_obj`` to 5000 vectors, raises ``ConfigurationError``.
    """
    if mode not in ("auto", "exact", "jmetalpy"):
        raise ValueError(f"Unknown weight vector mode {mode!r}; expected 'auto', 'exact' or 'jmetalpy'.")
    if method is not None:
        options = {"path": path, "divisions": divisions, "inner_divisions": inner_divisions, "sha256": sha256}
        vector_source({**options, "method": method, "seed": seed}, field="weight vectors", allow_method=True)
        return _generated_vectors(pop_size, n_obj, 0 if seed is None else seed)
    if inner_divisions is not None:
        return _two_layer_weights(pop_size, n_obj, path, divisions, inner_divisions, exact=mode != "auto")
    if mode == "jmetalpy":
        return _load_or_generate_jmetalpy_weights(pop_size, n_obj, path, divisions, sha256)
    if path:
        file = existing_weight_file(path, n_obj, pop_size)
        weights = _checked_digest(read_weight_vectors(file, n_obj), file, sha256)
        if mode == "exact" and weights.shape[0] != pop_size:
            raise ValueError(f"Weight file '{file}' holds {weights.shape[0]} vectors, but pop_size={pop_size} needs one per individual.")
        return weights
    return _generate_weights(pop_size, n_obj, divisions, strict=mode == "exact")


def _two_layer_weights(
    pop_size: int, n_obj: int, path: str | None, divisions: int | None, inner_divisions: int, *, exact: bool
) -> FloatArray:
    """Deb and Jain's two-layer lattice; with ``exact``, it must have ``pop_size`` vectors."""
    if path:
        raise ConfigurationError("Weight vectors come from a file or a lattice: inner_divisions excludes path.")
    if divisions is None:
        raise ConfigurationError("inner_divisions needs divisions, the boundary layer of the two-layer lattice.")
    count = two_layer_size(n_obj, int(divisions), int(inner_divisions))
    if exact and count != pop_size:
        raise ValueError(
            f"The two-layer lattice of divisions={divisions} and inner_divisions={inner_divisions} has {count} vectors "
            f"for n_obj={n_obj}, but pop_size={pop_size} needs one per individual."
        )
    check_two_layers(n_obj, int(divisions), int(inner_divisions))
    return two_layer_lattice(n_obj, int(divisions), int(inner_divisions))


def check_two_layers(n_obj: int, divisions: int, inner_divisions: int) -> None:
    """Raise :class:`~vamos.exceptions.ConfigurationError` when the inside layer repeats boundary directions.

    A repeated vector is a niche that never gets an individual of its own, and RVEA's angle to its nearest
    other vector would be zero. VAMOS 1.5.0: new.
    """
    shared = two_layer_shared(n_obj, divisions, inner_divisions)
    if shared:
        raise ConfigurationError(
            f"The two-layer lattice of divisions={divisions} and inner_divisions={inner_divisions} repeats {shared} "
            f"direction(s) for n_obj={n_obj}: the inside layer must add directions that the boundary layer does not have.",
            suggestion="Choose other divisions or inner_divisions: with inner_divisions < n_obj and divisions < 2 n_obj "
            "the layers share none (8 objectives: divisions=3, inner_divisions=2).",
        )


def _load_or_generate_jmetalpy_weights(
    pop_size: int, n_obj: int, path: str | None, divisions: int | None, sha256: str | None = None
) -> FloatArray:
    if n_obj < 2:
        return np.ones((pop_size, 1), dtype=float)
    if n_obj == 2:
        if divisions is not None and lattice_size(n_obj, int(divisions)) != pop_size:
            raise ValueError(
                f"MOEA/D weight vectors for divisions={divisions} require pop_size={lattice_size(n_obj, int(divisions))}, got {pop_size}."
            )
        vals = np.linspace(0.0, 1.0, pop_size, dtype=float)
        return np.column_stack([vals, 1.0 - vals])

    if path and not os.path.exists(path):
        # VAMOS 1.5.0: a path that does not exist is an error; MOEA/D used to create it as a directory.
        existing_weight_file(path, n_obj, pop_size)
    weight_path = _resolve_jmetalpy_weight_path(path, n_obj, pop_size)
    if weight_path is None and divisions is None and not has_lattice(n_obj, pop_size):
        # Development after 1.5.3: no complete lattice has pop_size vectors, so the Riesz s-energy set of seed 0.
        return _generated_vectors(pop_size, n_obj, DEFAULT_VECTOR_SEED)
    if weight_path is not None and os.path.exists(weight_path):
        weights = _checked_digest(read_weight_vectors(weight_path, n_obj), weight_path, sha256)
        if weights.shape[0] != pop_size:
            raise ValueError(f"Expected {pop_size} weight vectors in '{weight_path}', got {weights.shape[0]}.")
        return weights

    if sha256 is not None:
        # The digest records the vectors of a file that a run read: generating the lattice instead would run others.
        raise ConfigurationError(
            f"Weight vector file '{weight_path}' that this configuration records ({sha256}) does not exist.",
            suggestion="Restore the file that the run read, or remove sha256 from the configuration.",
        )
    weights = _generate_weights(pop_size, n_obj, divisions=divisions, strict=True)
    if weight_path is not None:
        saved = False

        # Try to write, but fall back gracefully if path is read-only
        try:
            os.makedirs(os.path.dirname(weight_path), exist_ok=True)
            np.savetxt(weight_path, weights)
            saved = True
        except (PermissionError, OSError) as e:
            warnings.warn(
                f"Could not save generated weights to '{weight_path}': {e}. Continuing with in-memory weights.",
                RuntimeWarning,
                stacklevel=2,
            )

        if saved:
            warnings.warn(
                f"Weight vector file not found: {weight_path}. Generated and saved simplex-lattice weights; "
                "results may differ from jMetalPy reference weights.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"Weight vector file not found: {weight_path}. Generated simplex-lattice weights in memory; "
                "results may differ from jMetalPy reference weights.",
                RuntimeWarning,
                stacklevel=2,
            )
        return weights
    return weights


def _generated_vectors(pop_size: int, n_obj: int, seed: int) -> FloatArray:
    """The Riesz s-energy set of ``pop_size`` vectors, or ``ConfigurationError`` outside its range."""
    if not 2 <= n_obj <= pop_size <= RIESZ_ENERGY_MAX_POINTS:
        raise ConfigurationError(
            f"No weight vectors for pop_size={pop_size} and n_obj={n_obj}: the Riesz s-energy set places one vector per "
            f"individual, from n_obj to {RIESZ_ENERGY_MAX_POINTS} individuals with at least two objectives, and no "
            "Das-Dennis lattice has that size.",
            suggestion=f"Choose a population from {max(n_obj, 2)} to {RIESZ_ENERGY_MAX_POINTS}, or give the vectors with path or divisions.",
        )
    return riesz_energy(n_obj, pop_size, seed=seed)


def vector_method(source: Mapping[str, object] | None) -> dict[str, Any]:
    """The ``method`` and ``seed`` of a checked vector source, as options of :func:`load_or_generate_weight_vectors`.

    Empty for a source without a method. VAMOS 1.5.3: new. Development after 1.5.3: a ``seed`` without a
    ``method`` raises :class:`~vamos.exceptions.ConfigurationError`, as :func:`vector_source` does, instead
    of being dropped, so that a run never takes the default vectors in place of the ones it names.
    """
    if not source or source.get("method") is None:
        if source and source.get("seed") is not None:
            vector_source(dict(source), field="vectors", allow_method=True)
        return {}
    return {"method": source["method"], "seed": source.get("seed")}


def describe_generated_vectors(pop_size: int, n_obj: int, *, method: str, seed: int | None = None) -> dict[str, object]:
    """The record of the vectors that ``method`` generates: the method, its seed, the number and the digest of the vectors.

    ``{"source": "riesz_energy", "seed": 0, "vectors": 100, "sha256": ...}``, with the :func:`vector_digest` of the
    vectors the run starts from, so that a run records which set it ran. VAMOS 1.5.3: new.
    """
    vectors = load_or_generate_weight_vectors(pop_size, n_obj, method=method, seed=seed)
    return {"source": method, "seed": 0 if seed is None else int(seed), "vectors": pop_size, "sha256": vector_digest(vectors)}


def describe_weight_vectors(
    pop_size: int,
    n_obj: int,
    *,
    path: str | None = None,
    divisions: int | None = None,
    inner_divisions: int | None = None,
    sha256: str | None = None,
    method: str | None = None,
    seed: int | None = None,
) -> dict[str, object]:
    """Where MOEA/D's weight vectors for ``pop_size`` come from, as a run artifact records it.

    The same choice as ``load_or_generate_weight_vectors(..., mode="jmetalpy")``, without writing a
    file: ``uniform`` with one or two objectives, ``file`` (a file of ``path``, by its name),
    ``das_dennis`` with its ``divisions``, or the record of :func:`describe_generated_vectors`.
    ``vectors`` is the number of weight vectors, which is the population. A size without weights raises
    ``ValueError``, as loading them would.

    A run whose ``path`` lacks the file generates the lattice and saves it there, so a file that holds
    exactly that lattice is still ``das_dennis``: the description does not depend on whether an earlier
    run has written it.

    VAMOS 1.5.0: ``two_layer`` with its ``divisions`` and ``inner_divisions``. With ``sha256``,
    the digest that :func:`bind_vector_file` records with the file a run read, the description comes from
    the configuration alone, without the file: ``das_dennis`` when the digest is that of the lattice of
    ``pop_size`` vectors (a lattice that an earlier run saved), else ``file``.

    VAMOS 1.5.3: with ``method``, :func:`describe_generated_vectors`.

    Development after 1.5.3: without options, a population that no lattice has is the Riesz s-energy set of seed 0
    (:func:`bind_default_weights`), ``{"source": "riesz_energy", "seed": 0, ...}``; ``packaged_file``, the jMetal
    file that VAMOS 1.5.3 ran for such a population, is no longer a source.
    """
    if method is not None:
        return describe_generated_vectors(pop_size, n_obj, method=method, seed=seed)
    if inner_divisions is not None:
        if divisions is None:
            raise ValueError("inner_divisions needs divisions, the boundary layer of the two-layer lattice.")
        count = two_layer_size(n_obj, int(divisions), int(inner_divisions))
        if count != pop_size:
            raise ValueError(f"The two-layer lattice for n_obj={n_obj} has {count} vectors, not pop_size={pop_size}.")
        check_two_layers(n_obj, int(divisions), int(inner_divisions))
        return {"source": "two_layer", "divisions": int(divisions), "inner_divisions": int(inner_divisions), "vectors": pop_size}
    if n_obj <= 2:
        return {"source": "uniform", "vectors": pop_size}
    if path and sha256 is not None:
        exact = _exact_divisions(pop_size, n_obj)
        if exact is not None and (divisions is None or int(divisions) == exact) and vector_digest(das_dennis(n_obj, exact)) == sha256:
            return {"source": "das_dennis", "divisions": exact, "vectors": pop_size}
        return {"source": "file", "file": os.path.basename(path), "vectors": pop_size}
    weight_path = _resolve_jmetalpy_weight_path(path, n_obj, pop_size)
    if weight_path is None and divisions is None and not has_lattice(n_obj, pop_size):
        return describe_generated_vectors(pop_size, n_obj, method=DEFAULT_VECTOR_METHOD, seed=DEFAULT_VECTOR_SEED)
    if weight_path is not None and os.path.exists(weight_path) and not _holds_saved_lattice(weight_path, pop_size, n_obj, divisions):
        return {"source": "file", "file": os.path.basename(weight_path), "vectors": pop_size}
    if divisions is None:
        divisions = _choose_exact_divisions(pop_size, n_obj)
    elif lattice_size(n_obj, int(divisions)) != pop_size:
        raise ValueError(f"Das-Dennis simplex lattice for n_obj={n_obj}, divisions={divisions} does not have pop_size={pop_size} vectors.")
    return {"source": "das_dennis", "divisions": int(divisions), "vectors": pop_size}


def weighted_populations(n_obj: int, max_pop_size: int) -> tuple[int, ...]:
    """The populations, up to ``max_pop_size``, for which MOEA/D has weight vectors without options.

    Every population from 2 with one or two objectives (uniform weights). With more, every population in the
    range of the Riesz s-energy set, from ``n_obj`` to
    :data:`~vamos.engine.reference_directions.RIESZ_ENERGY_MAX_POINTS`, and beyond it the sizes of the
    complete Das-Dennis lattices. This is :func:`vamos.algorithms.moead_populations`. VAMOS 1.5.0: new.

    Development after 1.5.3: every population in the range of the Riesz s-energy set; VAMOS 1.5.3 listed the
    sizes of the lattices and of the packaged jMetal files ``W{n_obj}D_{size}.dat``.
    """
    if isinstance(n_obj, bool) or not isinstance(n_obj, Integral) or n_obj < 1:
        raise ConfigurationError(f"n_obj must be a positive integer; got {n_obj!r}.")
    if isinstance(max_pop_size, bool) or not isinstance(max_pop_size, Integral) or max_pop_size < 1:
        raise ConfigurationError(f"max_pop_size must be a positive integer; got {max_pop_size!r}.")
    if n_obj <= 2:
        return tuple(range(2, int(max_pop_size) + 1))
    sizes = set(range(int(n_obj), min(int(max_pop_size), RIESZ_ENERGY_MAX_POINTS) + 1))
    divisions = 1
    while (size := lattice_size(int(n_obj), divisions)) <= max_pop_size:
        sizes.add(size)
        divisions += 1
    return tuple(sorted(sizes))


def _holds_saved_lattice(path: str, pop_size: int, n_obj: int, divisions: int | None) -> bool:
    """Whether the weight file holds exactly the Das-Dennis lattice that a run saves there when the file is missing.

    Verification rebuilds the description from a stored configuration, so the path is untrusted: only a
    regular file no larger than the lattice's ``np.savetxt`` text is read, and a FIFO is never opened.
    """
    exact = _exact_divisions(pop_size, n_obj)
    if exact is None or (divisions is not None and int(divisions) != exact):
        return False
    limit = pop_size * (n_obj * 26 + 2)  # "%.18e" values of at most 25 characters, a separator, either line ending
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return False
        descriptor = os.open(path, flags)
        try:
            data = os.read(descriptor, limit + 1)
        finally:
            os.close(descriptor)
        weights = np.atleast_2d(np.loadtxt(io.BytesIO(data))) if len(data) <= limit else None
    except (OSError, ValueError):
        return False
    return bool(weights is not None and weights.shape == (pop_size, n_obj) and np.array_equal(weights, das_dennis(n_obj, exact)))


def largest_weighted_population(pop_size: int, n_obj: int) -> int:
    """Return the largest population, at most ``pop_size``, for which MOEA/D has weight vectors.

    MOEA/D needs one weight vector per individual. With one or two objectives every population
    has them. With more, its weights are the complete Das-Dennis lattice with exactly that many
    vectors or the Riesz s-energy set, which places from ``n_obj`` to
    :data:`~vamos.engine.reference_directions.RIESZ_ENERGY_MAX_POINTS` vectors, so ``pop_size`` itself up to
    that maximum, and above it the largest lattice that fits. A lattice is never truncated.

    Development after 1.5.3: every population from ``n_obj`` to the maximum has weights; VAMOS 1.5.3 gave way to
    the next smaller size with a lattice or a packaged jMetal file (136 for 150 with three objectives).
    """
    if n_obj <= 2:
        return pop_size
    if pop_size < n_obj:
        raise ValueError(f"The smallest Das-Dennis lattice for n_obj={n_obj} has {n_obj} vectors, more than pop_size={pop_size}.")
    if pop_size <= RIESZ_ENERGY_MAX_POINTS:
        return pop_size
    return max(RIESZ_ENERGY_MAX_POINTS, lattice_size(n_obj, largest_lattice_divisions(pop_size, n_obj)))


def _exact_divisions(pop_size: int, n_obj: int) -> int | None:
    try:
        return _choose_exact_divisions(pop_size, n_obj)
    except ValueError:
        return None


def _resolve_jmetalpy_weight_path(path: str | None, n_obj: int, pop_size: int) -> str | None:
    if path is None:
        return None
    if os.path.isfile(path):
        return path
    filename = f"W{n_obj}D_{pop_size}.dat"
    return os.path.join(path, filename)


def _generate_weights(pop_size: int, n_obj: int, divisions: int | None, *, strict: bool = False) -> FloatArray:
    if n_obj < 2:
        # Degenerate single-objective: return uniform weights.
        return np.ones((pop_size, 1), dtype=float)
    if divisions is None:
        divisions = _choose_exact_divisions(pop_size, n_obj) if strict else largest_lattice_divisions(pop_size, n_obj)
    elif strict:
        max_vectors = lattice_size(n_obj, divisions)
        if max_vectors != pop_size:
            raise ValueError(
                f"Das-Dennis simplex lattice for n_obj={n_obj}, divisions={divisions} has {max_vectors} vectors, "
                f"but pop_size={pop_size}. Choose pop_size={max_vectors} or compatible divisions."
            )
    return das_dennis(n_obj, divisions)


def _choose_exact_divisions(pop_size: int, n_obj: int) -> int:
    divisions = 1
    while True:
        count = lattice_size(n_obj, divisions)
        if count == pop_size:
            return divisions
        if count > pop_size:
            raise ValueError(
                f"No Das-Dennis simplex lattice has exactly pop_size={pop_size} vectors for n_obj={n_obj}. "
                "Choose a compatible pop_size or provide an explicit weight vector file."
            )
        divisions += 1


__all__ = [
    "DEFAULT_VECTOR_METHOD",
    "DEFAULT_VECTOR_SEED",
    "VECTOR_METHODS",
    "VECTOR_SOURCE_FIELDS",
    "bind_config_vector_files",
    "bind_default_weights",
    "bind_vector_file",
    "check_two_layers",
    "describe_generated_vectors",
    "describe_vector_file",
    "describe_weight_vectors",
    "existing_weight_file",
    "has_lattice",
    "largest_weighted_population",
    "load_or_generate_weight_vectors",
    "names_vectors",
    "read_weight_vectors",
    "vector_digest",
    "vector_method",
    "vector_source",
    "weighted_populations",
]
