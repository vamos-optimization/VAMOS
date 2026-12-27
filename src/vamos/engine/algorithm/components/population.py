from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Integral
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.operators.impl.binary import random_binary_population
from vamos.engine.operators.impl.integer import random_integer_population
from vamos.engine.operators.impl.mixed import mixed_initialize
from vamos.engine.operators.impl.permutation import random_permutation_population, validate_permutation_population
from vamos.engine.operators.impl.real import (
    HaltonInitializer,
    LatinHypercubeInitializer,
    OppositionBasedInitializer,
    ScatterSearchInitializer,
    SobolInitializer,
)
from vamos.foundation.checks import check_options, did_you_mean
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError

DecisionArray: TypeAlias = NDArray[np.generic]
BoundsArray: TypeAlias = NDArray[np.float64] | NDArray[np.int_]
FloatArray: TypeAlias = NDArray[np.float64]
EvaluateFn: TypeAlias = Callable[[DecisionArray], tuple[FloatArray, FloatArray | None]]

# Initializers that sample real-valued decision vectors.
_REAL_INITIALIZERS = ("lhs", "scatter", "scatter_search", "sobol", "halton", "obl", "opposition")
# Initializers that evaluate candidates to choose the initial population.
_OPPOSITION_INITIALIZERS = ("obl", "opposition")
# The options of each initializer.
_INITIALIZER_OPTIONS: dict[str, tuple[str, ...]] = {
    "random": (),
    "lhs": (),
    "obl": (),
    "opposition": (),
    "scatter": ("base_size",),
    "scatter_search": ("base_size",),
    "sobol": ("scramble",),
    "halton": ("scramble",),
    "custom": ("fn",),
}


def check_initializer(initializer: object) -> str:
    """The name of a configured initializer: ``None`` (random), a callable (custom) or ``{"type": name, **options}``.

    Raises ``ConfigurationError`` for an unknown name, an option that the initializer does not take or an invalid value.
    """
    if initializer is None:
        return "random"
    if callable(initializer):
        return "custom"
    if not isinstance(initializer, Mapping):
        raise ConfigurationError(f"initializer must be a dictionary with its 'type' and options, or None; got {initializer!r}.")
    given = initializer.get("type", "random")
    name = str(given).strip().lower()
    if name not in _INITIALIZER_OPTIONS:
        names = tuple(_INITIALIZER_OPTIONS)
        raise ConfigurationError(f"Unknown initializer {given!r}; use one of {', '.join(names)}.{did_you_mean(name, names)}")
    options = {key: value for key, value in initializer.items() if key != "type"}
    check_options(f"{name} initializer", options, _INITIALIZER_OPTIONS[name])
    base_size = options.get("base_size", 1)
    if isinstance(base_size, bool) or not isinstance(base_size, Integral) or base_size < 1:
        raise ConfigurationError(f"{name} initializer option base_size must be a positive integer; got {base_size!r}.")
    if options.get("scramble", True) not in (True, False):
        raise ConfigurationError(f"{name} initializer option scramble must be True or False; got {options['scramble']!r}.")
    if name == "custom" and not callable(options.get("fn")):
        raise ConfigurationError("Custom initializer requires a callable 'fn'.")
    return name


def resolve_bounds(problem: Any, encoding: EncodingLike) -> tuple[BoundsArray, BoundsArray]:
    """Return the bounds as arrays of length ``n_var``: integers for integer encoding, floats otherwise."""
    normalized = normalize_encoding(encoding)
    bounds_dtype = int if normalized == "integer" else float
    xl = np.asarray(problem.xl, dtype=bounds_dtype)
    xu = np.asarray(problem.xu, dtype=bounds_dtype)
    n_var = problem.n_var
    if xl.ndim == 0:
        xl = np.full(n_var, xl, dtype=bounds_dtype)
    if xu.ndim == 0:
        xu = np.full(n_var, xu, dtype=bounds_dtype)
    xl = np.ascontiguousarray(xl, dtype=bounds_dtype)
    xu = np.ascontiguousarray(xu, dtype=bounds_dtype)
    return xl, xu


def initialize_population(
    pop_size: int,
    n_var: int,
    xl: DecisionArray,
    xu: DecisionArray,
    encoding: EncodingLike,
    rng: np.random.Generator,
    problem: Any | None = None,
    initializer: Any | None = None,
) -> DecisionArray:
    normalized = normalize_encoding(encoding)
    if pop_size <= 0:
        raise ValueError("pop_size must be positive.")

    def _validate_custom_population(raw: Any, *, label: str) -> DecisionArray:
        arr = np.asarray(raw)
        if arr.ndim != 2 or arr.shape != (pop_size, n_var):
            raise ValueError(f"{label} must return an array of shape ({pop_size}, {n_var}), got {arr.shape}.")
        if normalized == "permutation":
            return validate_permutation_population(arr, label=label)
        if normalized == "binary":
            arr_float = np.asarray(arr, dtype=float)
            if not np.isfinite(arr_float).all() or not np.all((arr_float == 0) | (arr_float == 1)):
                raise ValueError(f"{label} for binary encoding must contain only 0/1 values.")
            return arr_float.astype(np.int8, copy=False)
        if normalized == "integer":
            arr_float = np.asarray(arr, dtype=float)
            if not np.isfinite(arr_float).all() or not np.all(arr_float == np.floor(arr_float)):
                raise ValueError(f"{label} for integer encoding must contain integer-valued genes.")
            arr_int = arr_float.astype(int, copy=False)
            if np.any(arr_int < xl.astype(int)) or np.any(arr_int > xu.astype(int)):
                raise ValueError(f"{label} for integer encoding must respect variable bounds.")
            return arr_int
        if normalized == "mixed":
            return arr.copy()
        return np.asarray(arr, dtype=float)

    init_type = check_initializer(initializer)
    if init_type == "custom":
        custom_fn = initializer if callable(initializer) else cast(Any, initializer)["fn"]
        return _validate_custom_population(custom_fn(), label="custom initializer")
    if init_type != "random":
        _check_real_initializer(init_type, normalized)
        initializer = cast(dict[str, Any], initializer)
        if init_type == "lhs":
            return LatinHypercubeInitializer(pop_size, xl, xu, rng=rng)()
        if init_type in {"scatter", "scatter_search"}:
            # A reference set of 20 Latin-hypercube points (all of them for smaller
            # populations); the other rows are convex combinations of its points.
            base = int(initializer.get("base_size", min(20, pop_size)))
            return ScatterSearchInitializer(pop_size, xl, xu, base_size=base, rng=rng)()
        if init_type == "sobol":
            scramble = bool(initializer.get("scramble", True))
            return SobolInitializer(pop_size, xl, xu, rng=rng, scramble=scramble)()
        if init_type == "halton":
            scramble = bool(initializer.get("scramble", True))
            return HaltonInitializer(pop_size, xl, xu, rng=rng, scramble=scramble)()
        if init_type in {"obl", "opposition"}:
            if problem is None:
                raise ValueError("Opposition-based initializer requires a problem instance for fitness evaluation.")
            return OppositionBasedInitializer(pop_size, xl, xu, problem=problem, rng=rng)()
    if normalized == "permutation":
        return random_permutation_population(pop_size, n_var, rng)
    if normalized == "binary":
        return random_binary_population(pop_size, n_var, rng)
    if normalized == "integer":
        return random_integer_population(pop_size, n_var, xl.astype(int), xu.astype(int), rng)
    if normalized == "mixed":
        spec = getattr(problem, "mixed_spec", None)
        if spec is None:
            raise ValueError("Mixed-encoding problems must define 'mixed_spec'.")
        return mixed_initialize(pop_size, n_var, spec, rng)
    return rng.uniform(np.asarray(xl, dtype=np.float64), np.asarray(xu, dtype=np.float64), size=(pop_size, n_var))


def _check_real_initializer(init_type: str, encoding: str) -> None:
    if init_type in _REAL_INITIALIZERS and encoding != "real":
        raise ValueError(
            f"Initializer '{init_type}' samples real values and supports only real encoding, not {encoding} encoding. "
            "Use 'random' or a custom initializer."
        )


def _opposition_initializer(initializer: Any | None) -> bool:
    return check_initializer(initializer) in _OPPOSITION_INITIALIZERS


def initialize_evaluated_population(
    pop_size: int,
    n_var: int,
    xl: DecisionArray,
    xu: DecisionArray,
    encoding: EncodingLike,
    rng: np.random.Generator,
    problem: Any | None,
    initializer: Any | None,
    *,
    evaluate: EvaluateFn,
    max_evaluations: int | None,
    algorithm: str,
) -> tuple[DecisionArray, FloatArray, FloatArray | None, int]:
    """Build and evaluate an algorithm's initial population.

    ``evaluate`` is the algorithm's own evaluation, which returns the objective
    values and the constraint values it uses (``None`` without constraint
    handling). Returns ``(X, F, G, n_eval)``, where ``n_eval`` is every
    evaluation the initialization took.

    The opposition-based initializer evaluates ``2 * pop_size`` candidates with
    ``evaluate`` and keeps ``pop_size`` of them, feasible ones first, with their
    values: the chosen rows are not evaluated again, and all the candidates count
    against ``max_evaluations``, which must cover them. Every other initializer
    samples ``pop_size`` decision vectors, which are evaluated once.
    """
    if _opposition_initializer(initializer):
        normalized = normalize_encoding(encoding)
        _check_real_initializer("obl", normalized)
        if problem is None:
            raise ValueError("Opposition-based initializer requires a problem instance for fitness evaluation.")
        if pop_size <= 0:
            raise ValueError("pop_size must be positive.")
        obl = OppositionBasedInitializer(pop_size, xl, xu, problem=problem, rng=rng)
        if max_evaluations is not None and max_evaluations < obl.n_candidates:
            raise ValueError(
                f"{algorithm} with the opposition-based initializer requires max_evaluations >= 2 * pop_size, because it "
                f"evaluates every random candidate and its opposite (max_evaluations={max_evaluations}, pop_size={pop_size})."
            )
        candidates = obl.candidates()
        F, G = evaluate(candidates)
        keep = obl.select(F, G)
        return candidates[keep], F[keep], None if G is None else G[keep], obl.n_candidates
    X = initialize_population(pop_size, n_var, xl, xu, encoding, rng, problem, initializer=initializer)
    F, G = evaluate(X)
    return X, F, G, int(X.shape[0])


def evaluate_population(problem: Any, X: DecisionArray) -> NDArray[np.float64]:
    out = {"F": np.empty((X.shape[0], problem.n_obj))}
    problem.evaluate(X, out)
    return out["F"]


__all__ = ["resolve_bounds", "initialize_population", "initialize_evaluated_population", "evaluate_population"]
