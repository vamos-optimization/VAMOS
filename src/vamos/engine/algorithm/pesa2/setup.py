"""The settings, the variation and the initial state of a PESA-II run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import get_live_viz
from vamos.engine.algorithm.components.lifecycle import get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population
from vamos.engine.algorithm.components.termination import parse_termination
from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.algorithm.config.base import DEFAULT_POP_SIZE, normalize_constraint_mode
from vamos.engine.algorithm.config.pesa2 import (
    PESA2_DEFAULT_BISECTIONS,
    PESA2_DEFAULT_INTERNAL_POPULATION_SIZE,
    PESA2_MAX_BISECTIONS,
    PESA2Config,
)
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.variation.helpers import ensure_supported_operator_names, ensure_supported_repair_name
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.engine.variation.protocol import RepairConfigValue
from vamos.foundation.encoding import EncodingLike, normalize_encoding

from .archive import REFERENCE_KERNELS, incorporate
from .state import PESA2State

if TYPE_CHECKING:
    from vamos.engine.algorithm.components.termination import HVTracker
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend, VariationKernels
    from vamos.foundation.problem.types import ProblemProtocol


def _integer(raw: object, key: str, *, low: int, high: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw < low or (high is not None and raw > high):
        bound = f"in [{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"PESA-II's {key} must be an integer {bound}, got {raw!r}.")
    return int(raw)


def archive_capacity(config: Mapping[str, Any]) -> int:
    """The configuration's ``pop_size``, the size of PESA-II's archive: an integer >= 1, 100 by default."""
    raw = config.get("pop_size")
    return DEFAULT_POP_SIZE if raw is None else _integer(raw, "pop_size", low=1)


def internal_population_size_of(config: Mapping[str, Any]) -> int:
    """The configuration's ``internal_population_size``: an integer >= 1, 10 by default."""
    raw = config.get("internal_population_size")
    return PESA2_DEFAULT_INTERNAL_POPULATION_SIZE if raw is None else _integer(raw, "internal_population_size", low=1)


def bisections_of(config: Mapping[str, Any]) -> int:
    """The configuration's ``bisections`` of each objective's range: an integer in [1, 30], 5 by default."""
    raw = config.get("bisections")
    return PESA2_DEFAULT_BISECTIONS if raw is None else _integer(raw, "bisections", low=1, high=PESA2_MAX_BISECTIONS)


def build_pesa2_variation(
    config: Mapping[str, Any],
    encoding: EncodingLike,
    xl: Any,
    xu: Any,
    problem: ProblemProtocol,
    variation_kernels: VariationKernels | None = None,
) -> VariationPipeline:
    """The crossover and the mutation of a PESA-II configuration, and the repair of real variables (``clip`` by default).

    A configuration without operators takes ``PESA2Config.default()``'s for the encoding.
    """
    normalized = normalize_encoding(encoding)
    default = PESA2Config.default(n_var=int(problem.n_var), encoding=normalized)
    c_name, c_params = ensure_operator_tuple(config.get("crossover") or default.crossover, key="crossover")
    m_name, m_params = ensure_operator_tuple(config.get("mutation") or default.mutation, key="mutation")
    cross_name, mut_name = ensure_supported_operator_names(normalized, c_name, m_name)
    repair_cfg: RepairConfigValue = "auto"
    raw_repair = config.get("repair", "auto")
    if raw_repair is not None and raw_repair != "auto":
        repair_name, repair_params = ensure_operator_tuple(raw_repair, key="repair")
        repair_cfg = (ensure_supported_repair_name(normalized, repair_name), repair_params)
    return VariationPipeline(
        encoding=normalized,
        cross_method=cross_name,
        cross_params=dict(c_params),
        mut_method=mut_name,
        mut_params=dict(m_params),
        xl=xl,
        xu=xu,
        workspace=None,
        repair_cfg=repair_cfg,
        problem=problem,
        variation_kernels=variation_kernels,
    )


def initialize_pesa2_run(
    config: Mapping[str, Any],
    kernel: KernelBackend,
    problem: ProblemProtocol,
    termination: tuple[str, Any],
    seed: int,
    eval_strategy: EvaluationBackend | None = None,
    live_viz: LiveVisualization | None = None,
) -> tuple[PESA2State, LiveVisualization, EvaluationBackend, HVTracker]:
    """Evaluate the initial internal population and incorporate it into the empty archive (PESA's steps 1 and 2).

    Returns ``(state, live_cb, eval_strategy, hv_tracker)``. The initial internal population takes
    ``internal_population_size`` evaluations, or twice as many with the opposition-based
    initializer, so the budget must cover them.
    """
    pop_size = archive_capacity(config)
    internal_size = internal_population_size_of(config)
    bisections = bisections_of(config)
    max_eval, hv_config = parse_termination(termination, "PESA-II", pop_size=pop_size)
    if max_eval < internal_size:
        raise ValueError(
            "PESA-II requires max_evaluations >= internal_population_size because its initial internal population consumes "
            f"internal_population_size evaluations (max_evaluations={max_eval}, internal_population_size={internal_size})."
        )
    live_cb = get_live_viz(live_viz)
    strategy = get_eval_strategy(eval_strategy)
    hv_tracker = setup_hv_tracker(hv_config, kernel)

    rng = np.random.default_rng(seed)
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    xl, xu = resolve_bounds_array(problem, encoding)
    n_var, n_obj = int(problem.n_var), int(problem.n_obj)
    n_constraints = int(getattr(problem, "n_constraints", 0) or 0)
    constraint_mode = normalize_constraint_mode(config.get("constraint_mode", "feasibility"))
    # Build (and validate) the variation before any evaluation.
    variation = build_pesa2_variation(config, encoding, xl, xu, problem, kernel.variation_kernels())
    # The backend's compiled archive decisions, when it has them, are the reference's.
    compiled = kernel.pesa2_kernels()

    # Every evaluated batch, the candidates that an initializer does not keep included (the opposition-based one
    # evaluates twice the internal population), for the external archive.
    evaluated: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None]] = []

    def evaluate(rows: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        F_rows, G_rows = extract_evaluation_arrays(strategy.evaluate(rows, problem), constraint_mode, n_constraints, algorithm="PESA-II")
        evaluated.append((np.asarray(rows), F_rows, G_rows))
        return F_rows, G_rows

    X, F, G, n_eval = initialize_evaluated_population(
        internal_size,
        n_var,
        xl,
        xu,
        encoding,
        rng,
        problem,
        config.get("initializer"),
        evaluate=evaluate,
        max_evaluations=max_eval,
        algorithm="PESA-II",
    )
    F = np.asarray(F, dtype=np.float64).reshape(-1, n_obj)
    G = None if G is None else np.asarray(G, dtype=np.float64).reshape(F.shape[0], -1)

    ext_cfg = resolve_external_archive(dict(config), seed=seed)
    # The external archive receives every evaluated candidate, the initial ones first, those the initializer dropped too.
    seen_X = np.vstack([rows for rows, _, _ in evaluated])
    seen_F = np.vstack([np.asarray(values, dtype=np.float64).reshape(-1, n_obj) for _, values, _ in evaluated])
    seen_G = None
    if G is not None:
        seen_G = np.vstack(
            [np.asarray(values, dtype=np.float64).reshape(rows.shape[0], -1) for rows, _, values in evaluated if values is not None]
        )
    archive_X, archive_F, archive_manager = setup_archive(kernel, seen_X, seen_F, n_var, n_obj, seen_X.dtype, ext_cfg, seen_G)

    state = PESA2State(
        X=np.empty((0, n_var), dtype=X.dtype),
        F=np.empty((0, n_obj), dtype=np.float64),
        G=None if G is None else np.empty((0, G.shape[1]), dtype=np.float64),
        rng=rng,
        pop_size=pop_size,
        offspring_size=internal_size,
        constraint_mode=constraint_mode,
        n_eval=int(n_eval),
        max_evals=max_eval,
        archive_size=ext_cfg.capacity if ext_cfg else None,
        archive_X=archive_X,
        archive_F=archive_F,
        archive_manager=archive_manager,
        hv_tracker=hv_tracker,
        result_mode=str(config.get("result_mode") or "non_dominated"),
        live_callback_mode=str(config.get("live_callback_mode", "population")),
        V=np.empty(0, dtype=np.float64),
        internal_X=X.copy(),
        internal_F=F.copy(),
        internal_G=None if G is None else G.copy(),
        bisections=bisections,
        variation=variation,
        kernels=REFERENCE_KERNELS if compiled is None else compiled,
    )
    incorporate(state, X, F, G)
    return state, live_cb, strategy, hv_tracker


def as_variation(variation: object) -> VariationPipeline:
    """The run's variation pipeline; ``RuntimeError`` before the run is initialized."""
    if variation is None:
        raise RuntimeError("PESA-II's variation is not initialized.")
    return cast(VariationPipeline, variation)


__all__ = [
    "archive_capacity",
    "as_variation",
    "bisections_of",
    "build_pesa2_variation",
    "initialize_pesa2_run",
    "internal_population_size_of",
]
