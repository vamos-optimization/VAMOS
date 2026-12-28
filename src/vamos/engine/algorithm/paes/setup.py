"""The settings, the variation and the initial state of a PAES run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vamos.engine.algorithm.components.grid_archive import violations
from vamos.engine.algorithm.components.hooks import get_live_viz
from vamos.engine.algorithm.components.lifecycle import evaluate_batch, get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population
from vamos.engine.algorithm.components.termination import HVTracker, parse_termination
from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.algorithm.config.base import DEFAULT_POP_SIZE, normalize_constraint_mode
from vamos.engine.algorithm.config.paes import PAES_DEFAULT_BISECTIONS, PAES_MAX_BISECTIONS
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.config.variation import ensure_operator_tuple, resolve_default_variation_config
from vamos.engine.variation.helpers import ensure_supported_repair_name, validate_operator_support
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.engine.variation.protocol import MutationName, RepairConfigValue
from vamos.foundation.encoding import EncodingLike, normalize_encoding

from .acceptance import REFERENCE_KERNELS
from .mutation import build_paes_mutation
from .state import PAESState

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend, VariationKernels
    from vamos.foundation.problem.types import ProblemProtocol

#: The archive size of Knowles and Corne (1999), ``refpop``, and jMetal's default ``archiveSize``.
DEFAULT_ARCHIVE_SIZE = DEFAULT_POP_SIZE
DEFAULT_BISECTIONS = PAES_DEFAULT_BISECTIONS
MAX_BISECTIONS = PAES_MAX_BISECTIONS


def _integer(raw: object, key: str, *, low: int, high: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw < low or (high is not None and raw > high):
        bound = f"in [{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"PAES's {key} must be an integer {bound}, got {raw!r}.")
    return int(raw)


def archive_capacity(config: Mapping[str, Any]) -> int:
    """The configuration's ``pop_size``, the size of PAES's archive: an integer >= 1, 100 by default."""
    raw = config.get("pop_size")
    return DEFAULT_ARCHIVE_SIZE if raw is None else _integer(raw, "pop_size", low=1)


def bisections_of(config: Mapping[str, Any]) -> int:
    """The configuration's ``bisections`` of each objective's range: an integer in [1, 30], 5 by default."""
    raw = config.get("bisections")
    return DEFAULT_BISECTIONS if raw is None else _integer(raw, "bisections", low=1, high=MAX_BISECTIONS)


def default_mutation(encoding: EncodingLike) -> tuple[str, dict[str, Any]]:
    """PAES's default mutation for ``encoding``: the shared encoding table's, but a swap every time for permutations.

    PAES varies by mutation alone, so a permutation's mutation always swaps two positions instead of
    the table's one time in ten, which would spend most evaluations on copies of the current solution.
    """
    normalized = normalize_encoding(encoding)
    if normalized == "permutation":
        return ("swap", {"prob": 1.0})
    name, params = ensure_operator_tuple(resolve_default_variation_config(normalized, None)["mutation"], key="mutation")
    return name, dict(params)


def build_paes_variation(
    config: Mapping[str, Any],
    encoding: EncodingLike,
    xl: Any,
    xu: Any,
    problem: ProblemProtocol,
    variation_kernels: VariationKernels | None = None,
) -> VariationPipeline:
    """The mutation of a PAES configuration, and the repair of real variables (``clip`` by default).

    PAES has no recombination: each mutant is the mutation of a copy of the current solution.
    """
    normalized = normalize_encoding(encoding)
    mutation = config.get("mutation") or default_mutation(normalized)
    m_name, m_params = ensure_operator_tuple(mutation, key="mutation")
    if normalized == "permutation" and m_params.get("prob") is None:
        # As the default swap: PAES has no crossover to change the solutions that a mutation leaves as they are.
        m_params = {**m_params, "prob": 1.0}
    validate_operator_support(normalized, None, cast(MutationName, m_name))
    repair_cfg: RepairConfigValue = "auto"
    raw_repair = config.get("repair", "auto")
    if raw_repair is not None and raw_repair != "auto":
        repair_name, repair_params = ensure_operator_tuple(raw_repair, key="repair")
        repair_cfg = (ensure_supported_repair_name(normalized, repair_name), repair_params)
    return VariationPipeline(
        encoding=normalized,
        cross_method=None,
        cross_params={},
        mut_method=cast(MutationName, m_name),
        mut_params=dict(m_params),
        xl=xl,
        xu=xu,
        workspace=None,
        repair_cfg=repair_cfg,
        problem=problem,
        variation_kernels=variation_kernels,
    )


def initialize_paes_run(
    config: Mapping[str, Any],
    kernel: KernelBackend,
    problem: ProblemProtocol,
    termination: tuple[str, Any],
    seed: int,
    eval_strategy: EvaluationBackend | None = None,
    live_viz: LiveVisualization | None = None,
) -> tuple[PAESState, LiveVisualization, EvaluationBackend, int, HVTracker]:
    """Evaluate the initial solution, which starts the archive and is the current solution.

    Returns ``(state, live_cb, eval_strategy, max_eval, hv_tracker)``. The initial solution takes one
    evaluation, or two with the opposition-based initializer, which evaluates a random point and its
    opposite and keeps the better.
    """
    pop_size = archive_capacity(config)
    bisections = bisections_of(config)
    max_eval, hv_config = parse_termination(termination, "PAES", pop_size=pop_size)
    live_cb = get_live_viz(live_viz)
    strategy = get_eval_strategy(eval_strategy)
    hv_tracker = setup_hv_tracker(hv_config, kernel)

    rng = np.random.default_rng(seed)
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    xl, xu = resolve_bounds_array(problem, encoding)
    n_var, n_obj = int(problem.n_var), int(problem.n_obj)
    constraint_mode = normalize_constraint_mode(config.get("constraint_mode", "feasibility"))
    variation = build_paes_variation(config, encoding, xl, xu, problem, kernel.variation_kernels())
    # The backend's compiled step, when it has one, makes the same mutants and decisions as the reference.
    compiled = kernel.paes_kernels()

    X, F, G, n_eval = initialize_evaluated_population(
        1,
        n_var,
        xl,
        xu,
        encoding,
        rng,
        problem,
        config.get("initializer"),
        evaluate=lambda rows: evaluate_batch(problem, strategy, rows, constraint_mode),
        max_evaluations=max_eval,
        algorithm="PAES",
    )
    F = np.asarray(F, dtype=np.float64).reshape(1, n_obj)
    G = None if G is None else np.asarray(G, dtype=np.float64).reshape(1, -1)
    V = violations(G, 1, constraint_mode)

    ext_cfg = resolve_external_archive(dict(config), seed=seed)
    archive_X, archive_F, archive_manager = setup_archive(kernel, X, F, n_var, n_obj, X.dtype, ext_cfg, G)

    state = PAESState(
        X=X.copy(),
        F=F.copy(),
        G=None if G is None else G.copy(),
        rng=rng,
        pop_size=pop_size,
        offspring_size=1,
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
        V=V,
        current_X=X.copy(),
        current_F=F.copy(),
        current_G=None if G is None else G.copy(),
        current_V=float(V[0]),
        bisections=bisections,
        variation=variation,
        mutate=build_paes_mutation(variation, compiled),
        kernels=REFERENCE_KERNELS if compiled is None else compiled,
    )
    return state, live_cb, strategy, max_eval, hv_tracker


__all__ = [
    "DEFAULT_ARCHIVE_SIZE",
    "DEFAULT_BISECTIONS",
    "MAX_BISECTIONS",
    "archive_capacity",
    "bisections_of",
    "build_paes_variation",
    "default_mutation",
    "initialize_paes_run",
]
