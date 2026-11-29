"""The settings and the initial state of a GDE3 run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import get_live_viz
from vamos.engine.algorithm.components.lifecycle import get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population, resolve_bounds
from vamos.engine.algorithm.components.termination import parse_termination, validate_initial_budget
from vamos.engine.algorithm.config.base import DEFAULT_POP_SIZE, normalize_constraint_mode
from vamos.engine.algorithm.config.gde3 import GDE3_DEFAULT_CR, GDE3_DEFAULT_F, check_gde3_settings
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.variation.helpers import ensure_supported_repair_name
from vamos.foundation.encoding import normalize_encoding

from .dominance import constraint_violations
from .state import GDE3State
from .variation import GDE3Variation

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.engine.variation.protocol import RepairConfigValue
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol


def gde3_settings(config: Mapping[str, Any]) -> tuple[int, float, float]:
    """``(pop_size, cr, f)`` of a configuration: NP >= 4 (100 by default), CR in [0, 1] and F > 0 (0.5 and 0.5 by default)."""
    pop_size = config.get("pop_size", DEFAULT_POP_SIZE)
    cr = config.get("cr", GDE3_DEFAULT_CR)
    f = config.get("f", GDE3_DEFAULT_F)
    check_gde3_settings(pop_size, cr, f)
    return int(pop_size), float(cr), float(f)


def gde3_repair(config: Mapping[str, Any]) -> RepairConfigValue:
    """The configuration's repair of real variables: ``"auto"`` (clipping) or a ``(name, params)`` pair."""
    raw = config.get("repair", "auto")
    if raw is None or raw == "auto":
        return "auto"
    name, params = ensure_operator_tuple(raw, key="repair")
    return (ensure_supported_repair_name("real", name), dict(params))


def initialize_gde3_run(
    config: Mapping[str, Any],
    kernel: KernelBackend,
    problem: ProblemProtocol,
    termination: tuple[str, Any],
    seed: int,
    eval_strategy: EvaluationBackend | None = None,
    live_viz: LiveVisualization | None = None,
) -> tuple[GDE3State, LiveVisualization, EvaluationBackend]:
    """Evaluate the initial population of ``pop_size`` random vectors in the bounds (Eq. 3's initialization).

    The initial population takes ``pop_size`` evaluations, or ``2 * pop_size`` with the
    opposition-based initializer; the budget must cover them. Returns ``(state, live_cb, eval_strategy)``.
    """
    pop_size, cr, f = gde3_settings(config)
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    if encoding != "real":
        raise ValueError(f"GDE3's differential evolution needs real variables; the problem's encoding is {encoding!r}.")
    max_eval, hv_config = parse_termination(termination, "GDE3", pop_size=pop_size)
    validate_initial_budget(max_eval, pop_size, "GDE3")
    constraint_mode = normalize_constraint_mode(config.get("constraint_mode", "feasibility"))
    result_mode = str(config.get("result_mode") or "non_dominated").strip().lower()
    if result_mode not in {"non_dominated", "population"}:
        raise ValueError("result_mode must be one of: non_dominated, population")
    xl, xu = resolve_bounds(problem, encoding)
    # Build (and validate) the variation before any evaluation.
    variation = GDE3Variation(cr, f, xl, xu, gde3_repair(config))
    live_cb = get_live_viz(live_viz)
    strategy = get_eval_strategy(eval_strategy)
    n_constraints = int(getattr(problem, "n_constraints", 0) or 0)
    n_var, n_obj = int(problem.n_var), int(problem.n_obj)

    def evaluate(X: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
        return extract_evaluation_arrays(strategy.evaluate(X, problem), constraint_mode, n_constraints, algorithm="GDE3")

    rng = np.random.default_rng(seed)
    X, F, G, n_eval = initialize_evaluated_population(
        pop_size,
        n_var,
        xl,
        xu,
        encoding,
        rng,
        problem,
        config.get("initializer"),
        evaluate=evaluate,
        max_evaluations=max_eval,
        algorithm="GDE3",
    )
    X = np.asarray(X, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64).reshape(pop_size, n_obj)
    G = None if G is None else np.asarray(G, dtype=np.float64).reshape(pop_size, -1)

    ext_cfg = resolve_external_archive(dict(config), seed=seed)
    archive_X, archive_F, archive_manager = setup_archive(kernel, X, F, n_var, n_obj, X.dtype, ext_cfg, G)
    state = GDE3State(
        X=X,
        F=F,
        G=G,
        rng=rng,
        pop_size=pop_size,
        offspring_size=pop_size,
        constraint_mode=constraint_mode,
        n_eval=int(n_eval),
        max_evals=max_eval,
        archive_size=ext_cfg.capacity if ext_cfg is not None else None,
        archive_X=archive_X,
        archive_F=archive_F,
        archive_manager=archive_manager,
        hv_tracker=setup_hv_tracker(hv_config, kernel),
        result_mode=result_mode,
        live_callback_mode=str(config.get("live_callback_mode", "population")),
        C=constraint_violations(G, pop_size, constraint_mode),
        n_constraints=0 if G is None else int(G.shape[1]),
        variation=variation,
        selection_kernels=kernel.selection_kernels(),
    )
    return state, live_cb, strategy


__all__ = ["gde3_repair", "gde3_settings", "initialize_gde3_run"]
