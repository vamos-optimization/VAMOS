# algorithm/moead/setup.py
"""
Setup and initialization helpers for MOEA/D.

This module contains functions for parsing configuration, initializing populations,
weight vectors, neighborhoods, and other setup tasks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import get_live_viz, setup_genealogy
from vamos.engine.algorithm.components.lifecycle import get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population
from vamos.engine.algorithm.components.termination import parse_termination, validate_initial_budget
from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.algorithm.components.weight_vectors import load_or_generate_weight_vectors, vector_method
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.moead.update_criteria import (
    SubproblemUpdateCriterion,
    make_subproblem_update_criterion,
    normalize_subproblem_update_criterion,
)
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.operators.impl.flags import bind_numba_variation
from vamos.engine.operators.policies.moead import build_variation_operators, check_de_neighbourhood
from vamos.foundation.checkpoint import restore_rng
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.eval.population import evaluate_population_with_constraints
from vamos.foundation.exceptions import ConfigurationError

from .aggregation import ZERO_WEIGHT_EPS, resolve_aggregation
from .helpers import build_aggregator, compute_neighbors
from .nadir import start_nadir
from .state import MOEADState
from .subproblems import checkpoint_subproblem_order, new_subproblem_order, normalize_subproblem_order

if TYPE_CHECKING:
    from vamos.engine.algorithm.components.termination import HVTracker
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol
from vamos.engine.hooks.live_viz import LiveVisualization
from vamos.foundation.observer import RunContext


def _run_criterion(
    value: object,
    constraint_mode: str,
    max_eval: int,
    pop_size: int,
    checkpoint: Mapping[str, Any] | None,
) -> SubproblemUpdateCriterion | None:
    """A run's subproblem update criterion, None for feasibility_rules, with the state of its checkpoint."""
    criterion = normalize_subproblem_update_criterion(value)
    if criterion is not None and criterion[0] != "feasibility_rules" and constraint_mode == "none":
        raise ValueError(f"subproblem_update_criterion {criterion[0]!r} needs constraint_mode 'feasibility'.")
    run_criterion = make_subproblem_update_criterion(criterion, max_eval, pop_size)
    extra = checkpoint.get("extra") if checkpoint is not None else None
    state = extra.get("subproblem_update_criterion") if isinstance(extra, Mapping) else None
    if run_criterion is not None and isinstance(state, Mapping):
        run_criterion.restore(state)
    return run_criterion


def initialize_moead_run(
    cfg: dict[str, Any],
    kernel: KernelBackend,
    problem: ProblemProtocol,
    termination: tuple[str, Any],
    seed: int,
    eval_strategy: EvaluationBackend | None = None,
    live_viz: LiveVisualization | None = None,
    checkpoint: Mapping[str, Any] | None = None,
) -> tuple[MOEADState, Any, Any, int, HVTracker]:
    """Initialize MOEA/D state and run-level helpers."""
    max_eval, hv_config = parse_termination(termination, "MOEA/D", pop_size=int(cfg["pop_size"]))

    eval_strategy = get_eval_strategy(eval_strategy)
    live_cb = get_live_viz(live_viz)
    rng = np.random.default_rng(seed)

    pop_size = int(cfg["pop_size"])
    if pop_size < 2:
        raise ValueError("MOEA/D requires pop_size >= 2.")
    validate_initial_budget(max_eval, pop_size, "MOEA/D")

    constraint_mode = normalize_constraint_mode(cfg.get("constraint_mode", "feasibility"))
    order_name = cfg.get("subproblem_order")
    cyclic = order_name is not None and normalize_subproblem_order(order_name) == "cyclic"
    agg_method, agg_params = cfg.get("aggregation", ("pbi", {"theta": 5.0}))
    aggregation = resolve_aggregation(agg_method, agg_params)
    subproblem_update = _run_criterion(cfg.get("subproblem_update_criterion"), constraint_mode, max_eval, pop_size, checkpoint)
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    xl, xu = resolve_bounds_array(problem, encoding)
    n_var = problem.n_var
    n_obj = problem.n_obj

    # Build (and validate) variation operators before any evaluation.
    crossover_fn, mutation_fn = build_variation_operators(
        cfg,
        encoding,
        n_var,
        xl,
        xu,
        rng,
        mixed_spec=getattr(problem, "mixed_spec", None),
        variation_kernels=kernel.variation_kernels(),
    )
    neighbor_size, random_parents = _neighbourhood_size(cfg, pop_size, crossover_fn)
    numba_variation = cfg.get("use_numba_variation")
    # Only binary, integer and permutation operators have Numba variation kernels; binding the choice to
    # this run's operators keeps it from the runs that follow, and real operators stay unwrapped so the
    # compiled one-offspring step still recognizes them.
    if numba_variation is not None and encoding != "real":
        crossover_fn = bind_numba_variation(crossover_fn, bool(numba_variation))
        mutation_fn = bind_numba_variation(mutation_fn, bool(numba_variation))

    X: NDArray[np.generic]
    F: NDArray[np.generic]
    G: NDArray[np.generic] | None
    n_eval: int
    generation = 0
    subproblem_order: NDArray[np.generic]
    subproblem_cursor = 0
    live_generation = 0
    live_evals: int
    ideal_override: NDArray[np.generic] | None = None
    checkpoint_archive_X: NDArray[np.generic] | None = None
    checkpoint_archive_F: NDArray[np.generic] | None = None
    checkpoint_archive_G: NDArray[np.generic] | None = None
    checkpoint_nadir: tuple[Any, Any] = (None, None)

    if checkpoint is not None:
        # A checkpoint that cannot be restored is an error: silently starting over would
        # present a fresh run as a continuation.
        try:
            # MOEA/D replaces neighbours in place, so the run works in copies: the checkpoint shares its
            # arrays with the result of the run that saved it.
            X = np.array(checkpoint["X"])
            if X.ndim != 2 or X.shape != (pop_size, n_var):
                raise ValueError(f"Checkpoint X has shape {X.shape}; expected ({pop_size}, {n_var}).")
            # The population's F and G follow the rules of an evaluation handed to tell():
            # a constrained problem needs G, so its infeasible rows cannot come back as feasible.
            F, G = extract_evaluation_arrays(
                {"F": checkpoint["F"], "G": checkpoint.get("G")},
                constraint_mode,
                int(getattr(problem, "n_constraints", 0) or 0),
                algorithm="MOEA/D checkpoint",
                n_rows=pop_size,
                n_obj=n_obj,
            )
            F, G = F.copy(), None if G is None else G.copy()

            n_eval = int(checkpoint.get("n_eval", X.shape[0]))
            if n_eval < X.shape[0]:
                n_eval = X.shape[0]

            rng_state = checkpoint.get("rng_state")
            if rng_state is not None:
                restore_rng(rng, cast(dict[str, Any], rng_state))

            generation = int(checkpoint.get("generation", 0))
            extra = checkpoint.get("extra", {})
            # An extra that is not a mapping restores nothing: the run draws a new subproblem order.
            extra = extra if isinstance(extra, Mapping) else {}
            subproblem_order, subproblem_cursor, ideal_override = _subproblem_progress(extra, pop_size, n_obj, rng, cyclic)
            live_generation, live_evals = _live_progress(extra, n_eval, pop_size)
            checkpoint_nadir = (extra.get("nadir_front"), extra.get("nadir_front_cv"))

            archive_x_raw = checkpoint.get("archive_X")
            archive_f_raw = checkpoint.get("archive_F")
            if archive_x_raw is not None and archive_f_raw is not None:
                checkpoint_archive_X = np.asarray(archive_x_raw)
                checkpoint_archive_F = np.asarray(archive_f_raw)
                archive_g_raw = checkpoint.get("archive_G")
                checkpoint_archive_G = np.asarray(archive_g_raw) if archive_g_raw is not None else None
        except Exception as exc:
            raise ConfigurationError(
                f"Cannot resume MOEA/D from the checkpoint: {exc}",
                suggestion="Pass a checkpoint saved by a MOEA/D run with the same pop_size, or omit checkpoint.",
            ) from exc
        # max_evaluations is the total budget of the resumed run, the checkpoint's evaluations included.
        if n_eval > max_eval:
            raise ConfigurationError(
                f"Cannot resume MOEA/D from the checkpoint: it has already used {n_eval} evaluations, more than "
                f"max_evaluations={max_eval}. max_evaluations is the total budget, the checkpoint's evaluations included.",
                suggestion=f"Pass max_evaluations of at least {n_eval}: the run then adds max_evaluations - {n_eval} evaluations.",
            )
    else:
        X, F, G, n_eval = initialize_population(
            encoding,
            pop_size,
            n_var,
            xl,
            xu,
            rng,
            problem,
            constraint_mode,
            initializer=cfg.get("initializer"),
            max_evaluations=max_eval,
        )
        subproblem_order = new_subproblem_order(rng, pop_size, cyclic)
        subproblem_cursor = 0
        live_evals = n_eval

    cv = compute_violation(G) if constraint_mode != "none" and G is not None else None

    weights, weights_safe, weights_unit = _weights(cfg, pop_size, n_obj)
    neighbors = compute_neighbors(weights, neighbor_size)
    aggregator = build_aggregator(agg_method, agg_params)

    ext_cfg = resolve_external_archive(cfg, seed=seed)
    archive_X, archive_F, archive_manager = setup_archive(kernel, X, F, n_var, n_obj, X.dtype, ext_cfg, G)

    hv_tracker = setup_hv_tracker(hv_config, kernel)

    track_genealogy = bool(cfg.get("track_genealogy", False))
    genealogy_tracker, ids = setup_genealogy(pop_size, F, track_genealogy, "moead")

    ctx = RunContext(
        problem=problem,
        algorithm=None,
        config=cfg,
        algorithm_name="moead",
        engine_name=str(kernel.name),
    )
    live_cb.on_start(ctx)

    batch_size = int(cfg.get("batch_size", 1))
    if batch_size <= 0:
        raise ValueError("MOEA/D batch_size must be positive.")
    if batch_size > pop_size:
        batch_size = pop_size

    state = MOEADState(
        X=X,
        F=F,
        G=G,
        rng=rng,
        pop_size=pop_size,
        offspring_size=batch_size,
        constraint_mode=constraint_mode,
        subproblem_update=subproblem_update,
        n_eval=n_eval,
        max_evals=max_eval,
        weights=weights,
        weights_safe=weights_safe,
        weights_unit=weights_unit,
        neighbors=neighbors,
        ideal=ideal_override if ideal_override is not None else F.min(axis=0),
        aggregator=aggregator,
        aggregation_id=aggregation.method_id,
        aggregation_theta=aggregation.theta,
        aggregation_rho=aggregation.rho,
        aggregation_normalize=aggregation.normalize,
        aggregation_epsilon=aggregation.epsilon,
        neighbor_size=neighbor_size,
        delta=float(cfg.get("delta", 0.9)),
        replace_limit=max(1, int(cfg.get("replace_limit", 2))),
        batch_size=batch_size,
        subproblem_order=subproblem_order,
        subproblem_cursor=subproblem_cursor,
        subproblem_cyclic=cyclic,
        de_random_parents=random_parents,
        live_generation=live_generation,
        live_evals=live_evals,
        cv=cv,
        crossover_fn=crossover_fn,
        mutation_fn=mutation_fn,
        xl=xl,
        xu=xu,
        archive_size=ext_cfg.capacity if ext_cfg else None,
        archive_X=archive_X,
        archive_F=archive_F,
        archive_manager=archive_manager,
        hv_tracker=hv_tracker,
        track_genealogy=track_genealogy,
        genealogy_tracker=genealogy_tracker,
        ids=ids,
        result_mode=cfg.get("result_mode", "non_dominated"),
    )

    state.generation = generation
    if aggregation.needs_nadir:
        try:
            start_nadir(state, *checkpoint_nadir)
        except ValueError as exc:
            raise ConfigurationError(f"Cannot resume MOEA/D from the checkpoint: {exc}") from exc

    if checkpoint_archive_X is not None and checkpoint_archive_F is not None and ext_cfg:
        if state.archive_manager is not None:
            if checkpoint_archive_G is None and state.G is not None and checkpoint_archive_F.shape[0]:
                raise ConfigurationError(
                    "Cannot resume MOEA/D from the checkpoint: its archive has no constraint values (archive_G).",
                    suggestion="Resume from a checkpoint saved by this version, or omit checkpoint.",
                )
            try:
                state.archive_X, state.archive_F = state.archive_manager.update(
                    checkpoint_archive_X, checkpoint_archive_F, checkpoint_archive_G if state.G is not None else None
                )
            except ValueError as exc:
                raise ConfigurationError(f"Cannot restore the MOEA/D archive from the checkpoint: {exc}") from exc
        else:
            state.archive_X, state.archive_F = checkpoint_archive_X, checkpoint_archive_F

    return state, live_cb, eval_strategy, max_eval, hv_tracker


def _neighbourhood_size(cfg: Mapping[str, Any], pop_size: int, crossover_fn: object) -> tuple[int, int]:
    """The neighbourhood size of the run and the random parents of its DE scheme and base, which must fit in it."""
    neighbor_size = max(2, min(cfg.get("neighbor_size", min(20, pop_size)), pop_size))
    scheme = str(getattr(crossover_fn, "scheme", "rand_1_bin"))
    base = str(getattr(crossover_fn, "base", "current"))
    return neighbor_size, check_de_neighbourhood(scheme, base, neighbor_size)


def _weights(cfg: Mapping[str, Any], pop_size: int, n_obj: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The weight vectors, with a zero weight replaced by ``ZERO_WEIGHT_EPS``, and the unit weight vectors."""
    weight_cfg = cfg.get("weight_vectors", {}) or {}
    weights = load_or_generate_weight_vectors(
        pop_size,
        n_obj,
        path=weight_cfg.get("path"),
        divisions=weight_cfg.get("divisions"),
        mode="jmetalpy",
        inner_divisions=weight_cfg.get("inner_divisions"),
        sha256=weight_cfg.get("sha256"),
        **vector_method(weight_cfg),
    )
    weights_safe = np.where(weights == 0, ZERO_WEIGHT_EPS, weights)
    weight_norms = np.linalg.norm(weights, axis=1)
    weight_norms = np.where(weight_norms > 0, weight_norms, 1.0)
    return weights, weights_safe, weights / weight_norms[:, None]


def _subproblem_progress(
    extra: Mapping[str, Any], pop_size: int, n_obj: int, rng: np.random.Generator, cyclic: bool
) -> tuple[NDArray[np.generic], int, NDArray[np.generic] | None]:
    """The subproblem order, its cursor and the ideal point of a checkpoint's ``extra``."""
    subproblem_order = checkpoint_subproblem_order(extra.get("subproblem_order"), pop_size, cyclic, rng)
    subproblem_cursor = int(extra.get("subproblem_cursor", 0))
    # A cursor equal to pop_size means the order is used up: the next step draws a new one.
    if subproblem_cursor < 0 or subproblem_cursor > pop_size:
        raise ValueError(f"Checkpoint subproblem_cursor={subproblem_cursor} is outside [0, {pop_size}].")
    ideal_override: NDArray[np.generic] | None = None
    ideal_raw = extra.get("ideal")
    if ideal_raw is not None:
        ideal_override = np.asarray(ideal_raw, dtype=float)
        if ideal_override.ndim != 1 or ideal_override.shape[0] != n_obj:
            raise ValueError(f"Checkpoint ideal point has shape {ideal_override.shape}; expected ({n_obj},).")
    return subproblem_order, subproblem_cursor, ideal_override


def _live_progress(extra: Mapping[str, Any], n_eval: int, pop_size: int) -> tuple[int, int]:
    """The live callback's generation and where it ended, from a checkpoint's ``extra``.

    A checkpoint without them counts generations from an initial population of ``pop_size`` evaluations.
    """
    if "live_generation" not in extra and "live_evals" not in extra:
        completed = (n_eval - pop_size) // pop_size
        return completed, pop_size * (completed + 1)
    live_generation = int(extra["live_generation"])
    live_evals = int(extra["live_evals"])
    if live_generation < 0:
        raise ValueError(f"Checkpoint live_generation={live_generation} is negative.")
    # The count is up to date: fewer than pop_size evaluations lie past the end of the last generation.
    if not 0 <= n_eval - live_evals < pop_size:
        raise ValueError(f"Checkpoint live_evals={live_evals} is not within {pop_size} evaluations below n_eval={n_eval}.")
    return live_generation, live_evals


def initialize_population(
    encoding: EncodingLike,
    pop_size: int,
    n_var: int,
    xl: NDArray[np.generic],
    xu: NDArray[np.generic],
    rng: np.random.Generator,
    problem: ProblemProtocol,
    constraint_mode: str,
    initializer: Any | None = None,
    max_evaluations: int | None = None,
) -> tuple[NDArray[np.generic], NDArray[np.generic], NDArray[np.generic] | None, int]:
    """Initialize and evaluate the population based on encoding.

    Parameters
    ----------
    encoding : str
        Problem encoding: "binary", "integer", "permutation", or "real".
    pop_size : int
        Population size.
    n_var : int
        Number of decision variables.
    xl : NDArray[np.generic]
        Lower bounds.
    xu : NDArray[np.generic]
        Upper bounds.
    rng : np.random.Generator
        Random number generator.
    problem : ProblemProtocol
        The optimization problem.
    constraint_mode : str
        Constraint handling mode.
    initializer : Any | None
        Optional initializer configuration.
    max_evaluations : int | None
        Evaluation budget of the run; the opposition-based initializer needs ``2 * pop_size``.

    Returns
    -------
    tuple[NDArray[np.generic], NDArray[np.generic], NDArray[np.generic] | None, int]
        (X, F, G, n_eval): the population arrays and every evaluation the initialization took.
    """

    def evaluate(X: NDArray[np.generic]) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        F, G = evaluate_population_with_constraints(problem, X)
        return F, None if constraint_mode == "none" else G

    return initialize_evaluated_population(
        pop_size,
        n_var,
        xl,
        xu,
        encoding,
        rng,
        problem,
        initializer,
        evaluate=evaluate,
        max_evaluations=max_evaluations,
        algorithm="MOEA/D",
    )


__all__ = [
    "initialize_moead_run",
    "initialize_population",
]
