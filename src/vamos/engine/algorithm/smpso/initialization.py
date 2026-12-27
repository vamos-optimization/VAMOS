"""SMPSO initialization and setup routines.

This module handles algorithm setup including:
- Population initialization
- Velocity initialization
- Leader archive setup
- Genealogy tracking setup
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vamos.engine.algorithm.components.archive import CrowdingDistanceArchive
from vamos.engine.algorithm.components.constraint_handling import PAIRWISE_TECHNIQUES, run_technique
from vamos.engine.algorithm.components.hooks import get_live_viz, setup_genealogy
from vamos.engine.algorithm.components.lifecycle import evaluate_batch, get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import (
    initialize_evaluated_population,
    resolve_bounds,
)
from vamos.engine.algorithm.components.termination import parse_termination, validate_initial_budget
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.operators.policies.smpso import (
    build_mutation_operator,
    build_repair_operator,
)
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError

from .state import SMPSOState

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol


__all__ = [
    "initialize_smpso_run",
]


def insert_leaders(
    leaders: Any,
    X: np.ndarray[Any, Any],
    F: np.ndarray[Any, Any],
    G: np.ndarray[Any, Any] | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Insert particles into the leaders archive one at a time, as jMetal's ``leaders.add``.

    Each insertion keeps the non-dominated points and, when the archive overflows,
    removes the most crowded one, so the result depends on the particle order as in
    jMetal. A batch update instead truncates the union once.
    """
    contents = cast(tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]], leaders.contents())
    # Without constraints, a particle that a leader dominates or equals leaves the archive
    # unchanged, as jMetal's ``add`` rejects it, so it is skipped without a full update. A
    # particle rejected by the leaders at the start of the batch stays rejected until a
    # capacity truncation removes a leader: until then every removed leader was dominated
    # by a newer one, which dominates the particle too.
    rejected = _covered_by(contents[1], F) if G is None else np.zeros(X.shape[0], dtype=bool)
    truncated = False
    for row in range(X.shape[0]):
        if rejected[row] and not truncated:
            continue
        leaders_F = contents[1]
        if G is None and truncated and bool(_covered_by(leaders_F, F[row : row + 1])[0]):
            continue
        expected = leaders_F.shape[0] + 1
        if G is None and leaders_F.shape[0]:
            expected -= int(np.count_nonzero(np.all(F[row] <= leaders_F, axis=1) & np.any(F[row] < leaders_F, axis=1)))
        rows = slice(row, row + 1)
        contents = cast(
            tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
            leaders.update(X[rows], F[rows], None if G is None else G[rows]),
        )
        truncated = truncated or contents[1].shape[0] < expected
    return contents


def _covered_by(leaders_F: np.ndarray[Any, Any], F: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Rows of ``F`` that a row of ``leaders_F`` dominates or equals."""
    if leaders_F.shape[0] == 0 or F.shape[0] == 0:
        return np.zeros(F.shape[0], dtype=bool)
    no_worse = np.all(leaders_F[None, :, :] <= F[:, None, :], axis=2)
    better_or_equal = np.any(leaders_F[None, :, :] < F[:, None, :], axis=2) | np.all(leaders_F[None, :, :] == F[:, None, :], axis=2)
    return np.asarray(np.any(no_worse & better_or_equal, axis=1), dtype=bool)


class _SMPSOArchiveFanout:
    """SMPSO's leaders archive, updated particle by particle, and an optional result archive.

    SMPSO's internal crowding archive drives leader selection and HV stopping.
    A user-configured external archive is result storage only: it receives each
    evaluated batch at once, while the internal leaders stay the manager's
    visible contents.
    """

    def __init__(self, leaders: Any, result_archive: Any | None) -> None:
        self._leaders = leaders
        self._result_archive = result_archive

    def update(
        self,
        X: np.ndarray[Any, Any],
        F: np.ndarray[Any, Any],
        G: np.ndarray[Any, Any] | None = None,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        if self._result_archive is not None:
            self._result_archive.update(X, F, G)
        return insert_leaders(self._leaders, X, F, G)

    def contents(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return cast(
            tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
            self._leaders.contents(),
        )

    def constraint_values(self) -> np.ndarray[Any, Any] | None:
        """Constraint values of the leaders, aligned with :meth:`contents`."""
        return cast("np.ndarray[Any, Any] | None", self._leaders.constraint_values())


def initialize_smpso_run(
    config: dict[str, Any],
    kernel: KernelBackend,
    problem: ProblemProtocol,
    termination: tuple[str, Any],
    seed: int,
    eval_strategy: EvaluationBackend | None = None,
    live_viz: LiveVisualization | None = None,
) -> tuple[SMPSOState, Any, Any, int, Any]:
    """Initialize SMPSO run and create state.

    Parameters
    ----------
    config : dict
        Algorithm configuration.
    kernel : KernelBackend
        Backend for vectorized operations.
    problem : ProblemProtocol
        Problem to optimize.
    termination : tuple
        Termination criterion.
    seed : int
        Random seed.
    eval_strategy : EvaluationBackend, optional
        Evaluation backend.
    live_viz : LiveVisualization, optional
        Visualization callback.

    Returns
    -------
    tuple
        (state, live_cb, eval_strategy, max_eval, hv_tracker)
    """
    max_eval, hv_config = parse_termination(termination, "SMPSO", pop_size=int(config.get("pop_size", 100)))
    eval_strategy = get_eval_strategy(eval_strategy)
    live_cb = get_live_viz(live_viz)
    rng = np.random.default_rng(seed)

    pop_size = int(config.get("pop_size", 100))
    validate_initial_budget(max_eval, pop_size, "SMPSO")
    archive_size = int(config.get("archive_size", pop_size))
    inertia = float(config.get("inertia", 0.1))
    c1 = float(config.get("c1", 1.5))
    c2 = float(config.get("c2", 1.5))
    vmax_fraction = config.get("vmax_fraction")
    if vmax_fraction is not None:
        vmax_fraction = float(vmax_fraction)

    c1_min = float(config.get("c1_min", c1))
    c1_max = float(config.get("c1_max", c1_min + 1.0))
    c2_min = float(config.get("c2_min", c2))
    c2_max = float(config.get("c2_max", c2_min + 1.0))
    r1_min = float(config.get("r1_min", 0.0))
    r1_max = float(config.get("r1_max", 1.0))
    r2_min = float(config.get("r2_min", 0.0))
    r2_max = float(config.get("r2_max", 1.0))
    min_weight = float(config.get("min_weight", inertia))
    max_weight = float(config.get("max_weight", min_weight))
    change_velocity1 = float(config.get("change_velocity1", -1.0))
    change_velocity2 = float(config.get("change_velocity2", -1.0))
    mutation_every = int(config.get("mutation_every", 6))

    result_mode = str(config.get("result_mode", "non_dominated") or "non_dominated").strip().lower()
    if result_mode not in {"non_dominated", "population"}:
        raise ValueError("result_mode must be one of: non_dominated, population")

    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    if encoding not in {"real", "mixed"}:
        raise ValueError(f"SMPSO does not support encoding '{encoding}'.")
    if encoding == "mixed" and np.size((getattr(problem, "mixed_spec", None) or {}).get("perm_idx", ())):
        raise ConfigurationError(
            "SMPSO does not support a mixed problem with a permutation segment (perm_idx): its particles move by adding "
            "a velocity, which does not keep a permutation.",
            suggestion="Use another algorithm for mixed problems, such as nsgaii, moead or spea2.",
        )

    n_var = int(problem.n_var)
    n_obj = int(problem.n_obj)
    # Real and mixed encodings have float bounds.
    xl, xu = (np.asarray(bound, dtype=np.float64) for bound in resolve_bounds(problem, encoding))

    span = xu - xl
    if vmax_fraction is None:
        delta_max = np.abs(span) / 2.0
    else:
        delta_max = np.abs(span) * vmax_fraction
    delta_min = -delta_max

    # Initialize population
    initializer_cfg = config.get("initializer")
    constraint_mode = normalize_constraint_mode(config.get("constraint_mode", "feasibility"))
    constraint_handling = run_technique(config.get("constraint_handling"), constraint_mode, techniques=PAIRWISE_TECHNIQUES)
    X, F, G, n_eval = initialize_evaluated_population(
        pop_size,
        n_var,
        xl,
        xu,
        encoding,
        rng,
        problem,
        initializer_cfg,
        evaluate=lambda X: evaluate_batch(problem, eval_strategy, X, constraint_mode),
        max_evaluations=max_eval,
        algorithm="SMPSO",
    )

    # Initialize velocity (jMetalPy starts at zero velocity)
    velocity = np.zeros_like(X, dtype=float)

    # Personal bests
    pbest_X = X.copy()
    pbest_F = F.copy()
    pbest_G = G.copy() if G is not None else None

    # Leader archive: this is part of SMPSO's runtime semantics and remains
    # independent from any external result archive.
    leader_archive = CrowdingDistanceArchive(archive_size, n_var, n_obj, X.dtype, selection_kernels=kernel.selection_kernels())
    archive_X, archive_F = insert_leaders(leader_archive, X, F, G)
    archive_crowding = None
    if archive_F is not None and archive_F.size:
        from vamos.engine.algorithm.components.subset_selection import _single_front_crowding

        archive_crowding = _single_front_crowding(archive_F)

    # Optional external archive: result storage only. It must not influence
    # leader tournaments, swarm dynamics, or HV termination.
    ext_cfg = resolve_external_archive(config, seed=seed)
    _, _, result_archive = setup_archive(
        kernel,
        X,
        F,
        n_var,
        n_obj,
        X.dtype,
        ext_cfg,
        G,
    )
    archive_manager = _SMPSOArchiveFanout(leader_archive, result_archive)

    # Genealogy tracking
    track_genealogy = bool(config.get("track_genealogy", False))
    genealogy_tracker, ids = setup_genealogy(pop_size, F, track_genealogy, "smpso")

    # Build operators
    mutation_op = build_mutation_operator(config, encoding, n_var, xl, xu, problem=problem, variation_kernels=kernel.variation_kernels())
    repair_op = build_repair_operator(config, encoding)

    # HV tracker
    hv_tracker = setup_hv_tracker(hv_config, kernel)

    # Create state
    state = SMPSOState(
        X=X,
        F=F,
        G=G,
        rng=rng,
        pop_size=pop_size,
        offspring_size=pop_size,
        constraint_mode=constraint_mode,
        constraint_handling=constraint_handling,
        n_eval=n_eval,
        max_evals=max_eval,
        # Archive (leaders)
        archive_size=archive_size,
        archive_X=archive_X,
        archive_F=archive_F,
        archive_manager=cast(Any, archive_manager),
        result_archive=result_archive,
        result_mode=result_mode,
        live_callback_mode=str(config.get("live_callback_mode", "population")),
        # Termination
        hv_tracker=hv_tracker,
        # PSO state
        velocity=velocity,
        pbest_X=pbest_X,
        pbest_F=pbest_F,
        pbest_G=pbest_G,
        inertia=inertia,
        c1=c1,
        c2=c2,
        c1_min=c1_min,
        c1_max=c1_max,
        c2_min=c2_min,
        c2_max=c2_max,
        r1_min=r1_min,
        r1_max=r1_max,
        r2_min=r2_min,
        r2_max=r2_max,
        min_weight=min_weight,
        max_weight=max_weight,
        change_velocity1=change_velocity1,
        change_velocity2=change_velocity2,
        mutation_every=mutation_every,
        vmax=delta_max,
        delta_max=delta_max,
        delta_min=delta_min,
        xl=xl,
        xu=xu,
        mutation_op=mutation_op,
        repair_op=repair_op,
        archive_crowding=archive_crowding,
        # Genealogy
        track_genealogy=track_genealogy,
        genealogy_tracker=genealogy_tracker,
        ids=ids,
    )

    return state, live_cb, eval_strategy, max_eval, hv_tracker
