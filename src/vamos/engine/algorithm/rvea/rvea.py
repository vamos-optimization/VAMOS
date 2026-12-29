"""
RVEA: Reference Vector-guided Evolutionary Algorithm.

Reference:
    Cheng, R., Jin, Y., Olhofer, M., & Sendhoff, B. (2016).
    A Reference Vector Guided Evolutionary Algorithm for Many-objective Optimization.
    IEEE TEVC.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from vamos.engine.algorithm.components.constraint_handling import PAIRWISE_TECHNIQUES, run_progress, run_technique
from vamos.engine.algorithm.components.evaluation import combine_constraints, extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import get_live_viz, live_should_stop, send_live_generation
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population, resolve_bounds
from vamos.engine.algorithm.components.state import record_archive_rows
from vamos.engine.algorithm.components.termination import (
    capped_offspring_size,
    hv_target_reached,
    parse_termination,
    validate_initial_budget,
)
from vamos.engine.algorithm.components.weight_vectors import load_or_generate_weight_vectors, vector_method, vector_source
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.rvea import normalize_rvea_variant
from vamos.engine.archive.factory import resolve_external_archive, setup_archive
from vamos.engine.config.variation import (
    ensure_operator_tuple,
    resolve_default_variation_config,
)
from vamos.engine.hooks.live_viz import LiveVisualization
from vamos.engine.variation.helpers import (
    apply_mutation_prob_factor,
    ensure_supported_operator_names,
    ensure_supported_repair_name,
)
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.engine.variation.protocol import RepairConfigValue
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.eval.backends import EvaluationBackend, SerialEvalBackend
from vamos.foundation.kernel import default_kernel
from vamos.foundation.kernel.backend import KernelBackend, VariationKernels
from vamos.foundation.observer import RunContext
from vamos.foundation.problem.types import ProblemProtocol

from .state import RVEAState, build_rvea_result
from .survival import constraint_aware_apd_survival as _constraint_aware_apd_survival


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def _generate_reference_vectors(n_obj: int, n_partitions: int = 12) -> np.ndarray[Any, Any]:
    """Generate uniformly distributed reference vectors using Das-Dennis."""
    from itertools import combinations

    def _das_dennis(n_partitions: int, n_obj: int) -> np.ndarray[Any, Any]:
        if n_obj == 1:
            return np.array([[1.0]])
        compositions: list[list[int]] = []
        for indices in combinations(range(n_partitions + n_obj - 1), n_obj - 1):
            prev = -1
            composition: list[int] = []
            for idx in indices:
                composition.append(idx - prev - 1)
                prev = idx
            composition.append(n_partitions + n_obj - 2 - prev)
            compositions.append(composition)
        vectors: np.ndarray[Any, Any] = np.asarray(compositions, dtype=float) / float(n_partitions)
        return vectors

    ref_dirs = _das_dennis(n_partitions, n_obj)
    return ref_dirs


def _reference_vectors(spec: object, pop_size: int, n_obj: int, n_partitions: int) -> np.ndarray[Any, Any]:
    """RVEA's reference vectors, one per individual: the lattice of ``n_partitions``, or those of ``reference_vectors``.

    VAMOS 1.5.0: ``reference_vectors`` names a file or directory, read as MOEA/D's and NSGA-III's
    files, or a two-layer lattice. Its ``divisions`` alone give the same lattice as ``n_partitions``.
    VAMOS 1.5.3: or the vectors of a ``method``, such as the Riesz s-energy set.
    """
    source = vector_source(spec, field="reference_vectors", allow_method=True) or {}
    path, divisions, inner = source.get("path"), source.get("divisions"), source.get("inner_divisions")
    if path is not None or inner is not None or source.get("method") is not None:
        return load_or_generate_weight_vectors(
            pop_size,
            n_obj,
            path=None if path is None else str(path),
            divisions=None if divisions is None else int(divisions),
            inner_divisions=None if inner is None else int(inner),
            mode="exact",
            sha256=None if source.get("sha256") is None else str(source.get("sha256")),
            **vector_method(source),
        )
    partitions = n_partitions if divisions is None else int(divisions)
    ref_dirs = _generate_reference_vectors(n_obj, partitions)
    if ref_dirs.shape[0] != pop_size:
        raise ValueError(
            f"RVEA requires pop_size == #ref_dirs for partitions={partitions} (pop_size={pop_size}, ref_dirs={ref_dirs.shape[0]})."
        )
    return ref_dirs


def _calc_V(ref_dirs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    norms = np.linalg.norm(ref_dirs, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return np.asarray(ref_dirs / norms, dtype=float)


def _calc_gamma(V: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    cosine = V @ V.T
    gamma = np.arccos((-np.sort(-1.0 * cosine, axis=1))[:, 1])
    gamma = np.maximum(gamma, 1e-64)
    return np.asarray(gamma, dtype=float)


def _build_variation(
    config: dict[str, Any],
    encoding: Any,
    xl: Any,
    xu: Any,
    problem: ProblemProtocol,
    variation_kernels: VariationKernels | None = None,
) -> VariationPipeline:
    explicit_overrides: dict[str, Any] = {}
    if "crossover" in config:
        explicit_overrides["crossover"] = config["crossover"]
    if "mutation" in config:
        explicit_overrides["mutation"] = config["mutation"]
    if "repair" in config and config["repair"] != "auto":
        explicit_overrides["repair"] = config["repair"]

    # The configuration already holds the resolved operators: they replace the encoding defaults whole.
    var_cfg = {**resolve_default_variation_config(encoding, None), **explicit_overrides}
    c_name, c_kwargs = ensure_operator_tuple(var_cfg.get("crossover", ("sbx", {})), key="crossover")
    m_name, m_kwargs = ensure_operator_tuple(var_cfg.get("mutation", ("polynomial", {})), key="mutation")
    m_kwargs = apply_mutation_prob_factor(m_kwargs, int(problem.n_var), config.get("mutation_prob_factor"))
    repair_cfg: RepairConfigValue = "auto"
    cross_name, mut_name = ensure_supported_operator_names(encoding, c_name, m_name)
    if "repair" in var_cfg:
        repair_name, repair_params = ensure_operator_tuple(var_cfg["repair"], key="repair")
        repair_cfg = (ensure_supported_repair_name(encoding, repair_name), repair_params)

    return VariationPipeline(
        encoding=encoding,
        cross_method=cross_name,
        mut_method=mut_name,
        cross_params=c_kwargs,
        mut_params=m_kwargs,
        xl=xl,
        xu=xu,
        workspace=None,
        repair_cfg=repair_cfg,
        problem=problem,
        variation_kernels=variation_kernels,
    )


class RVEA:
    """RVEA: Reference Vector-guided Evolutionary Algorithm.

    Implements angle-penalized distance (APD) survival and periodic
    reference-vector adaptation.

    Parameters
    ----------
    config : dict
        Algorithm configuration.
    kernel : KernelBackend, optional
        Backend for vectorized operations.

    Examples
    --------
    Batch mode:

    >>> algo = RVEA(config, kernel)
    >>> result = algo.run(problem, ("max_evaluations", 10000), seed=42)

    Ask/tell interface:

    >>> algo = RVEA(config, kernel)
    >>> algo.initialize(problem, ("max_evaluations", 10000), seed=42)
    >>> while not algo.should_terminate():
    ...     X = algo.ask()
    ...     F = evaluate(X)
    ...     algo.tell(F)
    >>> result = algo.result()
    """

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self.cfg = config
        self.kernel = kernel or default_kernel()
        self._st: RVEAState | None = None
        self._live_cb: LiveVisualization | None = None

    # -------------------------------------------------------------------------
    # Main run method (batch mode)
    # -------------------------------------------------------------------------

    def run(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> dict[str, Any]:
        """Run RVEA optimization."""
        self.initialize(problem, termination, seed, eval_strategy, live_viz)
        backend = eval_strategy or SerialEvalBackend()

        assert self._st is not None
        stop_requested = live_should_stop(self._live_cb) if self._live_cb is not None else False
        while not stop_requested and not self.should_terminate():
            X_off = self.ask()
            eval_result = backend.evaluate(X_off, problem)
            stop_requested = self.tell(eval_result)

        return self.result()

    # -------------------------------------------------------------------------
    # Ask/Tell Interface
    # -------------------------------------------------------------------------

    def initialize(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> None:
        """Initialize algorithm state for ask/tell loop.

        Parameters
        ----------
        problem : ProblemProtocol
            Problem to optimize.
        termination : tuple
            Termination criterion, e.g., ``("max_evaluations", 10000)``.
        seed : int
            Random seed for reproducibility.
        eval_strategy : EvaluationBackend, optional
            Evaluation backend for the initial population.
        live_viz : LiveVisualization, optional
            Live visualization callback.
        """
        rng = np.random.default_rng(seed)
        backend = eval_strategy or SerialEvalBackend()
        live_cb = get_live_viz(live_viz)

        pop_size = int(self.cfg.get("pop_size", 100))
        n_obj = int(problem.n_obj)
        n_partitions = int(self.cfg.get("n_partitions", 12))
        alpha = float(self.cfg.get("alpha", 2.0))
        adapt_freq = self.cfg.get("adapt_freq", 0.1)
        constraint_mode = normalize_constraint_mode(self.cfg.get("constraint_mode", "feasibility"))
        constraint_handling = run_technique(self.cfg.get("constraint_handling"), constraint_mode, techniques=PAIRWISE_TECHNIQUES)
        n_constraints = int(getattr(problem, "n_constraints", 0) or 0)

        max_evals, hv_config = parse_termination(termination, "RVEA", pop_size)
        # The APD penalty grows with generation / max_gen; n_gen gives max_gen directly.
        if termination[0] == "n_gen":
            max_gen = max_evals // pop_size
        else:
            max_gen = max(1, int(math.ceil((max_evals - pop_size) / pop_size)))

        ref_dirs = _reference_vectors(self.cfg.get("reference_vectors"), pop_size, n_obj, n_partitions)
        validate_initial_budget(max_evals, pop_size, "RVEA")
        V = _calc_V(ref_dirs)
        gamma = _calc_gamma(V)

        encoding = normalize_encoding(getattr(problem, "encoding", "real"))
        xl, xu = resolve_bounds(problem, encoding)
        X, F, G, n_eval = initialize_evaluated_population(
            pop_size,
            problem.n_var,
            xl,
            xu,
            encoding,
            rng,
            problem,
            self.cfg.get("initializer"),
            evaluate=lambda X: extract_evaluation_arrays(backend.evaluate(X, problem), constraint_mode, n_constraints, algorithm="RVEA"),
            max_evaluations=max_evals,
            algorithm="RVEA",
        )

        variation = _build_variation(self.cfg, encoding, xl, xu, problem, self.kernel.variation_kernels())
        ext_cfg = resolve_external_archive(self.cfg, seed=seed)
        archive_X, archive_F, archive_manager = setup_archive(
            self.kernel,
            X,
            F,
            problem.n_var,
            problem.n_obj,
            X.dtype,
            ext_cfg,
            G,
        )

        adapt_interval = None
        if adapt_freq is not None:
            adapt_interval = max(1, int(math.ceil(max_gen * float(adapt_freq))))

        result_mode = str(self.cfg.get("result_mode", "non_dominated")).strip().lower()
        if result_mode not in {"non_dominated", "population"}:
            raise ValueError("result_mode must be one of: non_dominated, population")

        self._live_cb = live_cb
        self._st = RVEAState(
            X=X,
            F=F,
            G=G,
            rng=rng,
            pop_size=pop_size,
            n_eval=n_eval,
            generation=1,
            max_evals=max_evals,
            max_gen=max_gen,
            variation=variation,
            constraint_mode=constraint_mode,
            constraint_handling=constraint_handling,
            archive_size=ext_cfg.capacity if ext_cfg is not None else None,
            archive_X=archive_X,
            archive_F=archive_F,
            archive_manager=archive_manager,
            ref_dirs=ref_dirs,
            V=V,
            gamma=gamma,
            ideal=np.full(n_obj, np.inf),
            nadir=None,
            alpha=alpha,
            adapt_interval=adapt_interval,
            n_obj=n_obj,
            variant=normalize_rvea_variant(self.cfg.get("variant", "pymoo")),
            result_mode=result_mode,
            live_callback_mode=str(self.cfg.get("live_callback_mode", "population")),
            hv_tracker=setup_hv_tracker(hv_config, self.kernel),
        )
        self._st.hv_reached = hv_target_reached(self._st)
        live_cb.on_start(
            RunContext(
                problem=problem,
                algorithm=self,
                config=self.cfg,
                algorithm_name="rvea",
                engine_name=str(self.kernel.name),
            )
        )
        # Generation 0 is the evaluated initial population, as in every algorithm.
        send_live_generation(live_cb, 0, self._st)

    def ask(self) -> np.ndarray[Any, Any]:
        """Generate offspring for external evaluation.

        Returns
        -------
        np.ndarray
            Offspring decision variables, shape ``(n_offspring, n_var)``.

        Raises
        ------
        RuntimeError
            If called before ``initialize()`` or previous offspring not consumed.
        """
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        if self._st.pending_offspring is not None:
            raise RuntimeError("Previous offspring not yet consumed by tell().")

        st = self._st
        assert st.variation is not None
        request_size = capped_offspring_size(st.n_eval, st.max_evals, st.pop_size, "RVEA")
        parent_count = int(np.ceil(request_size / st.variation.children_per_group) * st.variation.parents_per_group)
        # Parents are drawn without replacement, by random permutations of the population, as in pymoo.
        n_pop = len(st.X)
        parents_idx = np.concatenate([st.rng.permutation(n_pop) for _ in range(-(-parent_count // n_pop))])[:parent_count]
        X_off = st.variation.produce_offspring(st.X[parents_idx], st.rng)
        if X_off.shape[0] > request_size:
            X_off = X_off[:request_size]
        st.pending_offspring = X_off
        return np.asarray(X_off).copy()

    def tell(self, eval_result: Any, problem: ProblemProtocol | None = None) -> bool:
        """Receive evaluated offspring and update population.

        Parameters
        ----------
        eval_result : Any
            Objective values as ``np.ndarray``, or an object/dict with ``F`` and
            optional ``G`` constraint values.
        problem : ProblemProtocol | None
            Unused, kept for interface consistency.

        Returns
        -------
        bool
            ``True`` when the HV target of an ``("hv", ...)`` termination is
            reached or the live callback asks to stop.

        Raises
        ------
        RuntimeError
            If called before ``ask()``.
        """
        if self._st is None or self._st.pending_offspring is None:
            raise RuntimeError("No pending offspring. Call ask() first.")

        st = self._st
        X_off = st.pending_offspring
        assert X_off is not None
        active_n_constraints = st.G.shape[1] if st.G is not None and st.constraint_mode != "none" else 0
        F_off, G_off = extract_evaluation_arrays(
            eval_result,
            st.constraint_mode,
            active_n_constraints,
            algorithm="RVEA",
            n_rows=X_off.shape[0],
            n_obj=st.F.shape[1],
        )

        X_combined = np.vstack([st.X, X_off])
        F_combined = np.vstack([st.F, F_off])
        G_combined = combine_constraints(st.G, G_off, st.constraint_mode, algorithm="RVEA")

        survival_G = G_combined
        if st.constraint_handling is not None and G_combined is not None:
            # The survival judges feasibility and violation as the technique does, after the technique
            # adapts to the union at the evaluations before the offspring's, as in Evolver's RVEA.
            st.constraint_handling.update(self.kernel, F_combined, G_combined, run_progress(st.n_eval, st.max_evals))
            survival_G = st.constraint_handling.effective_violation(G_combined)[:, None]
        survivors, st.ideal, st.nadir = _constraint_aware_apd_survival(
            F_combined,
            survival_G,
            st.V,
            st.gamma,
            st.ideal,
            st.pop_size,
            st.generation,
            st.max_gen,
            st.alpha,
            st.constraint_mode,
            st.variant,
        )
        if survivors.size == 0:
            raise RuntimeError("RVEA selected no survivors from a non-empty population.")

        st.X = X_combined[survivors]
        st.F = F_combined[survivors]
        st.G = G_combined[survivors] if G_combined is not None else None
        st.n_eval += X_off.shape[0]
        if st.archive_manager is not None:
            record_archive_rows(st, X_off, F_off, G_off)

        # Periodic reference-vector adaptation
        if st.adapt_interval is not None and st.generation % st.adapt_interval == 0:
            # VAMOS 1.5.0: the "platemo" variant scales the vectors by the population's range,
            # as PlatEMO's ReferenceVectorAdaptation and jMetal; "pymoo" by the nadir minus the accumulated ideal.
            scale: np.ndarray[Any, Any] | None = None
            if st.variant == "platemo":
                scale = np.ptp(st.F, axis=0)
            elif st.nadir is not None:
                scale = st.nadir - st.ideal
            if scale is not None:
                st.V = _calc_V(_calc_V(st.ref_dirs) * np.maximum(scale, 1e-64))
                st.gamma = _calc_gamma(st.V)

        st.pending_offspring = None
        st.generation += 1
        st.hv_reached = st.hv_reached or hv_target_reached(st)
        stop_requested = False
        if self._live_cb is not None:
            # ``st.generation`` starts at 1 for the APD penalty; callbacks count completed generations.
            send_live_generation(self._live_cb, st.generation - 1, st)
            stop_requested = live_should_stop(self._live_cb)
        return stop_requested or st.hv_reached

    def should_terminate(self) -> bool:
        """Check if termination criterion is met."""
        if self._st is None:
            return True
        return self._st.n_eval >= self._st.max_evals or self._st.hv_reached

    def result(self) -> dict[str, Any]:
        """Get optimization result.

        Returns
        -------
        dict
            Result dictionary with ``X``, ``F``, ``evaluations``, ``generation``,
            ``population``, and optionally ``archive``.
        """
        if self._st is None:
            raise RuntimeError("Algorithm not initialized.")
        if self._live_cb is not None:
            self._live_cb.on_end(final_F=self._st.F)
        return build_rvea_result(self._st, kernel=self.kernel)

    @property
    def state(self) -> RVEAState | None:
        """Access current algorithm state."""
        return self._st
