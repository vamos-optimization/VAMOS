from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np

from vamos.engine.algorithm.variants import canonical_algorithm_name
from vamos.engine.tuning import (
    EvalContext,
    Instance,
    ModelBasedTuner,
    ParamSpace,
    RacingTuner,
    RandomSearchTuner,
    Scenario,
    TrialResult,
    TuningTask,
    config_from_assignment,
)
from vamos.engine.tuning.grammar.view import to_param_space
from vamos.engine.tuning.racing.eval_types import EvalFn
from vamos.engine.tuning.racing.warm_start import WarmStartEvaluator
from vamos.experiment.types import CheckpointPayload
from vamos.experiment.unified import optimize
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.registry import make_problem_selection

from . import _tune_scoring
from ._tune_spaces import BUILDERS
from ._tune_utils import build_aggregator, parse_csv_strings, parse_ref_point, parse_seed_spec, problems_label

MODEL_BACKENDS = ("optuna", "bohb_optuna", "smac3", "bohb", "irace")
NON_MODEL_BACKENDS = ("racing", "random")
ALL_BACKENDS = NON_MODEL_BACKENDS + MODEL_BACKENDS
# With three or more objectives they run the largest population, at most --pop-size, that has weight vectors.
WEIGHTED_POPULATIONS = ("moead", "pps", "rvea")
_ARCHIVE_TUNING_PARAMS = {"external_archive", "use_external_archive", "archive_unbounded", "archive_prune_policy"}
# The scoring contracts of persistent Optuna studies: the final population's HV, and SMPSO's leaders archive.
_OPTUNA_CLI_STUDY_CONTRACT = "__vamos_cli_final_population_hv"
_OPTUNA_CLI_LEADERS_CONTRACT = "__vamos_cli_leaders_hv"
# Development after 1.6.0: with one objective, the best feasible objective value.
_OPTUNA_CLI_OBJECTIVE_CONTRACT = "__vamos_cli_best_objective"
# The study name carries this many hexadecimal digits of the SHA-256 of the searched space, and of the evaluation protocol's.
_STUDY_HASH_DIGITS = 16
_LEADER_SCORED_ALGORITHMS = ("smpso",)


def supports_warm_start(name: str) -> bool:
    return canonical_algorithm_name(name) in {"nsgaii", "moead"}


def _without_archive_tuning_controls(param_space: ParamSpace) -> ParamSpace:
    """Remove archive controls from the maintained CLI tuning search space.

    The view of a grammar becomes the view of the grammar without them, so the search keeps the grammar.
    """
    if param_space.grammar is not None:
        grammar = param_space.grammar
        return to_param_space(grammar.without(_ARCHIVE_TUNING_PARAMS & set(grammar.names())))
    params = {name: spec for name, spec in param_space.params.items() if name not in _ARCHIVE_TUNING_PARAMS}
    conditions = [
        condition
        for condition in param_space.conditions
        if condition.param_name in params and not any(f"cfg['{name}']" in condition.expr for name in _ARCHIVE_TUNING_PARAMS)
    ]
    return ParamSpace(params=params, conditions=conditions)


def _preflight_constraint_support(args: Any) -> None:
    """Validate every selected CLI instance before any tuning backend starts."""
    problem_names = list(parse_csv_strings(getattr(args, "instances", ""))) or [str(args.problem)]
    for problem_name in problem_names:
        problem_kwargs: dict[str, Any] = {"n_var": int(args.n_var)}
        if hasattr(args, "n_obj"):
            problem_kwargs["n_obj"] = int(args.n_obj)
        try:
            problem = make_problem_selection(str(problem_name), **problem_kwargs).instantiate()
        except ValueError as exc:
            sizes = " ".join(f"--{name.replace('_', '-')} {value}" for name, value in problem_kwargs.items())
            raise ConfigurationError(
                f"Problem '{problem_name}' does not accept {sizes}: {exc}",
                suggestion="Set the sizes of this problem; vamos tune does not take the problem's own when they are not given.",
            ) from exc
        n_constraints = int(getattr(problem, "n_constraints", 0) or 0)
        _tune_scoring._ensure_constrained_tuning_supported(str(args.algorithm), n_constraints)


def _versioned_optuna_study_name(args: Any, task: TuningTask) -> str:
    """Namespace persistent Optuna studies by the CLI scoring contract, the searched space and the evaluation protocol.

    The suffix is the contract, the first digits of the space's SHA-256 (``space.identity``) and those of the
    protocol's (``_protocol_hash``), so a study holds only trials whose scores can be compared.
    """
    leaders = canonical_algorithm_name(str(getattr(args, "algorithm", ""))) in _LEADER_SCORED_ALGORITHMS
    grammar = task.param_space.grammar
    if grammar is None:
        raise ValueError("vamos tune names persistent Optuna studies after the grammar of a built-in space.")
    contract = _OPTUNA_CLI_LEADERS_CONTRACT if leaders else _OPTUNA_CLI_STUDY_CONTRACT
    if int(args.n_obj) == 1:
        contract = _OPTUNA_CLI_OBJECTIVE_CONTRACT
    return f"{_study_base_name(args)}{contract}_{grammar.identity.sha256[:_STUDY_HASH_DIGITS]}_{_protocol_hash(args, task)}"


def _study_base_name(args: Any) -> str:
    """The name of ``--optuna-study-name``, or one of the problems, the algorithm, the backend and the seed."""
    raw = str(getattr(args, "optuna_study_name", "") or "").strip()
    if not raw:
        problems = problems_label(parse_csv_strings(args.instances) or [str(args.problem)])
        raw = f"tune_{problems}_{args.algorithm}_{args.backend}_{int(args.seed)}"
        raw = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in raw)
    return raw


def _refuse_study_of_hypervolumes(args: Any) -> None:
    """With one objective, do not start again beside a stored study of the same name that VAMOS 1.x scored with hypervolumes."""
    if int(args.n_obj) != 1 or not bool(args.optuna_load_if_exists):
        return
    import optuna

    contracts = (_OPTUNA_CLI_STUDY_CONTRACT, _OPTUNA_CLI_LEADERS_CONTRACT)
    earlier = tuple(f"{_study_base_name(args)}{contract}_" for contract in contracts)
    stored = [name for name in optuna.study.get_all_study_names(storage=str(args.optuna_storage).strip()) if name.startswith(earlier)]
    if stored:
        raise ConfigurationError(
            f"The stored Optuna study '{stored[0]}' holds hypervolumes, and with one objective vamos tune now scores the best "
            "objective value: its trials cannot go on.",
            suggestion="Give another --optuna-study-name or --optuna-storage; the stored study stays as it is.",
        )


def _protocol_hash(args: Any, task: TuningTask) -> str:
    """The first digits of the SHA-256 of what decides a trial's score besides its configuration.

    The options that only decide how many trials run, or how (``--tune-budget``, ``--n-jobs``, ``--timeout-seconds``),
    are left out: with other values, the same study goes on.
    """
    protocol = {
        "instances": [[instance.name, int(instance.n_var), dict(instance.kwargs)] for instance in task.instances],
        "n_obj": int(args.n_obj),
        "seeds": [int(seed) for seed in task.seeds],
        "budget_per_run": int(task.budget_per_run),
        "fidelity": [
            [int(level) for level in args.fidelity_levels or ()],
            float(args.fidelity_min_instance_frac),
            int(args.fidelity_min_seed_count),
            int(args.fidelity_max_seed_count),
            int(args.fidelity_selection_seed),
        ],
        "pop_size": int(args.pop_size),
        "ref_point": None if int(args.n_obj) == 1 else parse_ref_point(args.ref_point, int(args.n_obj)),
        "aggregate_mode": str(args.aggregate_mode),
        "runtime_penalty": float(args.runtime_penalty),
        "failure_score": float(args.failure_score),
    }
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()[:_STUDY_HASH_DIGITS]


def _scores_leaders(algorithm_name: str, n_constraints: int) -> bool:
    """Whether a tuning run is scored on its leaders archive (unconstrained SMPSO) instead of its final population.

    Constrained SMPSO keeps scoring its swarm with the population's constraint values, as when the leaders
    carried none, so that its tuning scores do not change.
    """
    return canonical_algorithm_name(algorithm_name) in _LEADER_SCORED_ALGORITHMS and n_constraints == 0


def _tuning_config(config: Any, algorithm_name: str, n_obj: int) -> Any:
    """The config a tuning run uses: the final population scores, except SMPSO's leaders archive and one objective.

    With one objective, what scores is the best solution of the result, whatever the result mode.
    """
    if n_obj == 1 or canonical_algorithm_name(algorithm_name) in _LEADER_SCORED_ALGORITHMS:
        return config
    return _tune_scoring._force_population_result_mode(config)


def make_evaluator(
    problem_key: str,
    n_var: int,
    n_obj: int,
    algorithm_name: str,
    fixed_pop_size: int,
    ref_point_str: str | None,
    warm_start: bool,
    runtime_penalty: float,
    failure_score: float,
    *,
    logger: Callable[[], Any],
    fixed_assignment: Mapping[str, object] | None = None,
) -> EvalFn:
    """Build the CLI evaluation function.

    A run scores the hypervolume of its final front up to the reference point or, with one objective, its best
    feasible objective value with the sign changed (development after 1.6.0). A run that fails scores NaN, so every tuner, the statistical finisher and the validation
    count it as a failure and give it ``failure_score``; the returned evaluator counts the
    evaluations and failures in its ``ledger``.
    """
    ref_point = parse_ref_point(ref_point_str, n_obj)
    ledger = _tune_scoring.EvaluationLedger()

    def _score(result: Any, _ctx: EvalContext) -> float:
        payload = getattr(result, "data", None)
        if isinstance(payload, dict) and payload.get("_tuning_failed", False):
            return float("nan")
        if n_obj == 1:
            return _tune_scoring._score_best_objective(result, runtime_penalty, failure_score)
        return _tune_scoring._score_population_result(result, ref_point, runtime_penalty, failure_score)

    def _run_algorithm(
        config_dict: Mapping[str, object],
        ctx: EvalContext,
        checkpoint: CheckpointPayload | None,
    ) -> tuple[object, CheckpointPayload | None]:
        try:
            # The parameters that --smoke fixes to one value and leaves out of the search space.
            start_config: dict[str, Any] = {**(fixed_assignment or {}), **dict(config_dict)}
            if canonical_algorithm_name(algorithm_name) in WEIGHTED_POPULATIONS:
                start_config["n_obj"] = n_obj
            # The spaces do not tune the population: every run takes --pop-size (or the smoke profile's).
            if "pop_size" not in start_config:
                start_config["pop_size"] = fixed_pop_size

            cfg = _tuning_config(config_from_assignment(algorithm_name, start_config), algorithm_name, n_obj)
            algo_name = canonical_algorithm_name(algorithm_name)
            problem_name = str(getattr(ctx.instance, "name", problem_key))
            problem_kwargs = dict(getattr(ctx.instance, "kwargs", {}) or {})
            problem_kwargs.setdefault("n_var", int(n_var))
            problem_kwargs.setdefault("n_obj", int(n_obj))
            selection = make_problem_selection(problem_name, **problem_kwargs)
            problem = selection.instantiate()
            n_constraints = int(getattr(problem, "n_constraints", 0) or 0)
            _tune_scoring._ensure_constrained_tuning_supported(algo_name, n_constraints)
            t0 = time.perf_counter()
            result = optimize(
                problem,
                algorithm=algo_name,
                algorithm_config=cfg,
                max_evaluations=int(ctx.budget),
                seed=int(ctx.seed),
                engine="numpy",
                checkpoint=checkpoint,
            )
            elapsed_s = float(time.perf_counter() - t0)
            payload = getattr(result, "data", None)
            if isinstance(payload, dict):
                payload["_elapsed_s"] = elapsed_s
                payload["_tuning_n_constraints"] = n_constraints
                if _scores_leaders(algo_name, n_constraints):
                    payload["_tuning_score_source"] = "result"
            checkpoint_payload = result.data.get("checkpoint")
            return result, cast(CheckpointPayload | None, checkpoint_payload)
        except _tune_scoring._UnsupportedConstrainedTuningError:
            raise
        except Exception as exc:
            logger().warning("[tune] evaluation failed; assigning configured failure score.", exc_info=True)
            ledger.first_failure = ledger.first_failure or f"{type(exc).__name__}: {exc}"

            class _EmptyResult:
                data = {
                    "F": np.empty((0, n_obj), dtype=float),
                    "population": {"F": np.empty((0, n_obj), dtype=float)},
                    "_elapsed_s": 0.0,
                    "_tuning_n_constraints": 0,
                    "_tuning_failed": True,
                }

            return _EmptyResult(), None

    if warm_start:
        return _tune_scoring.CountingEvaluator(WarmStartEvaluator(run_fn=_run_algorithm, score_fn=_score), ledger)

    def eval_fn(config_dict: dict[str, Any], ctx: EvalContext) -> float:
        result, _ = _run_algorithm(config_dict, ctx, None)
        return _score(result, ctx)

    return _tune_scoring.CountingEvaluator(eval_fn, ledger)


def build_task(
    args: Any,
    param_space: ParamSpace,
    budget_per_run: int,
    *,
    instances: list[Instance] | None = None,
    seeds: list[int] | None = None,
) -> TuningTask:
    _preflight_constraint_support(args)
    param_space = _without_archive_tuning_controls(param_space)
    if instances is None:
        problem_names = list(parse_csv_strings(args.instances)) or [str(args.problem)]
        instances = [Instance(name=name, n_var=int(args.n_var), kwargs={}) for name in problem_names]
    if seeds is None:
        seeds = parse_seed_spec(None, default_start=int(args.seed), default_count=int(args.n_seeds))
    return TuningTask(
        name=f"tune_{args.problem}_{args.algorithm}_{args.backend}",
        param_space=param_space,
        instances=instances,
        seeds=seeds,
        aggregator=build_aggregator(str(args.aggregate_mode)),
        budget_per_run=int(budget_per_run),
        maximize=True,
        failure_score=float(args.failure_score),
    )


def run_backend(
    args: Any,
    task: TuningTask,
    eval_fn: EvalFn,
    resolved_jobs: int,
) -> tuple[dict[str, Any], list[TrialResult]]:
    fidelity_levels = args.fidelity_levels
    if args.backend in MODEL_BACKENDS:
        min_seed_count = int(args.fidelity_min_seed_count)
        max_seed_count = int(args.fidelity_max_seed_count)
        optuna_study_name = str(args.optuna_study_name).strip() or None
        if str(args.optuna_storage).strip() and str(args.backend) in {"optuna", "bohb_optuna"}:
            _refuse_study_of_hypervolumes(args)
            optuna_study_name = _versioned_optuna_study_name(args, task)
            args.optuna_study_name = optuna_study_name
        model_tuner = ModelBasedTuner(
            task=task,
            max_trials=int(args.tune_budget),
            backend=str(args.backend),
            seed=int(args.seed),
            n_jobs=int(resolved_jobs),
            timeout_seconds=None if float(args.timeout_seconds) <= 0.0 else float(args.timeout_seconds),
            show_progress_bar=bool(args.show_progress_bar),
            bohb_reduction_factor=max(2, int(args.bohb_reduction_factor)),
            budget_levels=list(fidelity_levels) if fidelity_levels else None,
            fidelity_min_instance_frac=float(args.fidelity_min_instance_frac),
            fidelity_min_seed_count=(None if min_seed_count <= 0 else int(min_seed_count)),
            fidelity_max_seed_count=(None if max_seed_count <= 0 else int(max_seed_count)),
            fidelity_selection_seed=(None if int(args.fidelity_selection_seed) < 0 else int(args.fidelity_selection_seed)),
            optuna_storage_url=(str(args.optuna_storage).strip() or None),
            optuna_study_name=optuna_study_name,
            optuna_load_if_exists=bool(args.optuna_load_if_exists),
            # For irace, --tune-budget counts experiments, as for the racing backend.
            irace_max_experiments=int(args.tune_budget),
            irace_rscript=str(args.irace_rscript),
            irace_work_dir=str(args.irace_work_dir).strip() or None,
            irace_options=dict(args.irace_options) or None,
            irace_instance_seeds=str(args.irace_instance_seeds),
        )
        return model_tuner.run(cast(Callable[[dict[str, Any], EvalContext], float], eval_fn), verbose=True)

    if args.backend == "random":
        return RandomSearchTuner(task=task, max_trials=int(args.tune_budget), seed=int(args.seed)).run(
            cast(Callable[[dict[str, Any], EvalContext], float], eval_fn),
            verbose=True,
        )

    scenario = Scenario(
        max_experiments=int(args.tune_budget),
        elimination_fraction=float(args.elimination_fraction),
        alpha=float(args.alpha),
        min_blocks_before_elimination=int(args.min_blocks_before_elimination),
        use_statistical_tests=bool(args.use_statistical_tests),
        n_jobs=int(resolved_jobs),
        verbose=True,
        use_multi_fidelity=bool(args.multi_fidelity),
        fidelity_levels=tuple(int(v) for v in fidelity_levels) if fidelity_levels else Scenario.fidelity_levels,
        fidelity_promotion_ratio=float(args.fidelity_promotion_ratio),
        fidelity_min_configs=int(args.fidelity_min_configs),
        fidelity_warm_start=bool(args.fidelity_warm_start),
    )
    return RacingTuner(task=task, scenario=scenario, seed=int(args.seed), max_initial_configs=int(args.initial_configs)).run(
        eval_fn,
        verbose=True,
    )


__all__ = [
    "ALL_BACKENDS",
    "BUILDERS",
    "MODEL_BACKENDS",
    "build_task",
    "make_evaluator",
    "run_backend",
    "supports_warm_start",
]
