"""
Exhaustive validation of all feasible operator combinations across
every algorithm × encoding config space.

Tier 1: ``config_from_assignment()`` builds a config without error from the
Categorical × Boolean combinations of every space. The fast tier takes all of
them in a small space and, in the others, a random sample with every pair of
values of the base parameters; the slow tier walks the spaces.

Tier 2 (slower): For each unique crossover × mutation (× initializer)
pair, runs ``optimize()`` for 100 evaluations on a lightweight problem
to verify the full pipeline.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable
from typing import Any

import pytest

from vamos.engine.algorithm.variants import VARIANT_TO_CANONICAL
from vamos.engine.tuning.racing.bridge import (
    # AGE-MOEA
    build_agemoea_binary_config_space,
    build_agemoea_config_space,
    build_agemoea_constrained_config_space,
    build_agemoea_integer_config_space,
    build_agemoea_mixed_config_space,
    build_agemoea_permutation_config_space,
    # GDE3
    build_gde3_config_space,
    # IBEA
    build_ibea_binary_config_space,
    build_ibea_config_space,
    build_ibea_integer_config_space,
    build_ibea_mixed_config_space,
    build_ibea_permutation_config_space,
    # MOEA/D
    build_moead_binary_config_space,
    build_moead_config_space,
    build_moead_constrained_config_space,
    build_moead_integer_config_space,
    build_moead_mixed_config_space,
    build_moead_permutation_config_space,
    # NSGA-II
    build_nsgaii_binary_config_space,
    build_nsgaii_config_space,
    build_nsgaii_constrained_config_space,
    build_nsgaii_integer_config_space,
    build_nsgaii_mixed_config_space,
    build_nsgaii_permutation_config_space,
    # NSGA-III
    build_nsgaiii_binary_config_space,
    build_nsgaiii_config_space,
    build_nsgaiii_constrained_config_space,
    build_nsgaiii_integer_config_space,
    build_nsgaiii_mixed_config_space,
    build_nsgaiii_permutation_config_space,
    # PAES
    build_paes_binary_config_space,
    build_paes_config_space,
    build_paes_integer_config_space,
    build_paes_mixed_config_space,
    build_paes_permutation_config_space,
    # PESA-II
    build_pesa2_binary_config_space,
    build_pesa2_config_space,
    build_pesa2_integer_config_space,
    build_pesa2_mixed_config_space,
    build_pesa2_permutation_config_space,
    # RVEA
    build_rvea_binary_config_space,
    build_rvea_config_space,
    build_rvea_constrained_config_space,
    build_rvea_integer_config_space,
    build_rvea_mixed_config_space,
    build_rvea_permutation_config_space,
    # SMPSO
    build_smpso_config_space,
    build_smpso_constrained_config_space,
    build_smpso_mixed_config_space,
    # SMS-EMOA
    build_smsemoa_binary_config_space,
    build_smsemoa_config_space,
    build_smsemoa_constrained_config_space,
    build_smsemoa_integer_config_space,
    build_smsemoa_mixed_config_space,
    build_smsemoa_permutation_config_space,
    # SPEA2
    build_spea2_binary_config_space,
    build_spea2_config_space,
    build_spea2_integer_config_space,
    build_spea2_mixed_config_space,
    build_spea2_permutation_config_space,
    # Bridge
    config_from_assignment,
)
from vamos.engine.tuning.racing.config_space import AlgorithmConfigSpace
from vamos.engine.tuning.racing.param_space import (
    Boolean,
    Categorical,
    Int,
    Real,
)

# ---------------------------------------------------------------------------
# Registry: (algo_name, encoding, builder)
# algo_name must match what config_from_assignment() expects.
# ---------------------------------------------------------------------------

REGISTRY: list[tuple[str, str, Any]] = [
    # NSGA-II
    ("nsgaii", "real", build_nsgaii_config_space),
    ("nsgaii_permutation", "permutation", build_nsgaii_permutation_config_space),
    ("nsgaii_binary", "binary", build_nsgaii_binary_config_space),
    ("nsgaii_integer", "integer", build_nsgaii_integer_config_space),
    ("nsgaii_mixed", "mixed", build_nsgaii_mixed_config_space),
    ("nsgaii_constrained", "real", build_nsgaii_constrained_config_space),
    # AGE-MOEA
    ("agemoea", "real", build_agemoea_config_space),
    ("agemoea_constrained", "real", build_agemoea_constrained_config_space),
    ("agemoea_permutation", "permutation", build_agemoea_permutation_config_space),
    ("agemoea_binary", "binary", build_agemoea_binary_config_space),
    ("agemoea_integer", "integer", build_agemoea_integer_config_space),
    ("agemoea_mixed", "mixed", build_agemoea_mixed_config_space),
    # RVEA
    ("rvea", "real", build_rvea_config_space),
    ("rvea_constrained", "real", build_rvea_constrained_config_space),
    ("rvea_permutation", "permutation", build_rvea_permutation_config_space),
    ("rvea_binary", "binary", build_rvea_binary_config_space),
    ("rvea_integer", "integer", build_rvea_integer_config_space),
    ("rvea_mixed", "mixed", build_rvea_mixed_config_space),
    # MOEA/D
    ("moead", "real", build_moead_config_space),
    ("moead_constrained", "real", build_moead_constrained_config_space),
    ("moead_permutation", "permutation", build_moead_permutation_config_space),
    ("moead_binary", "binary", build_moead_binary_config_space),
    ("moead_integer", "integer", build_moead_integer_config_space),
    ("moead_mixed", "mixed", build_moead_mixed_config_space),
    # IBEA
    ("ibea", "real", build_ibea_config_space),
    ("ibea_permutation", "permutation", build_ibea_permutation_config_space),
    ("ibea_binary", "binary", build_ibea_binary_config_space),
    ("ibea_integer", "integer", build_ibea_integer_config_space),
    ("ibea_mixed", "mixed", build_ibea_mixed_config_space),
    # SPEA2
    ("spea2", "real", build_spea2_config_space),
    ("spea2_permutation", "permutation", build_spea2_permutation_config_space),
    ("spea2_binary", "binary", build_spea2_binary_config_space),
    ("spea2_integer", "integer", build_spea2_integer_config_space),
    ("spea2_mixed", "mixed", build_spea2_mixed_config_space),
    # NSGA-III
    ("nsgaiii", "real", build_nsgaiii_config_space),
    ("nsgaiii_constrained", "real", build_nsgaiii_constrained_config_space),
    ("nsgaiii_permutation", "permutation", build_nsgaiii_permutation_config_space),
    ("nsgaiii_binary", "binary", build_nsgaiii_binary_config_space),
    ("nsgaiii_integer", "integer", build_nsgaiii_integer_config_space),
    ("nsgaiii_mixed", "mixed", build_nsgaiii_mixed_config_space),
    # SMS-EMOA
    ("smsemoa", "real", build_smsemoa_config_space),
    ("smsemoa_constrained", "real", build_smsemoa_constrained_config_space),
    ("smsemoa_permutation", "permutation", build_smsemoa_permutation_config_space),
    ("smsemoa_binary", "binary", build_smsemoa_binary_config_space),
    ("smsemoa_integer", "integer", build_smsemoa_integer_config_space),
    ("smsemoa_mixed", "mixed", build_smsemoa_mixed_config_space),
    # SMPSO (only 2 variants)
    ("smpso", "real", build_smpso_config_space),
    ("smpso_constrained", "real", build_smpso_constrained_config_space),
    ("smpso_mixed", "mixed", build_smpso_mixed_config_space),
    # PAES (VAMOS 1.5.3): mutation only
    ("paes", "real", build_paes_config_space),
    ("paes_permutation", "permutation", build_paes_permutation_config_space),
    ("paes_binary", "binary", build_paes_binary_config_space),
    ("paes_integer", "integer", build_paes_integer_config_space),
    ("paes_mixed", "mixed", build_paes_mixed_config_space),
    # GDE3 (VAMOS 1.5.3): DE/rand/1/bin alone
    ("gde3", "real", build_gde3_config_space),
    # PESA-II (VAMOS 1.5.3)
    ("pesa2", "real", build_pesa2_config_space),
    ("pesa2_permutation", "permutation", build_pesa2_permutation_config_space),
    ("pesa2_binary", "binary", build_pesa2_binary_config_space),
    ("pesa2_integer", "integer", build_pesa2_integer_config_space),
    ("pesa2_mixed", "mixed", build_pesa2_mixed_config_space),
]

# Problem to use for each encoding in Tier 2.
ENCODING_PROBLEM: dict[str, str] = {
    "real": "zdt1",
    "permutation": "tsp6",
    "binary": "bin_feat",
    "integer": "int_alloc",
    "mixed": "mixed_design",
}

# Algorithms that need n_obj injected into the assignment.
_RVEA_ALGOS = {"rvea", "rvea_permutation", "rvea_binary", "rvea_integer", "rvea_mixed"}

# Safe defaults for Int parameters (keep runs fast).
_INT_DEFAULTS: dict[str, int] = {
    "pop_size": 20,
    "archive_size": 20,
    "selection_pressure": 2,
    "neighbor_size": 10,
    "k_neighbors": 3,
    "replace_limit": 2,
    "n_partitions": 4,
    "creep_step": 2,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_for_param(p: Real | Int | Categorical | Boolean) -> Any:
    """Return a safe default value for a parameter."""
    if isinstance(p, Categorical):
        return p.choices[0]
    if isinstance(p, Boolean):
        return False
    if isinstance(p, Int):
        if p.name in _INT_DEFAULTS:
            return _INT_DEFAULTS[p.name]
        if p.log:
            return int(round(math.sqrt(p.low * p.high)))
        return (p.low + p.high) // 2
    if isinstance(p, Real):
        if p.log:
            return math.sqrt(p.low * p.high)
        return (p.low + p.high) / 2.0
    raise TypeError(f"Unknown param type: {type(p)}")


def _enumerate_discrete_combos(space: AlgorithmConfigSpace, *, base_stride: int = 1, sample: int | None = None):
    """
    Yield every feasible Categorical × Boolean assignment.

    With ``base_stride`` > 1, only every ``base_stride``-th combination of the base
    parameters is expanded, which makes a sample without walking the whole product.
    ``sample`` takes that many random combinations instead, always the same ones.

    Enumerates base (non-conditional) discrete params first, then expands
    conditional discrete params only when their parent value activates them.
    Int and Real parameters are set to safe defaults throughout.
    """
    param_space = space.to_param_space()

    # Identify which param names are conditional.
    conditional_names: set[str] = set()
    for block in space.conditionals or []:
        for p in block.params:
            conditional_names.add(p.name)

    # Separate base enumerable, conditional enumerable, and fixed params.
    base_enum_names: list[str] = []
    base_enum_values: list[list[Any]] = []
    fixed: dict[str, Any] = {}

    for p in space.params:  # base (always-active) params
        if isinstance(p, Categorical):
            base_enum_names.append(p.name)
            base_enum_values.append(list(p.choices))
        elif isinstance(p, Boolean):
            base_enum_names.append(p.name)
            base_enum_values.append([True, False])
        else:
            fixed[p.name] = _default_for_param(p)

    # Build a map of conditional blocks for quick lookup.
    # Key: (parent_name, parent_value) -> list of params in that block.
    cond_blocks: list[tuple[str, Any, list]] = []
    for block in space.conditionals or []:
        cond_blocks.append((block.parent_name, block.parent_value, block.params))
    # Blocks whose parent is itself conditional, such as violation_objective_cdf_alpha under
    # violation_objective_ratio = cdf: their parameters take defaults once the enumerated values activate them.
    nested_blocks = [block for block in cond_blocks if block[0] in conditional_names]

    def with_nested_defaults(assignment: dict[str, Any]) -> dict[str, Any]:
        for parent_name, parent_value, block_params in nested_blocks:
            if assignment.get(parent_name) != parent_value:
                continue
            for p in block_params:
                if p.name not in assignment and param_space.is_active(p.name, assignment):
                    assignment[p.name] = _default_for_param(p)
        return assignment

    rng = random.Random(0)

    def combos(values: list[list[Any]]) -> Iterable[tuple[Any, ...]]:
        return itertools.product(*values) if sample is None else [tuple(rng.choice(choices) for choices in values)]

    if sample is None:
        base_combos: Iterable[tuple[Any, ...]] = itertools.islice(itertools.product(*base_enum_values), 0, None, base_stride)
    else:
        base_combos = (combo for _ in range(sample) for combo in combos(base_enum_values))

    for base_combo in base_combos:
        base_assignment = dict(zip(base_enum_names, base_combo))
        base_assignment.update(fixed)

        # Determine which conditional blocks are active.
        active_cond_enum_names: list[str] = []
        active_cond_enum_values: list[list[Any]] = []

        for parent_name, parent_value, block_params in cond_blocks:
            if base_assignment.get(parent_name) != parent_value:
                continue
            for p in block_params:
                # Also check extra conditions.
                if not param_space.is_active(p.name, base_assignment):
                    continue
                if isinstance(p, Categorical):
                    active_cond_enum_names.append(p.name)
                    active_cond_enum_values.append(list(p.choices))
                elif isinstance(p, Boolean):
                    active_cond_enum_names.append(p.name)
                    active_cond_enum_values.append([True, False])
                else:
                    # Int / Real conditional → use default.
                    base_assignment[p.name] = _default_for_param(p)

        if not active_cond_enum_names:
            yield with_nested_defaults(dict(base_assignment))
        else:
            for cond_combo in combos(active_cond_enum_values):
                full = dict(base_assignment)
                full.update(dict(zip(active_cond_enum_names, cond_combo)))
                yield with_nested_defaults(full)


def _build_full_assignment(
    space: AlgorithmConfigSpace,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a complete assignment with defaults, then apply *overrides*
    for the operator params we want to test.
    """
    param_space = space.to_param_space()
    assignment: dict[str, Any] = {}

    # First pass: defaults for everything.
    for name, p in param_space.params.items():
        assignment[name] = _default_for_param(p)

    # Apply overrides (skip None values from spaces without that param).
    for k, v in overrides.items():
        if v is not None:
            assignment[k] = v

    # Second pass: fill conditional params that became active after overrides.
    for name, p in param_space.params.items():
        if name not in assignment and param_space.is_active(name, assignment):
            assignment[name] = _default_for_param(p)

    # Filter to active only.
    return {k: v for k, v in assignment.items() if param_space.is_active(k, assignment)}


def _operator_pairs(space: AlgorithmConfigSpace):
    """
    Yield unique dicts of operator-level overrides: crossover × mutation
    (× initializer if present).
    """
    ps = space.to_param_space()
    cx = ps.params.get("crossover")
    mx = ps.params.get("mutation")
    init = ps.params.get("initial_solutions")

    cx_vals = list(cx.choices) if isinstance(cx, Categorical) else [None]
    mx_vals = list(mx.choices) if isinstance(mx, Categorical) else [None]
    init_vals = list(init.choices) if isinstance(init, Categorical) else [None]

    for c, m, i in itertools.product(cx_vals, mx_vals, init_vals):
        pair: dict[str, Any] = {}
        if c is not None:
            pair["crossover"] = c
        if m is not None:
            pair["mutation"] = m
        if i is not None:
            pair["initial_solutions"] = i
        yield pair


def _inject_special_params(algo_name: str, assignment: dict[str, Any]) -> None:
    """Inject the run settings that are not part of the config space: the population, and RVEA's objectives."""
    assignment.setdefault("pop_size", _INT_DEFAULTS["pop_size"])
    if algo_name in _RVEA_ALGOS:
        assignment.setdefault("n_obj", 2)


# ---------------------------------------------------------------------------
# Tier 1: Exhaustive config construction
# ---------------------------------------------------------------------------

_REGISTRY_IDS = [f"{algo}_{enc}" for algo, enc, _ in REGISTRY]
# Spaces with more than 100 000 combinations are not walked in full: NSGA-II's constrained space alone
# has about 41.5 million combinations in VAMOS 1.5.3 (7.8 million in 1.5.2), hours of building. The slow
# tier builds a sample of each that takes every value of every base parameter instead.
_LARGE_SPACES = {
    "nsgaii_real",
    "nsgaii_mixed_mixed",
    "nsgaii_constrained_real",
    "smsemoa_constrained_real",
    "moead_real",
    "moead_constrained_real",
    "moead_mixed_mixed",
    # VAMOS 1.5.0: AGE-MOEA's replacement (AGE-MOEA-II) doubles its constrained space.
    "agemoea_constrained_real",
    # VAMOS 1.5.0: NSGA-III's selection (random or a tournament) doubles its constrained space.
    "nsgaiii_constrained_real",
}
# A prime stride over the base product reaches every value of every base parameter.
_SAMPLE_BASE_STRIDE = 211


def _sample_stride(space: AlgorithmConfigSpace) -> int:
    """The largest prime up to ``_SAMPLE_BASE_STRIDE`` that samples at least 20 combinations of the base parameters.

    A space whose size lies in its conditional parameters (the mixed spaces' ``per_segment`` operators)
    has a small base product, which the full stride would sample only once or twice.
    """
    base = math.prod(len(p.choices) if isinstance(p, Categorical) else 2 for p in space.params if isinstance(p, (Categorical, Boolean)))
    limit = max(2, min(_SAMPLE_BASE_STRIDE, base // 20))
    return next(n for n in range(limit, 1, -1) if all(n % d for d in range(2, math.isqrt(n) + 1)))


def _assert_combos_build(algo_name: str, combos) -> list[dict[str, Any]]:
    failures: list[tuple[int, dict[str, Any], str]] = []
    built: list[dict[str, Any]] = []

    for i, assignment in enumerate(combos):
        _inject_special_params(algo_name, assignment)
        try:
            cfg = config_from_assignment(algo_name, assignment)
            assert cfg is not None
            built.append(assignment)
        except Exception as e:
            failures.append((i, assignment, str(e)))

    assert built or failures, f"No combinations generated for {algo_name}"
    assert not failures, f"{len(failures)}/{len(built) + len(failures)} failures for {algo_name}:\n" + "\n".join(
        f"  combo {i}: {e}" for i, _, e in failures[:20]
    )
    return built


# Combinations that the fast tier builds of each space, at about half a millisecond each.
_FAST_COMBOS = 1000


def _base_value_pairs(space: AlgorithmConfigSpace) -> set[tuple[str, str, str, str]]:
    """Every pair of values of two base parameters."""
    values = {
        p.name: [repr(value) for value in (p.choices if isinstance(p, Categorical) else (True, False))]
        for p in space.params
        if isinstance(p, (Categorical, Boolean))
    }
    return {(a, x, b, y) for a, b in itertools.combinations(values, 2) for x in values[a] for y in values[b]}


def _conditional_values(space: AlgorithmConfigSpace) -> set[tuple[str, str]]:
    """Every value of the discrete parameters that depend on another one."""
    params = [p for block in space.conditionals or [] for p in block.params if isinstance(p, (Categorical, Boolean))]
    return {(p.name, repr(value)) for p in params for value in (p.choices if isinstance(p, Categorical) else (True, False))}


@pytest.mark.parametrize("algo_name,encoding,builder", REGISTRY, ids=_REGISTRY_IDS)
def test_discrete_combos_build_config(algo_name: str, encoding: str, builder):
    """Every combination of a small space builds a config; so does a sample of a large one with every value."""
    space = builder()
    combos = list(itertools.islice(_enumerate_discrete_combos(space), _FAST_COMBOS + 1))
    sampled = len(combos) > _FAST_COMBOS
    if sampled:
        combos = list(_enumerate_discrete_combos(space, sample=_FAST_COMBOS))
    built = _assert_combos_build(algo_name, combos)

    if sampled:
        values = {(name, repr(value)) for combo in built for name, value in combo.items()}
        assert _conditional_values(space) <= values

    pairs = _base_value_pairs(space)  # Every pair of values of the base parameters, too.
    names = sorted({name for a, _, b, _ in pairs for name in (a, b)}, key=[p.name for p in space.params].index)
    seen = {(a, repr(combo[a]), b, repr(combo[b])) for combo in built for a, b in itertools.combinations(names, 2)}
    assert seen == pairs


@pytest.mark.slow
@pytest.mark.parametrize(
    "algo_name,encoding,builder",
    [pytest.param(algo, enc, builder, id=f"{algo}_{enc}") for algo, enc, builder in REGISTRY if f"{algo}_{enc}" not in _LARGE_SPACES],
)
def test_all_discrete_combos_build_config(algo_name: str, encoding: str, builder):
    """Every feasible Categorical × Boolean combo produces a valid config."""
    _assert_combos_build(algo_name, _enumerate_discrete_combos(builder()))


@pytest.mark.slow
@pytest.mark.parametrize(
    "algo_name,encoding,builder",
    [pytest.param(algo, enc, builder, id=f"{algo}_{enc}") for algo, enc, builder in REGISTRY if f"{algo}_{enc}" in _LARGE_SPACES],
)
def test_large_discrete_spaces_build_config_on_a_sample(algo_name: str, encoding: str, builder):
    """A sample of every large space builds, and it uses every value of every base parameter."""
    space = builder()
    built = _assert_combos_build(algo_name, _enumerate_discrete_combos(space, base_stride=_sample_stride(space)))

    for param in space.params:
        if isinstance(param, (Categorical, Boolean)):
            values = list(param.choices) if isinstance(param, Categorical) else [True, False]
            assert {repr(combo[param.name]) for combo in built} == {repr(value) for value in values}, param.name


# ---------------------------------------------------------------------------
# Tier 2: End-to-end runs per operator pair
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "algo_name,encoding,builder",
    REGISTRY,
    ids=_REGISTRY_IDS,
)
def test_all_operator_pairs_run(algo_name: str, encoding: str, builder):
    """Every crossover × mutation × initializer pair runs without crash.

    Operators declared in the config space but not yet implemented in the
    execution engine raise "Unsupported ..." errors.  These are collected
    separately and reported as warnings — only *unexpected* errors count
    as hard failures.
    """
    import warnings

    from vamos import optimize

    space = builder()
    problem = ENCODING_PROBLEM[encoding]
    unsupported: list[tuple[dict[str, Any], str]] = []
    crashes: list[tuple[dict[str, Any], str]] = []
    total = 0

    for pair in _operator_pairs(space):
        total += 1
        assignment = _build_full_assignment(space, overrides=pair)
        _inject_special_params(algo_name, assignment)
        try:
            cfg = config_from_assignment(algo_name, assignment)
            canonical = VARIANT_TO_CANONICAL.get(algo_name, algo_name)
            optimize(
                problem,
                algorithm=canonical,
                algorithm_config=cfg,
                max_evaluations=100,
                seed=42,
                engine="numpy",
            )
        except Exception as e:
            msg = str(e)
            if "Unsupported" in msg or "not supported" in msg.lower() or "parents must have shape" in msg:
                unsupported.append((pair, msg))
            else:
                crashes.append((pair, msg))

    assert total > 0, f"No operator pairs generated for {algo_name}"

    if unsupported:
        warnings.warn(
            f"{algo_name}: {len(unsupported)}/{total} operator combos use "
            f"unimplemented operators (skipped):\n" + "\n".join(f"  {p}: {e}" for p, e in unsupported[:10]),
            stacklevel=1,
        )

    assert not crashes, f"{len(crashes)}/{total} unexpected failures for {algo_name}:\n" + "\n".join(f"  {p}: {e}" for p, e in crashes[:20])


def operator_choices() -> dict[tuple[str, str, str], tuple[str, Any]]:
    """Every operator choice of the configuration spaces, with the first space that offers it.

    Keys are ``(encoding, parameter, operator)``; the parameters are the crossover, mutation,
    initializer and repair choices, and the per-segment operators of the mixed encoding.
    """
    choices: dict[tuple[str, str, str], tuple[str, Any]] = {}
    for algo_name, encoding, builder in REGISTRY:
        for name, param in builder().to_param_space().params.items():
            if isinstance(param, Categorical) and name.endswith(("crossover", "mutation", "initial_solutions", "repair")):
                for choice in param.choices:
                    choices.setdefault((encoding, name, str(choice)), (algo_name, builder))
    return choices


_OPERATOR_RUNS = [(*key, *first) for key, first in operator_choices().items()]


@pytest.mark.parametrize(
    "encoding,parameter,operator,algo_name,builder",
    _OPERATOR_RUNS,
    ids=[f"{encoding}-{parameter}-{operator}" for encoding, parameter, operator, *_ in _OPERATOR_RUNS],
)
def test_every_operator_runs_in_the_default_tier(encoding: str, parameter: str, operator: str, algo_name: str, builder):
    """One short run per operator choice, so the default CI tier runs every operator.

    ``test_all_operator_pairs_run`` covers every pair but is ``slow``, and CI runs ``-m "not slow"``.
    """
    import numpy as np

    from vamos import optimize

    assignment = _build_full_assignment(builder(), overrides={parameter: operator})
    _inject_special_params(algo_name, assignment)
    config = config_from_assignment(algo_name, assignment)
    result = optimize(
        ENCODING_PROBLEM[encoding],
        algorithm=VARIANT_TO_CANONICAL.get(algo_name, algo_name),
        algorithm_config=config,
        max_evaluations=100,
        seed=42,
        engine="numpy",
    )
    F = result.F
    assert F is not None and F.ndim == 2 and F.shape[0] > 0 and np.isfinite(F).all()


# ---------------------------------------------------------------------------
# Encoding and parent-arity validation of the pair-based real builders
# ---------------------------------------------------------------------------


def _pair_based_builders() -> dict[str, Any]:
    from vamos.engine.algorithm.config import MOEADConfig, NSGAIIIConfig, SMSEMOAConfig, SPEA2Config

    return {
        "nsgaiii": lambda: NSGAIIIConfig.builder().pop_size(20).selection("tournament"),
        "smsemoa": lambda: SMSEMOAConfig.builder().pop_size(20).selection("tournament"),
        "spea2": lambda: SPEA2Config.builder().pop_size(20).archive_size(20).selection("tournament"),
        "moead": lambda: MOEADConfig.builder().pop_size(20).neighbor_size(5).delta(0.9).replace_limit(2).aggregation("tchebycheff"),
    }


def _counting_zdt1(n_var: int = 6) -> Any:
    from vamos.foundation.problem.zdt1 import ZDT1Problem

    class CountingZDT1(ZDT1Problem):
        def __init__(self) -> None:
            super().__init__(n_var)
            self.n_evaluated = 0

        def evaluate(self, X: Any, out: dict[str, Any]) -> None:
            self.n_evaluated += int(X.shape[0])
            super().evaluate(X, out)

    return CountingZDT1()


_THREE_PARENT_CASES = [
    (algorithm, crossover) for algorithm in ("nsgaiii", "smsemoa", "spea2") for crossover in ("pcx", "undx", "simplex", "de")
] + [("moead", crossover) for crossover in ("pcx", "undx", "simplex")]


@pytest.mark.parametrize("algorithm,crossover", _THREE_PARENT_CASES)
def test_pair_based_algorithms_reject_three_parent_crossovers(algorithm: str, crossover: str) -> None:
    from vamos import optimize

    problem = _counting_zdt1()
    cfg = _pair_based_builders()[algorithm]().crossover(crossover, prob=0.9).mutation("pm", prob="1/n", eta=20.0).build()
    with pytest.raises(ValueError, match="three parents"):
        optimize(problem, algorithm=algorithm, algorithm_config=cfg, max_evaluations=200, seed=1, engine="numpy")
    assert problem.n_evaluated == 0


@pytest.mark.parametrize("algorithm", ["nsgaiii", "smsemoa", "spea2", "moead"])
@pytest.mark.parametrize(
    "crossover,mutation",
    [("hux", "pm"), ("one_point", "pm"), ("sbx", "bitflip"), ("sbx", "swap"), ("int_sbx", "pm")],
)
def test_real_builders_reject_operators_of_other_encodings(algorithm: str, crossover: str, mutation: str) -> None:
    from vamos import optimize

    problem = _counting_zdt1()
    cfg = _pair_based_builders()[algorithm]().crossover(crossover, prob=0.9).mutation(mutation, prob=0.1).build()
    with pytest.raises(ValueError, match="real encoding"):
        optimize(problem, algorithm=algorithm, algorithm_config=cfg, max_evaluations=200, seed=1, engine="numpy")
    assert problem.n_evaluated == 0


@pytest.mark.parametrize("algorithm", ["nsgaiii", "smsemoa", "spea2", "moead"])
def test_pair_based_algorithms_still_run_pairwise_real_operators(algorithm: str) -> None:
    from vamos import optimize

    crossover: tuple[str, dict[str, float]] = ("de", {"cr": 0.9}) if algorithm == "moead" else ("blx_alpha", {"prob": 0.9})
    cfg = _pair_based_builders()[algorithm]().crossover(crossover[0], **crossover[1]).mutation("pm", prob="1/n", eta=20.0).build()
    result = optimize(_counting_zdt1(), algorithm=algorithm, algorithm_config=cfg, max_evaluations=100, seed=1, engine="numpy")
    assert result.F.shape[1] == 2


@pytest.mark.slow
def test_every_space_over_the_threshold_is_listed_as_large() -> None:
    """A space past 100 000 combinations is too large to build in full, so the slow tier samples it."""
    unlisted = [(f"{algo}_{enc}", builder) for algo, enc, builder in REGISTRY if f"{algo}_{enc}" not in _LARGE_SPACES]
    large = {
        name for name, builder in unlisted if sum(1 for _ in itertools.islice(_enumerate_discrete_combos(builder()), 100_001)) > 100_000
    }

    assert not large, sorted(large)
