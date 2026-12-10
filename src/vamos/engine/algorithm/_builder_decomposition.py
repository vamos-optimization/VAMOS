"""Internal builders for decomposition and reference-direction algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import (
    apply_operator_config,
    apply_optional_operator_config,
    finalize_algorithm,
    resolve_problem_encoding,
    resolve_variation_config,
)
from vamos.engine.algorithm.components.weight_vectors import vector_source
from vamos.engine.algorithm.config import AlgorithmConfigProtocol, MOEADConfig, NSGAIIIConfig, RVEAConfig
from vamos.engine.algorithm.config.base import _lattice_divisions_within
from vamos.engine.algorithm.config.moead import default_weight_divisions
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.moead import MOEAD
    from vamos.engine.algorithm.nsgaiii import NSGAIII
    from vamos.engine.algorithm.rvea import RVEA


# MOEA/D fields its builder below reads from the algorithm block.
_MOEAD_BUILDER_FIELDS = ("neighbor_size", "delta", "replace_limit", "batch_size", "weight_vectors", "use_numba_variation")


def build_moead_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    moead_variation: dict[str, Any] | None,
    track_genealogy: bool = False,
) -> tuple[MOEAD, AlgorithmConfigProtocol]:
    encoding = resolve_problem_encoding(problem)
    moead_overrides = moead_variation or {}
    real_defaults = {
        "crossover": ("de", {"cr": 1.0, "f": 0.5}),
        "mutation": ("polynomial", {"prob": 1.0 / problem.n_var, "eta": 20.0}),
    }
    var_cfg = resolve_variation_config(encoding=encoding, overrides=moead_overrides, defaults=real_defaults if encoding == "real" else None)
    var_cfg.setdefault("aggregation", ("pbi", {"theta": 5.0}))

    builder = MOEADConfig.builder()
    builder.pop_size(pop_size)
    # Set through the builder, which checks the neighbourhood against the population.
    builder.neighbor_size(moead_overrides.get("neighbor_size", min(20, pop_size)))
    builder.delta(moead_overrides.get("delta", 0.9))
    builder.replace_limit(moead_overrides.get("replace_limit", 2))
    if "batch_size" in moead_overrides:
        builder.batch_size(moead_overrides["batch_size"])
    weight_cfg = moead_overrides.get("weight_vectors")
    if weight_cfg is None:
        # VAMOS 1.6.0: the weights of optimize, the lattice of pop_size or else the Riesz s-energy set that the
        # run binds; the command line read the packaged jMetal files, and wrote a missing lattice in their directory.
        builder.weight_vectors(divisions=default_weight_divisions(pop_size, problem.n_obj))
    elif isinstance(weight_cfg, dict):
        builder.weight_vectors(**weight_cfg)
    else:
        builder.weight_vectors(path=str(weight_cfg))

    apply_operator_config(builder, method_name="crossover", operator_cfg=var_cfg["crossover"], key="crossover")
    apply_operator_config(builder, method_name="mutation", operator_cfg=var_cfg["mutation"], key="mutation")
    apply_optional_operator_config(builder, method_name="aggregation", operator_cfg=var_cfg.get("aggregation"), key="aggregation")
    if "use_numba_variation" in var_cfg:
        builder.use_numba_variation(bool(var_cfg["use_numba_variation"]))
    apply_optional_operator_config(
        builder,
        method_name="repair",
        operator_cfg=var_cfg.get("repair"),
        key="repair",
        encoding=encoding,
    )
    if track_genealogy:
        builder.track_genealogy(True)
    return cast(
        "tuple[MOEAD, AlgorithmConfigProtocol]",
        finalize_algorithm(
            algorithm_name="moead",
            builder=builder,
            kernel=kernel,
            block=moead_overrides,
            handled=_MOEAD_BUILDER_FIELDS,
            n_obj=problem.n_obj,
        ),
    )


def build_nsgaiii_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    nsgaiii_variation: dict[str, Any] | None,
    track_genealogy: bool = False,
) -> tuple[NSGAIII, AlgorithmConfigProtocol]:
    encoding = resolve_problem_encoding(problem)
    # SBX with distribution index 30, as in Deb and Jain (2014) and NSGAIIIConfig.default().
    real_defaults = {"crossover": ("sbx", {"prob": 0.9, "eta": 30.0})}
    var_cfg = resolve_variation_config(
        encoding=encoding, overrides=nsgaiii_variation, defaults=real_defaults if encoding == "real" else None
    )

    builder = NSGAIIIConfig.builder()
    builder.pop_size(pop_size)
    if (nsgaiii_variation or {}).get("reference_directions") is None:
        # The lattice that NSGAIIIConfig.default() and the run choose for pop_size, recorded as optimize records
        # it; the command line left it empty, so its resolved spec differed from optimize's for the same run.
        builder.reference_directions(divisions=_lattice_divisions_within(pop_size, problem.n_obj, algorithm="NSGA-III"))
    apply_operator_config(builder, method_name="crossover", operator_cfg=var_cfg["crossover"], key="crossover")
    apply_operator_config(builder, method_name="mutation", operator_cfg=var_cfg["mutation"], key="mutation")
    # VAMOS 1.5.0: random parents, as NSGAIIIConfig.default(); --selection-pressure sized a
    # tournament on rank and crowding distance, which is not NSGA-III's selection.
    apply_operator_config(
        builder,
        method_name="selection",
        operator_cfg=var_cfg.get("selection", ("random", {})),
        key="selection",
    )
    apply_optional_operator_config(
        builder,
        method_name="repair",
        operator_cfg=var_cfg.get("repair"),
        key="repair",
        encoding=encoding,
    )
    if track_genealogy:
        builder.track_genealogy(True)
    return cast(
        "tuple[NSGAIII, AlgorithmConfigProtocol]",
        finalize_algorithm(algorithm_name="nsgaiii", builder=builder, kernel=kernel, block=nsgaiii_variation, n_obj=problem.n_obj),
    )


def build_rvea_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    rvea_variation: dict[str, Any] | None,
) -> tuple[RVEA, AlgorithmConfigProtocol]:
    encoding = resolve_problem_encoding(problem)
    rvea_overrides = rvea_variation or {}
    real_defaults = {
        "crossover": ("sbx", {"prob": 0.9, "eta": 30.0}),
        "mutation": ("polynomial", {"prob": 1.0 / problem.n_var, "eta": 20.0}),
    }
    var_cfg = resolve_variation_config(encoding=encoding, overrides=rvea_overrides, defaults=real_defaults if encoding == "real" else None)

    builder = RVEAConfig.builder()
    builder.pop_size(pop_size)
    partitions = rvea_overrides.get("n_partitions")
    vectors = vector_source(rvea_overrides.get("reference_vectors"), field="reference_vectors", allow_method=True)
    if vectors:
        # VAMOS 1.5.0: the reference vectors of a file, a directory or a two-layer lattice.
        builder.reference_vectors(**cast("dict[str, Any]", vectors))
    if partitions is not None:
        builder.n_partitions(int(partitions))
    elif not vectors:
        # RVEA needs one reference vector per individual: the lattice of the population unless it is given, or
        # (VAMOS 1.6.0) the Riesz s-energy set of seed 0 without one, as RVEAConfig.default().
        default = RVEAConfig.default(pop_size=pop_size, n_obj=problem.n_obj).to_dict()
        if default.get("reference_vectors") is not None:
            builder.reference_vectors(**cast("dict[str, Any]", default["reference_vectors"]))
        else:
            builder.n_partitions(int(cast(int, default["n_partitions"])))
    builder.alpha(float(rvea_overrides.get("alpha", 2.0)))
    builder.adapt_freq(rvea_overrides["adapt_freq"] if "adapt_freq" in rvea_overrides else 0.1)
    apply_operator_config(builder, method_name="crossover", operator_cfg=var_cfg["crossover"], key="crossover")
    apply_operator_config(builder, method_name="mutation", operator_cfg=var_cfg["mutation"], key="mutation")
    apply_optional_operator_config(
        builder,
        method_name="repair",
        operator_cfg=var_cfg.get("repair"),
        key="repair",
        encoding=encoding,
    )
    return cast(
        "tuple[RVEA, AlgorithmConfigProtocol]",
        finalize_algorithm(
            algorithm_name="rvea",
            builder=builder,
            kernel=kernel,
            block=rvea_overrides,
            handled=("n_partitions", "alpha", "adapt_freq", "reference_vectors"),
            n_obj=problem.n_obj,
        ),
    )


__all__ = [
    "build_moead_algorithm",
    "build_nsgaiii_algorithm",
    "build_rvea_algorithm",
]
