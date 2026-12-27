from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping

from vamos.engine.config.spec import ProblemOverrides, SpecBlock
from vamos.engine.config.variation import merge_variation_overrides

from .args_algorithms import _as_block

# Other names of the operators that the options offer; a config file may use any of them.
_OPERATOR_SYNONYMS = {
    "pm": "polynomial",
    "bit_flip": "bitflip",
    "random_reset": "reset",
    "order": "ox",
    "oxd": "ox",
    "cx": "cycle",
    "position_based": "position",
    "pos": "position",
    "edge_recombination": "edge",
    "erx": "edge",
    "clamp": "clip",
    "resample": "random",
}


def _compact_mapping(raw: dict[str, object | None]) -> dict[str, object] | None:
    compact = {key: value for key, value in raw.items() if value is not None}
    return compact or None


def _operator_override(**kwargs: object) -> dict[str, object] | None:
    return _compact_mapping(dict(kwargs))


def _variation_override(**kwargs: object) -> dict[str, object] | None:
    return _compact_mapping(dict(kwargs))


def _parse_probability_arg(
    parser: argparse.ArgumentParser,
    flag: str,
    raw: object,
    *,
    allow_expression: bool,
) -> float | str | None:
    if raw is None:
        return None
    text = str(raw).strip().replace(" ", "")
    if allow_expression and text.endswith("/n"):
        numerator = text[:-2].strip()
        if numerator:
            try:
                float(numerator)
            except ValueError:  # pragma: no cover - parser guards
                parser.error(f"{flag} numerator must be numeric; got '{numerator}'.")
            return f"{numerator}/n"
        return "1/n"
    try:
        value = float(text)
    except ValueError:  # pragma: no cover - parser guards
        parser.error(f"{flag} must be a float in [0, 1] or an expression like '1/n'.")
    if not 0.0 <= value <= 1.0:
        parser.error(f"{flag} must be within [0, 1].")
    return value


def _parse_positive_float(
    parser: argparse.ArgumentParser,
    flag: str,
    raw: object,
    *,
    allow_zero: bool,
) -> float | None:
    if raw is None:
        return None
    value = float(str(raw))
    if allow_zero:
        if value < 0.0:
            parser.error(f"{flag} must be non-negative.")
    else:
        if value <= 0.0:
            parser.error(f"{flag} must be positive.")
    return value


def _normalize_operator_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    args.nsgaii_crossover_prob = _parse_probability_arg(
        parser, "--nsgaii-crossover-prob", args.nsgaii_crossover_prob, allow_expression=False
    )
    args.nsgaii_crossover_eta = _parse_positive_float(parser, "--nsgaii-crossover-eta", args.nsgaii_crossover_eta, allow_zero=False)
    args.nsgaii_crossover_alpha = _parse_positive_float(parser, "--nsgaii-crossover-alpha", args.nsgaii_crossover_alpha, allow_zero=True)
    args.nsgaii_mutation_prob = _parse_probability_arg(parser, "--nsgaii-mutation-prob", args.nsgaii_mutation_prob, allow_expression=True)
    args.nsgaii_mutation_eta = _parse_positive_float(parser, "--nsgaii-mutation-eta", args.nsgaii_mutation_eta, allow_zero=False)
    args.nsgaii_mutation_perturbation = _parse_positive_float(
        parser, "--nsgaii-mutation-perturbation", args.nsgaii_mutation_perturbation, allow_zero=False
    )
    args.moead_mutation_prob = _parse_probability_arg(
        parser, "--moead-mutation-prob", getattr(args, "moead_mutation_prob", None), allow_expression=True
    )
    args.moead_crossover_prob = _parse_probability_arg(
        parser, "--moead-crossover-prob", getattr(args, "moead_crossover_prob", None), allow_expression=False
    )
    args.smsemoa_mutation_prob = _parse_probability_arg(
        parser, "--smsemoa-mutation-prob", getattr(args, "smsemoa_mutation_prob", None), allow_expression=True
    )
    args.smsemoa_crossover_prob = _parse_probability_arg(
        parser, "--smsemoa-crossover-prob", getattr(args, "smsemoa_crossover_prob", None), allow_expression=False
    )
    args.nsgaiii_mutation_prob = _parse_probability_arg(
        parser, "--nsga3-mutation-prob", getattr(args, "nsgaiii_mutation_prob", None), allow_expression=True
    )
    args.nsgaiii_crossover_prob = _parse_probability_arg(
        parser, "--nsga3-crossover-prob", getattr(args, "nsgaiii_crossover_prob", None), allow_expression=False
    )
    args.agemoea_crossover_prob = _parse_probability_arg(
        parser, "--agemoea-crossover-prob", getattr(args, "agemoea_crossover_prob", None), allow_expression=False
    )
    args.agemoea_mutation_prob = _parse_probability_arg(
        parser, "--agemoea-mutation-prob", getattr(args, "agemoea_mutation_prob", None), allow_expression=True
    )
    args.rvea_crossover_prob = _parse_probability_arg(
        parser, "--rvea-crossover-prob", getattr(args, "rvea_crossover_prob", None), allow_expression=False
    )
    args.rvea_mutation_prob = _parse_probability_arg(
        parser, "--rvea-mutation-prob", getattr(args, "rvea_mutation_prob", None), allow_expression=True
    )


def collect_nsgaii_variation_args(args: argparse.Namespace) -> dict[str, object] | None:
    variation = _variation_override(
        crossover=_operator_override(
            method=getattr(args, "nsgaii_crossover", None),
            prob=getattr(args, "nsgaii_crossover_prob", None),
            eta=getattr(args, "nsgaii_crossover_eta", None),
            alpha=getattr(args, "nsgaii_crossover_alpha", None),
        ),
        mutation=_operator_override(
            method=getattr(args, "nsgaii_mutation", None),
            prob=getattr(args, "nsgaii_mutation_prob", None),
            eta=getattr(args, "nsgaii_mutation_eta", None),
            perturbation=getattr(args, "nsgaii_mutation_perturbation", None),
        ),
    )
    repair = getattr(args, "nsgaii_repair", None)
    if repair is not None:
        if variation is None:
            variation = {}
        variation["repair"] = repair
    return variation


def _collect_generic_variation(args: argparse.Namespace, prefix: str) -> dict[str, object] | None:
    return _variation_override(
        crossover=_operator_override(
            method=getattr(args, f"{prefix}_crossover", None),
            prob=getattr(args, f"{prefix}_crossover_prob", None),
            eta=getattr(args, f"{prefix}_crossover_eta", None),
        ),
        mutation=_operator_override(
            method=getattr(args, f"{prefix}_mutation", None),
            prob=getattr(args, f"{prefix}_mutation_prob", None),
            eta=getattr(args, f"{prefix}_mutation_eta", None),
            perturbation=getattr(args, f"{prefix}_mutation_perturbation", None),
            step=getattr(args, f"{prefix}_mutation_step", None),
        ),
    )


def _collect_moead_variation(args: argparse.Namespace) -> dict[str, object] | None:
    """Collect MOEA/D variation args including the aggregation special case."""
    base = _collect_generic_variation(args, "moead")
    aggregation = getattr(args, "moead_aggregation", None)
    if aggregation is not None:
        if base is None:
            base = {}
        base["aggregation"] = aggregation
    return base


def _same_operator(first: object, second: object) -> bool:
    names = [str(name).strip().lower() for name in (first, second)]
    return _OPERATOR_SYNONYMS.get(names[0], names[0]) == _OPERATOR_SYNONYMS.get(names[1], names[1])


def _operator_with_options(written: object, collected: Mapping[str, object], given: Collection[str]) -> dict[str, object]:
    """The operator ``written`` in the config file with the command-line options on top.

    ``collected`` holds the values of the operator's options, which take the config's as their
    defaults, and ``given`` the names of those present on the command line. The parameters without
    an option come from ``written``. An option that names another operator starts it afresh: only
    the parameters given with it apply.
    """
    operator = dict(_as_block(written))
    name = operator.pop("name", None)
    if not operator.get("method") and name:
        operator["method"] = name
    if "method" in given and operator.get("method") and not _same_operator(collected["method"], operator["method"]):
        return {key: value for key, value in collected.items() if key in given}
    return {**operator, **collected}


def _given_fields(name: str, operator: str, given: Collection[str]) -> set[str]:
    """The fields of an operator of algorithm ``name`` that the command line sets, ``method`` for its name."""
    prefix = f"{name}_{operator}"
    return {"method" if dest == prefix else dest[len(prefix) + 1 :] for dest in given if dest.startswith(prefix)}


def _without_mutation_factor(block: Mapping[str, object]) -> dict[str, object]:
    """``block`` without the factors of its mutation probability, which take the place of ``prob`` when the run starts."""
    kept = {key: value for key, value in block.items() if key != "mutation_prob_factor"}
    mutation = _as_block(kept.get("mutation"))
    if mutation:
        kept["mutation"] = {key: value for key, value in mutation.items() if key not in ("prob_factor", "mutation_prob_factor")}
    return kept


def with_defaults_block(
    collected: dict[str, object] | None, defaults: Mapping[str, object], name: str, given: Collection[str]
) -> dict[str, object] | None:
    """The config's ``defaults.<name>`` block with the command-line options of the algorithm on top.

    ``collected`` holds the values of those options and ``given`` the destinations of the ones
    present on the command line (``moead_crossover_prob``).
    """
    block = defaults.get(name)
    if not isinstance(block, dict) or not block:
        return collected
    if f"{name}_mutation_prob" in given:
        block = _without_mutation_factor(block)
    options = dict(collected or {})
    for operator in ("crossover", "mutation"):
        values = options.get(operator)
        if block.get(operator) is not None and isinstance(values, dict):
            options[operator] = _operator_with_options(block[operator], values, _given_fields(name, operator, given))
    for operator in ("repair", "aggregation"):
        # Their only option is the name: the same one keeps the parameters that the block gives it.
        written = _as_block(block.get(operator))
        if operator in options and written and _same_operator(options[operator], written.get("method") or written.get("name")):
            del options[operator]
    return dict(merge_variation_overrides(block, options))


def _under_options(block: SpecBlock, collected: Mapping[str, object], name: str, given: Collection[str]) -> SpecBlock:
    """The block of algorithm ``name`` in ``problems.<problem>`` with the options present on the command line on top.

    An operator that an option replaces is left out: the run then takes it from the defaults and the options.
    """
    kept = _without_mutation_factor(block) if f"{name}_mutation_prob" in given else dict(block)
    for operator in ("crossover", "mutation", "repair", "aggregation"):
        fields = _given_fields(name, operator, given)
        if kept.get(operator) is None or not fields:
            continue
        written, option = _as_block(kept[operator]), _as_block(collected.get(operator))
        if "method" in fields and not _same_operator(option["method"], written.get("method") or written.get("name")):
            del kept[operator]
        elif fields != {"method"}:
            kept[operator] = {**written, **{field: option[field] for field in fields - {"method"}}}
    return kept


def problem_blocks_under_options(
    problem_overrides: ProblemOverrides, collected: Mapping[str, Mapping[str, object] | None], given: Collection[str]
) -> ProblemOverrides:
    """The ``problems.<name>`` blocks without the settings that the command line gives, which win over the file.

    ``collected`` maps each algorithm with operator options to their values, and ``given`` holds the
    destinations of the options present on the command line.
    """
    blocks: ProblemOverrides = {}
    for problem, block in problem_overrides.items():
        if not isinstance(block, dict):
            blocks[problem] = block
            continue
        kept = {key: value for key, value in block.items() if key not in given}
        for name, values in collected.items():
            own = kept.get(name)
            if isinstance(own, dict):
                kept[name] = _under_options(own, values or {}, name, given)
        blocks[problem] = kept
    return blocks


__all__ = [
    "_parse_probability_arg",
    "_parse_positive_float",
    "_normalize_operator_args",
    "collect_nsgaii_variation_args",
    "_collect_generic_variation",
    "_collect_moead_variation",
    "problem_blocks_under_options",
    "with_defaults_block",
]
