"""
CLI argument parsing and validation helpers.
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, cast

from vamos.engine.config.spec import ProblemOverrides, allowed_override_keys, validate_experiment_spec
from vamos.experiment.experiment_config import ExperimentConfig

from .args import build_parser, build_pre_parser
from .args_algorithms import _as_block
from .common import _collect_generic_variation, collect_nsgaii_variation_args
from .loaders import load_spec_defaults
from .spec_args import SpecArgumentParser, parser_spec_keys
from .validation import finalize_args

# Algorithms whose ``defaults.<name>`` block sets command-line options, and their operator sub-blocks.
_OPTION_BLOCKS = ("nsgaii", "moead", "smsemoa", "nsgaiii", "agemoea", "rvea")
_OPERATOR_BLOCKS = ("crossover", "mutation")


def config_file_keys(parser: argparse.ArgumentParser) -> set[str]:
    """The keys that a config file accepts in ``defaults`` and in a problem block."""
    return allowed_override_keys(parser_spec_keys(parser) | {field.name for field in dataclasses.fields(ExperimentConfig)})


def _config_key_path(dest: str, spec_keys: set[str]) -> tuple[str, ...] | None:
    """Path under ``defaults`` of the config key that sets option ``dest``, if a config key can set it.

    ``max_evaluations`` -> ``(max_evaluations,)``; ``nsgaii_crossover_prob`` -> ``(nsgaii, crossover, prob)``;
    ``nsgaii_crossover`` -> ``(nsgaii, crossover, method)``; ``moead_aggregation`` -> ``(moead, aggregation)``.
    """
    if dest in spec_keys:
        return (dest,)
    block, _, rest = dest.partition("_")
    if block not in _OPTION_BLOCKS or not rest:
        return None
    operator, _, field = rest.partition("_")
    if operator in _OPERATOR_BLOCKS:
        return (block, operator, field or "method")
    return (block, rest)


def _sets_key(defaults: Mapping[str, object], path: tuple[str, ...]) -> bool:
    node: object = defaults
    for part in path:
        block = _as_block(node)
        if part not in block:
            return False
        node = block[part]
    return True


def _config_keys(parser: argparse.ArgumentParser, args: argparse.Namespace, defaults: Mapping[str, object]) -> dict[str, str]:
    """Map each option whose value comes from the config file to its config key.

    An option keeps the config value as its parser default, so a value the command line changed is left out.
    """
    spec_keys = parser_spec_keys(parser)
    keys: dict[str, str] = {}
    for action in parser._actions:
        path = _config_key_path(action.dest, spec_keys) if action.option_strings else None
        if path is None or not _sets_key(defaults, path):
            continue
        if getattr(args, action.dest, None) == parser.get_default(action.dest):
            keys[action.option_strings[0]] = "defaults." + ".".join(path)
    return keys


# Options whose config value the run lower-cases, so the check ignores its case.
_CASE_INSENSITIVE_CHOICES = ("engine", "eval_strategy")


def _check_choice(parser: argparse.ArgumentParser, action: argparse.Action, value: object, where: str) -> None:
    if value is None or action.choices is None or value in action.choices:
        return
    if action.dest in _CASE_INSENSITIVE_CHOICES and isinstance(value, str) and value.lower() in action.choices:
        return
    parser.error(f"{where}: invalid choice: {value!r} (choose from {', '.join(map(repr, action.choices))})")


def _check_config_choices(parser: SpecArgumentParser, args: argparse.Namespace, problem_overrides: ProblemOverrides) -> None:
    """Reject a config value outside the choices of its option, as the command line does.

    argparse checks the choices of a command-line value only; a config value becomes the option's
    default and skips that check. ``engine`` and ``eval_strategy`` match in any case, as the run
    accepts them. Null is not checked: it is the default of options such as ``engine``, and a null
    ``algorithm`` or ``engine`` in a problem block keeps the value in effect. Operator blocks may
    name operators that the command-line options do not offer, and ``problem`` has its own check,
    which suggests the closest names.
    """
    spec_keys = parser_spec_keys(parser) - {"problem"}
    for action in parser._actions:
        if action.choices is None or action.dest not in spec_keys:
            continue
        flag = action.option_strings[0]
        if flag in parser.config_keys:
            # The error names the config key that set the option.
            _check_choice(parser, action, getattr(args, action.dest), f"argument {flag}")
        for problem, overrides in problem_overrides.items():
            if overrides is not None and action.dest in overrides:
                _check_choice(parser, action, overrides[action.dest], f"problems.{problem}.{action.dest}")


def _config_value(parser: argparse.ArgumentParser, action: argparse.Action, value: object, where: str) -> object:
    """``value``, from the config, as the option of ``action`` takes it; the parser's error when it cannot."""
    if value is None:
        return None
    if action.type in (int, float):
        kind = "an integer" if action.type is int else "a number"
        try:
            number = action.type(cast(Any, value))
        except (TypeError, ValueError, OverflowError):
            parser.error(f"{where}: must be {kind}, got {value!r}.")
        if isinstance(value, bool) or (isinstance(value, float) and number != value):
            parser.error(f"{where}: must be {kind}, got {value!r}.")
        return number
    if action.dest == "problem":
        single = isinstance(value, str)
    else:
        # An option with choices rejects the value next, with an error that lists them.
        single = action.choices is not None or action.nargs is not None or not isinstance(value, (list, dict))
    if not single:
        parser.error(f"{where}: must be a single text value, got {value!r}.")
    return value


def _apply_config_types(parser: SpecArgumentParser, args: argparse.Namespace, problem_overrides: ProblemOverrides) -> None:
    """Take each config value with the type of its option, or reject it, as the command line does.

    argparse converts the text of an option, and the text that ``defaults`` gives. A list, a mapping, a Boolean or
    a fraction, and every value of a problem block, would otherwise reach the run as the file has them.
    """
    spec_keys = parser_spec_keys(parser)
    for action in parser._actions:
        if action.dest not in spec_keys:
            continue
        flag = action.option_strings[0]
        if flag in parser.config_keys:
            setattr(args, action.dest, _config_value(parser, action, getattr(args, action.dest), f"argument {flag}"))
        for problem, overrides in problem_overrides.items():
            if overrides is not None and action.dest in overrides:
                overrides[action.dest] = _config_value(parser, action, overrides[action.dest], f"problems.{problem}.{action.dest}")


def _given_options(parser: argparse.ArgumentParser, argv: Sequence[str]) -> frozenset[str]:
    """Destinations of the options present in ``argv``, also when they repeat their default."""
    # argparse leaves a destination that the namespace already has, so only the options present replace the mark.
    not_given = object()
    marked = argparse.Namespace(**{action.dest: not_given for action in parser._actions})
    return frozenset(dest for dest, value in vars(parser.parse_args(argv, marked)).items() if value is not not_given)


# Config-file aware parser.
def parse_args(default_config: ExperimentConfig, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and finalize the arguments of a standard ``vamos`` run.

    With ``--validate-config`` the returned namespace has ``validate_config`` set; the caller then
    runs the pre-run checks instead of the experiment.
    """
    pre_parser = build_pre_parser()
    pre_args, remaining = pre_parser.parse_known_args(argv)

    if getattr(pre_args, "validate_config", False) and not getattr(pre_args, "config", None):
        pre_parser.error("--validate-config requires --config.")

    try:
        spec_defaults = load_spec_defaults(pre_args.config)
    except Exception as exc:
        pre_parser.error(str(exc))
    parser = build_parser(
        default_config=default_config,
        pre_parser=pre_parser,
        spec_defaults=spec_defaults,
    )
    if pre_args.config:
        try:
            validate_experiment_spec(spec_defaults.spec, allowed_overrides=config_file_keys(parser))
        except Exception as exc:
            pre_parser.error(str(exc))
    args = parser.parse_args(remaining)
    args.validate_config = bool(getattr(pre_args, "validate_config", False))
    if pre_args.config:
        parser.config_keys = _config_keys(parser, args, spec_defaults.experiment_defaults)
        _apply_config_types(parser, args, spec_defaults.problem_overrides)
        _check_config_choices(parser, args, spec_defaults.problem_overrides)
    return finalize_args(
        parser,
        args,
        spec_defaults=spec_defaults,
        given=_given_options(parser, remaining),
    )


__all__ = ["config_file_keys", "parse_args", "collect_nsgaii_variation_args", "_collect_generic_variation"]
