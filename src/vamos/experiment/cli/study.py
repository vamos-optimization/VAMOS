"""Thin parser and renderer for the canonical durable-study CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from vamos.experiment.artifacts.models import deep_thaw

from .study_command import Operation, StudyCommandRequest, StudyCommandResult, execute_study_command
from .study_summary_output import SummaryFormat


def study_main(argv: Sequence[str] | None = None) -> None:
    """Parse, delegate, and render the ``vamos study`` command group."""
    request = _request(_parser().parse_args(argv))
    result = execute_study_command(request)
    if request.json_output:
        print(json.dumps(result.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
        _print_warnings(result)
    else:
        _render_human(result)
    if result.exit_code:
        raise SystemExit(result.exit_code)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vamos study", description="Plan, create, run, inspect, resume, retry, cancel, summarize, split, and merge durable studies."
    )
    commands = parser.add_subparsers(dest="study_command", required=True)

    plan = commands.add_parser("plan", help="Resolve a StudySpec without writing or executing.")
    plan.add_argument("config", help="Path to a StudySpec JSON object.")
    plan.add_argument("--output", help="Proposed study directory to inspect without reserving it.")
    _json_argument(plan)

    create = commands.add_parser("create", help="Atomically create a canonical study without executing it.")
    create.add_argument("config", help="Path to a StudySpec JSON object.")
    create.add_argument("--output", required=True, help="Absent destination for the canonical study.")
    _json_argument(create)

    run = commands.add_parser("run", help="Run a newly created study.")
    run.add_argument("study_dir", help="Canonical StudyManifest root.")
    _workers_argument(run)
    _json_argument(run)

    inspect = commands.add_parser("inspect", help="Inspect verified canonical state without writing.")
    inspect.add_argument("study_dir", help="Canonical StudyManifest root.")
    _json_argument(inspect)

    resume = commands.add_parser("resume", help="Reconcile and resume eligible unfinished work.")
    resume.add_argument("study_dir", help="Canonical StudyManifest root.")
    resume.add_argument("--retry-failed", action="store_true", help="Explicitly include eligible failed tasks.")
    _workers_argument(resume)
    _json_argument(resume)

    retry = commands.add_parser("retry", help="Explicitly retry eligible failed tasks.")
    retry.add_argument("study_dir", help="Canonical StudyManifest root.")
    retry.add_argument("--failed", action="store_true", required=True, help="Select retryable failed tasks only.")
    _workers_argument(retry)
    _json_argument(retry)

    cancel = commands.add_parser("cancel", help="Cancel a study, or ask the process that runs it to cancel it (experimental).")
    cancel.add_argument("study_dir", help="Canonical StudyManifest root.")
    _json_argument(cancel)

    summarize = commands.add_parser("summarize", help="Project one derived row per canonical task.")
    summarize.add_argument("study_dir", help="Canonical StudyManifest root.")
    summarize.add_argument(
        "--format", choices=("json", "csv"), default="json", dest="summary_format", help="Explicit output format (default: json)."
    )
    summarize.add_argument("--output", help="Absent explicit derived-output path; omitted means no write.")
    _json_argument(summarize)

    split = commands.add_parser("split", help="Make a study in parts that run apart, such as the jobs of an array (experimental).")
    split.add_argument("config", help="Path to a StudySpec JSON object.")
    split.add_argument("--parts", type=_positive_integer, required=True, metavar="N", help="Number of parts, at most one per task.")
    split.add_argument("--output", required=True, help="Absent directory for the parts, part-1 to part-N.")
    _json_argument(split)

    merge = commands.add_parser("merge", help="Join the finished parts of a split study in one study (experimental).")
    merge.add_argument("part_dirs", nargs="+", metavar="part_dir", help="A part, or the directory of vamos study split with all of them.")
    merge.add_argument("--output", required=True, help="Absent destination for the merged study.")
    _json_argument(merge)
    return parser


def _workers_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=_positive_integer,
        metavar="N",
        help="Run up to N tasks at a time, each in a worker process of its own (experimental; "
        "default: one task at a time in this process).",
    )


def _positive_integer(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit one vamos.study-command-result/1 JSON document.")


def _request(args: argparse.Namespace) -> StudyCommandRequest:
    operation = cast(Operation, args.study_command)
    config = Path(args.config) if hasattr(args, "config") else None
    study_dir = Path(args.study_dir) if hasattr(args, "study_dir") else None
    output = Path(args.output) if getattr(args, "output", None) is not None else None
    return StudyCommandRequest(
        operation=operation,
        config=config,
        study_dir=study_dir,
        output=output,
        json_output=bool(args.json_output),
        retry_failed=bool(getattr(args, "retry_failed", False)),
        failed_only=bool(getattr(args, "failed", True)),
        summary_format=cast(SummaryFormat, getattr(args, "summary_format", "json")),
        workers=getattr(args, "workers", None),
        parts=getattr(args, "parts", 1),
        part_dirs=tuple(Path(item) for item in getattr(args, "part_dirs", ())),
    )


def _render_human(result: StudyCommandResult) -> None:
    if result.errors:
        for error in result.errors:
            print(f"Error [{error.get('category', 'study')}]: {error.get('reason', 'UNKNOWN')}", file=sys.stderr)
            # The field and the value that the JSON error carries.
            if error.get("field"):
                print(f"Field: {error['field']}", file=sys.stderr)
            if error.get("actual") is not None:
                print(f"Received: {_plain(error['actual'])} (expected {_plain(error.get('expected'))})", file=sys.stderr)
            action = error.get("action")
            if action:
                print(f"Next: {action}", file=sys.stderr)
        return
    payload = result.payload
    print(f"Study {result.operation}: {result.status}")
    if "parts" in payload:
        print(f"Directory: {payload['output']}")
        for part in payload["parts"]:
            print(f"{part['part']}: {part['tasks']} {'task' if part['tasks'] == 1 else 'tasks'}")
    else:
        print(f"Study ID: {result.study_id or '-'}")
        print(f"Plan ID: {result.plan_id or '-'}")
    if "study_root" in payload:
        print(f"Study root: {payload['study_root']}")
    print(f"Canonical state changed: {'yes' if result.changed else 'no'}")
    if "execution_began" in payload:
        print(f"Execution began: {'yes' if payload['execution_began'] else 'no'}")
    if payload.get("cancellation_requested"):
        print("Cancellation requested: the process that runs the study cancels it at its next safe point.")
    _render_counts(payload)
    _render_summary(payload)
    for action in result.next_actions if result.text_next_actions is None else result.text_next_actions:
        print(f"Next: {action}")
    _print_warnings(result)


def _print_warnings(result: StudyCommandResult) -> None:
    for warning in (*result.warnings, *result.text_warnings):
        print(f"Warning: {warning}", file=sys.stderr)


def _plain(value: object) -> str:
    """A diagnostic value as JSON text; the result's frozen mappings and tuples become objects and lists."""
    return json.dumps(deep_thaw(value), sort_keys=True, default=str)


def _render_counts(payload: Mapping[str, Any]) -> None:
    report = payload.get("report")
    if not isinstance(report, Mapping):
        return
    counts = report.get("counts")
    if not isinstance(counts, Mapping):
        return
    policy = report.get("policy")
    if isinstance(policy, Mapping):
        print(f"Policy: on_error={policy.get('on_error', '-')}, max_attempts_per_task={policy.get('max_attempts_per_task', '-')}")
    ordered = ("tasks", "pending", "running", "succeeded", "failed", "interrupted", "cancelled", "skipped")
    print("Counts: " + ", ".join(f"{key}={counts.get(key, 0)}" for key in ordered))


def _render_summary(payload: Mapping[str, Any]) -> None:
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        return
    rows = summary.get("rows")
    # The payload is frozen, so its lists arrive as tuples.
    if not isinstance(rows, Sequence) or isinstance(rows, str):
        return
    print("Tasks:")
    print("index  state       problem  algorithm  seed  evaluations")
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        values = (
            item.get("plan_index", "-"),
            item.get("state", "-"),
            item.get("problem_id", "-") or "-",
            item.get("algorithm_id", "-") or "-",
            item.get("seed", "-") if item.get("seed") is not None else "-",
            item.get("evaluations", "-") if item.get("evaluations") is not None else "-",
        )
        print(f"{values[0]!s:>5}  {values[1]!s:<10}  {values[2]!s:<7}  {values[3]!s:<9}  {values[4]!s:>4}  {values[5]}")


__all__ = ["study_main"]
