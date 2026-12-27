"""A worker process of a coordinated study execution, run as ``python -m vamos.experiment.study.worker``.

The process that owns the study starts it, sends the execution to join on standard input, and reads one JSON
object per line on standard output: ``ready`` once VAMOS is imported, and ``exit`` with the reason it stopped.
The worker claims and runs tasks until none is claimable, the execution is cancelled, or the owner ends; it never
finalizes the study. When its standard input closes, the owner has ended: the worker waits until no commit of
its own is in progress and ends at once, as a killed process would, so the next ``resume`` recovers its task.
"""

from __future__ import annotations

import _thread
import argparse
import json
import logging
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from vamos.experiment.artifacts.compatibility import reuse_current_environment
from vamos.experiment.artifacts.models import LoadLimits

from .coordination import Participant, pending_cancellation, worker_alive
from .errors import StudyError, StudyInfrastructureError
from .journal_sync import Selection
from .limits import StudyLoadLimits
from .loading import load_study
from .scheduler import Participation, participate, state_from_study
from .workers import package_directory

OWNER_ENDED_EXIT_CODE = 3


class _OwnerChannel:
    """Lines from the owner on standard input, read from the descriptor itself.

    A daemon thread blocked in a buffered read would keep the stream's lock at interpreter shutdown.

    The channel keeps the pipe to itself and leaves the null device as standard input. A program that a task starts
    inherits standard input: with the pipe, it could take the owner's messages, and on Windows it waited for this read.
    """

    def __init__(self) -> None:
        self._pending = b""
        self._descriptor = os.dup(0)  # The programs that a task starts do not inherit it.
        with open(os.devnull, "rb") as nothing:
            os.dup2(nothing.fileno(), 0)

    def readline(self) -> bytes:
        while b"\n" not in self._pending:
            chunk = os.read(self._descriptor, 65536)
            if not chunk:
                line, self._pending = self._pending, b""
                return line
            self._pending += chunk
        line, _, self._pending = self._pending.partition(b"\n")
        return line + b"\n"


class _Control:
    """Follow the owner's messages and the execution's cancellation request."""

    def __init__(self, participant: Participant, execution_id: str, channel: _OwnerChannel) -> None:
        self.participant = participant
        self.execution_id = execution_id
        self.channel = channel
        self.participation: Participation | None = None
        self._finished = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._read_owner, name="vamos-study-owner", daemon=True).start()
        threading.Thread(target=self._watch_cancellation, name="vamos-study-cancel", daemon=True).start()

    def finish(self) -> None:
        self._finished.set()

    def _read_owner(self) -> None:
        while line := self.channel.readline():
            if b'"stop"' in line and self.participation is not None:
                self.participation.stopping = True  # Finish the task in progress, then claim no other.
        # The owner ended. Stop between two commits, never inside one, and write nothing more.
        self.participant.lock.quiesce()
        os._exit(OWNER_ENDED_EXIT_CODE)

    def _watch_cancellation(self) -> None:
        while not self._finished.wait(0.25):
            if pending_cancellation(self.participant.root, self.execution_id) is not None:
                # Cancel the task in progress now rather than after its optimization. An algorithm that handles
                # SIGINT itself returns early instead, and the request discards that partial result.
                if not self._finished.is_set():
                    _thread.interrupt_main()
                return


def _send(stream: IO[str], message: dict[str, Any]) -> None:
    try:
        stream.write(json.dumps(message, sort_keys=True, default=str) + "\n")
        stream.flush()
    except (OSError, ValueError):  # The owner ended; its own exit report says so.
        logging.getLogger(__name__).debug("Cannot report to the owning process.", exc_info=True)


def _work(participant: Participant, owner_id: str, go: dict[str, Any], control: _Control) -> dict[str, Any]:
    root = participant.root
    limits = StudyLoadLimits(**go["limits"])
    run_limits = LoadLimits(**go["run_limits"])
    with participant.lock.held():
        if not worker_alive(root, owner_id):
            return {"reason": "owner_ended"}
        study = load_study(root, limits=limits, run_limits=run_limits)
        if study.status != "running" or study.manifest.execution_id != go["execution_id"]:
            return {"reason": "not_running"}
        participant.register()
    selection = Selection(frozenset(str(task_id) for task_id in go["task_ids"]), bool(go["include_failed"]))
    participation = Participation(participant, state_from_study(study), study, selection)
    control.participation = participation
    try:
        reason = participate(participation)
    except KeyboardInterrupt:
        participation.cancel_own("PROCESS_INTERRUPTION")
        reason = "cancelled"
    return {"reason": reason, "claims": participation.claims}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vamos.experiment.study.worker")
    parser.add_argument("--study", required=True, help="Study directory.")
    parser.add_argument("--owner", required=True, help="Worker UUID of the process that owns the execution.")
    args = parser.parse_args(argv)
    protocol = sys.stdout
    sys.stdout = sys.stderr  # Anything else printed reaches the owner's standard error.
    root = Path(args.study).resolve()
    participant = Participant(root)
    _send(protocol, {"event": "ready", "worker_id": participant.worker_id, "package": package_directory()})
    channel = _OwnerChannel()
    line = channel.readline()
    if not line:
        return 0
    go = json.loads(line)
    control = _Control(participant, str(go["execution_id"]), channel)
    control.start()
    report: dict[str, Any] = {"event": "exit", "reason": "exhausted", "claims": 0, "error": None}
    try:
        with reuse_current_environment():
            report.update(_work(participant, args.owner, go, control))
    except KeyboardInterrupt:
        report["reason"] = "interrupted"
    except StudyError as exc:
        report["error"] = {"type": type(exc).__name__, **exc.as_dict()}
    except Exception as exc:
        error = StudyInfrastructureError(
            operation="run study worker",
            reason="STUDY_EXECUTION_INTERRUPTED",
            expected="durable study execution or explicit terminal task failure",
            actual=type(exc).__name__,
            action="Load the study to inspect authoritative journal state.",
        )
        report["error"] = {"type": "StudyInfrastructureError", **error.as_dict()}
    finally:
        control.finish()
        participant.close()
    _send(protocol, report)
    return 1 if report["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
