"""Worker processes of a coordinated execution, started and supervised by the process that owns the study."""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from . import errors as study_errors
from .coordination import request_cancellation
from .errors import StudyError, StudyInfrastructureError
from .journal_sync import Selection
from .loading import reload_study
from .models import Study
from .scheduler import Participation

if TYPE_CHECKING:
    from .execution import _ExecutionState
    from .operations import Start, _Ownership

WORKER_MODULE = "vamos.experiment.study.worker"
READY_SECONDS = 300.0
# The workers could not go on, but the study is intact: it stays running, and resume continues it.
RESUMABLE_WORKER_FAILURES = ("WORKER_START_FAILED", "WORKER_NO_PROGRESS")
SHUTDOWN_SECONDS = 30.0


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def package_directory() -> str:
    """The directory of the imported ``vamos`` package; a worker must import the same one."""
    return str(Path(__file__).resolve().parents[2])


class _Worker:
    """One worker process and the threads that read its protocol lines and forward its diagnostics."""

    def __init__(self, root: Path, owner_id: str) -> None:
        command = [sys.executable, "-m", WORKER_MODULE, "--study", str(root), "--owner", owner_id]
        options: dict[str, Any] = {}
        if sys.platform == "win32":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW  # No console, so Ctrl+C reaches only the owner.
        else:
            options["start_new_session"] = True
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_environment(), **options
        )
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.ready: dict[str, Any] | None = None
        self.report: dict[str, Any] | None = None
        self._readers = [
            threading.Thread(target=self._read, args=(self.process.stdout,), daemon=True),
            threading.Thread(target=_forward, args=(self.process.stderr,), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def _read(self, stream: IO[bytes] | None) -> None:
        if stream is None:
            return
        for line in stream:
            try:
                message = json.loads(line)
            except ValueError:
                continue  # Only protocol lines are JSON objects.
            if isinstance(message, dict):
                self.messages.put(message)

    def collect(self) -> None:
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                return
            if message.get("event") == "ready":
                self.ready = message
            elif message.get("event") == "exit":
                self.report = message

    def send(self, message: dict[str, Any]) -> None:
        stream = self.process.stdin
        if stream is None:
            return
        try:
            stream.write((json.dumps(message, sort_keys=True) + "\n").encode("utf-8"))
            stream.flush()
        except (OSError, ValueError):  # The worker ended; its exit report or return code says how.
            _logger().debug("Cannot send to a study worker.", exc_info=True)

    def close(self) -> None:
        stream = self.process.stdin
        if stream is not None:
            try:
                stream.close()
            except OSError:  # The worker ended and closed its end first.
                _logger().debug("Cannot close a study worker's input.", exc_info=True)

    def finish_reading(self) -> None:
        for reader in self._readers:
            reader.join(timeout=5.0)
        self.collect()


def _forward(stream: IO[bytes] | None) -> None:
    if stream is None:
        return
    for line in stream:
        try:
            sys.stderr.write(line.decode("utf-8", "replace"))
            sys.stderr.flush()
        except (OSError, ValueError):
            continue


def _environment() -> dict[str, str]:
    environment = dict(os.environ)
    source = Path(package_directory()).parent
    if source.name not in {"site-packages", "dist-packages"}:
        # A checkout imported through sys.path changes stays the one the workers import.
        paths = [str(source), *([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])]
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


class WorkerPool:
    """Up to N worker processes that take part in one execution."""

    def __init__(self, root: Path, owner_id: str, count: int) -> None:
        self.workers: list[_Worker] = []
        try:
            for _ in range(count):
                self.workers.append(_Worker(root, owner_id))
            self._await_ready()
        except BaseException:
            self.shutdown()
            raise

    def _await_ready(self) -> None:
        deadline = time.monotonic() + READY_SECONDS
        while True:
            for worker in self.workers:
                worker.collect()
                if worker.ready is None and worker.process.poll() is not None:
                    raise _start_failure(f"exit code {worker.process.returncode}")
                if worker.ready is not None and worker.ready.get("package") != package_directory():
                    raise _start_failure("a different VAMOS installation")
            if all(worker.ready is not None for worker in self.workers):
                return
            if time.monotonic() > deadline:
                raise _start_failure("no answer")
            time.sleep(0.05)

    def go(self, message: dict[str, Any]) -> None:
        for worker in self.workers:
            worker.send(message)

    def wait(self, on_interrupt: Callable[[], None]) -> list[dict[str, Any]]:
        """Wait until every worker ended and return their exit reports; Ctrl+C becomes a cancellation request."""
        stopping = False
        while True:
            try:
                for worker in self.workers:
                    worker.collect()
                if not stopping and any(worker.report is not None and worker.report.get("error") for worker in self.workers):
                    stopping = True  # A worker hit an infrastructure failure: the others finish their task and stop.
                    for worker in self.workers:
                        worker.send({"event": "stop"})
                if all(worker.process.poll() is not None for worker in self.workers):
                    break
                time.sleep(0.1)
            except KeyboardInterrupt:
                on_interrupt()
        reports = []
        for worker in self.workers:
            worker.finish_reading()
            reports.append(worker.report or {"event": "exit", "reason": "ended", "claims": 0, "error": None})
        return reports

    def shutdown(self) -> None:
        """End every worker: closing its input tells it the owner is gone, and one that lingers is killed."""
        for worker in self.workers:
            worker.close()
        deadline = time.monotonic() + SHUTDOWN_SECONDS
        for worker in self.workers:
            try:
                worker.process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait()
        for worker in self.workers:
            worker.finish_reading()
            for stream in (worker.process.stdout, worker.process.stderr):
                if stream is not None:
                    stream.close()


def run_with_workers(
    ownership: _Ownership,
    workers: int,
    current: Study,
    selection: Selection,
    start: Start,
    finalize: Callable[[_Ownership], Study],
) -> Study:
    """Start the workers, then the execution, wait for them, start more while work remains, and finalize."""
    root = ownership.participant.root
    owner = ownership.participant.worker_id
    pool = WorkerPool(root, owner, min(workers, len(selection.task_ids)))
    try:
        with ownership.participant.lock.held():
            latest = reload_study(ownership.snapshot)
            if latest.events[-1].file_sha256 != current.events[-1].file_sha256:
                return latest  # Another process cancelled the study while the workers started.
            ownership.state = start(latest, selection)
            ownership.participation = Participation(ownership.participant, ownership.state, latest, selection)
        participation = ownership.participation
        message = _go_message(ownership.state, selection)
        while True:
            claimed = participation.durable_claims()
            pool.go(message)
            reports = pool.wait(lambda: _request_cancellation(ownership))
            pool.shutdown()
            failure = next((report["error"] for report in reports if report.get("error")), None)
            if failure is not None:
                raise _worker_error(failure)
            remaining = participation.claimable_count()
            if remaining == 0:
                return finalize(ownership)
            # Progress is what the journal records: a killed worker reports nothing, yet its claim counts, and
            # the task it abandoned was recovered above. Every claim uses an attempt, so the rounds are finite.
            if participation.durable_claims() == claimed:
                raise StudyInfrastructureError(
                    operation=f"{ownership.operation} study",
                    reason="WORKER_NO_PROGRESS",
                    study_id=ownership.snapshot.study_id,
                    expected="worker processes that claim the remaining tasks",
                    actual={"remaining_tasks": remaining},
                    action="Inspect the workers' diagnostics on standard error, then resume the study.",
                )
            pool = WorkerPool(root, owner, min(workers, remaining))  # Workers ended early; their tasks were recovered.
    finally:
        pool.shutdown()


def _go_message(state: _ExecutionState, selection: Selection) -> dict[str, Any]:
    return {
        "event": "go",
        "execution_id": state.execution_id,
        "task_ids": sorted(selection.task_ids),
        "include_failed": selection.include_failed,
        "limits": asdict(state.limits),
        "run_limits": asdict(state.run_limits),
    }


def _request_cancellation(ownership: _Ownership) -> None:
    state = ownership.state
    if state is None:
        return
    with ownership.participant.lock.held():
        request_cancellation(state.root, state.execution_id, "PROCESS_INTERRUPTION")


def _start_failure(actual: str) -> StudyInfrastructureError:
    return StudyInfrastructureError(
        operation="start study workers",
        reason="WORKER_START_FAILED",
        expected="worker processes that import this VAMOS installation and answer",
        actual=actual,
        action="Run the study without workers, or check that this Python interpreter can import VAMOS.",
    )


def _worker_error(document: dict[str, Any]) -> StudyError:
    """Rebuild a worker's typed error in the owning process."""
    kind = getattr(study_errors, str(document.get("type")), None)
    if not isinstance(kind, type) or not issubclass(kind, StudyError):
        kind = StudyInfrastructureError

    def text(name: str) -> str | None:
        value = document.get(name)
        return None if value is None else str(value)

    return kind(
        operation=str(document.get("operation") or ""),
        reason=str(document.get("reason") or ""),
        expected=document.get("expected"),
        actual=document.get("actual"),
        action=str(document.get("action") or ""),
        document_role=text("document_role"),
        field=text("field"),
        path=text("path"),
        entity_id=text("entity_id"),
        study_id=text("study_id"),
        task_id=text("task_id"),
        attempt_id=text("attempt_id"),
        current_state=text("current_state"),
        expected_state=text("expected_state"),
        objective_evaluation_began=bool(document.get("objective_evaluation_began")),
        canonical_run_published=bool(document.get("canonical_run_published")),
        published=bool(document.get("published")),
    )


__all__ = ["READY_SECONDS", "WORKER_MODULE", "WorkerPool", "package_directory", "run_with_workers"]
