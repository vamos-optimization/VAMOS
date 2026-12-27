"""Operational coordination of one study on one host: the study lock, worker liveness, and cancellation requests.

Every file here lives below ``coordination/``. None of them is canonical study state: none enters a hash, and
loading, inspection, and summaries never read them. They rely on operating-system advisory file locks on a local
filesystem, which the system releases when the process that holds them ends, however it ends.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .commits import commit_section, now_utc
from .errors import StudyInfrastructureError, StudyLockedError, UnsafeStudyPathError
from .identity import new_uuid4
from .serialization import stored_document_bytes
from .writing import write_bytes_atomic

COORDINATION = "coordination"
LOCK_EXPIRY_SECONDS = 30.0
_RENEW_SECONDS = 5.0
# Windows byte-range locks are mandatory, so the locked byte lies far beyond the lock record that waiters read.
_LOCK_OFFSET = 1 << 30
_UUID_LENGTH = 36

if sys.platform == "win32":
    import msvcrt

    def _try_lock(descriptor: int) -> bool:
        os.lseek(descriptor, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EDEADLOCK}:
                return False
            raise
        return True

    def _unlock(descriptor: int) -> None:
        os.lseek(descriptor, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(descriptor: int) -> bool:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def coordination_path(root: Path, *parts: str) -> Path:
    """A path below ``coordination/``, refusing a symbolic link or junction anywhere between the study root and it."""
    current = root / COORDINATION
    for part in ("", *parts):
        if part:
            current = current / part
        if current.is_symlink() or _is_junction(current):
            raise UnsafeStudyPathError(
                operation="coordinate study",
                reason="UNSAFE_PATH",
                path=current.relative_to(root).as_posix(),
                expected="a directory or file inside the study root",
                actual="symbolic link or junction",
                action="Remove the link; coordination files are written only inside the study root.",
            )
    return current


def _is_junction(path: Path) -> bool:
    """Whether ``path`` is a Windows junction, a link that ``is_symlink()`` does not report."""
    if sys.platform != "win32":  # Junctions, and the constant of their reparse tag, exist only on Windows.
        return False
    try:
        tag = getattr(os.lstat(path), "st_reparse_tag", 0)
    except OSError:
        return False
    return bool(tag == stat.IO_REPARSE_TAG_MOUNT_POINT)


def _open(path: Path, *, create: bool) -> int:
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | (os.O_CREAT if create else 0)
    return os.open(path, flags, 0o644)


def _unsupported(path: Path, exc: OSError) -> StudyInfrastructureError:
    return StudyInfrastructureError(
        operation="coordinate study",
        reason="COORDINATION_UNSUPPORTED",
        path=path.name,
        expected="advisory file locks on a local filesystem",
        actual=type(exc).__name__,
        action="Keep the study on a local filesystem of this host; network filesystems are not supported.",
    )


class StudyLock:
    """The short study lock on ``coordination/study.lock``.

    One process holds it at a time, while it allocates event sequences, commits checkpoints, claims tasks or
    writes coordination files; optimization never holds it. It is reentrant within this object, and the threads
    of one process that share the object take turns. The file records the holder's worker UUID, a random token,
    and acquisition and expiry timestamps; a background thread renews the expiry while the lock is held. A waiter
    never breaks the lock: the system releases it when its holder ends, and a waiter gives up with
    ``StudyLockedError`` only when the holder kept it past its expiry without renewing, as a suspended process does.
    """

    def __init__(self, root: Path, worker_id: str) -> None:
        self.root = root
        self.worker_id = worker_id
        self._mutex = threading.RLock()
        self._record_mutex = threading.Lock()
        self._depth = 0
        self._descriptor: int | None = None
        self._token = ""
        self._acquired_at = ""
        self._renewer: threading.Thread | None = None

    @contextmanager
    def held(self) -> Iterator[None]:
        with self._mutex:
            if self._depth == 0:
                self._acquire()
            self._depth += 1
            try:
                # Ctrl+C and the Studio stop take effect once the lock is free, never while it is held.
                with commit_section():
                    yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    with commit_section():
                        self._release()

    @property
    def is_held(self) -> bool:
        return self._descriptor is not None

    def quiesce(self) -> None:
        """Wait until no thread of this process holds the lock, and keep every thread from taking it again.

        A worker whose owner ended calls this before it ends, so it never ends inside a commit.
        """
        self._mutex.acquire()

    def _acquire(self) -> None:
        path = coordination_path(self.root, "study.lock")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = _open(path, create=True)
        except OSError as exc:
            raise _unsupported(path, exc) from exc
        started = time.monotonic()
        delay = 0.001
        acquired = False
        try:
            while True:
                with commit_section():
                    acquired = _try_lock(descriptor)
                    if acquired:
                        self._hold(descriptor)
                        return
                if time.monotonic() - started > LOCK_EXPIRY_SECONDS and _record_expired(path):
                    raise StudyLockedError(
                        operation="acquire the study lock",
                        reason="STUDY_LOCK_EXPIRED",
                        path="coordination/study.lock",
                        expected=f"a holder that renews the lock within {LOCK_EXPIRY_SECONDS:g} seconds",
                        actual="the holder keeps the lock past its expiry",
                        action="Another process holds the study lock without renewing it; it may be suspended. "
                        "End or resume that process, then try again.",
                    )
                time.sleep(delay)
                delay = min(2.0 * delay, 0.05)
        except BaseException as exc:
            if not acquired:
                os.close(descriptor)
            elif self._descriptor == descriptor:
                self._release()  # The record could not be written; the lock is not handed out.
            if isinstance(exc, OSError):
                raise _unsupported(path, exc) from exc
            raise

    def _hold(self, descriptor: int) -> None:
        with self._record_mutex:
            self._descriptor = descriptor
            self._token = new_uuid4()
            self._acquired_at = now_utc()
            if self._renewer is None:
                self._renewer = threading.Thread(target=self._renew, name="vamos-study-lock", daemon=True)
                self._renewer.start()
        self._write_record()

    def _release(self) -> None:
        with self._record_mutex:
            descriptor = self._descriptor
            self._descriptor = None
        if descriptor is None:
            return
        try:
            _unlock(descriptor)
        finally:
            os.close(descriptor)

    def _write_record(self) -> None:
        with self._record_mutex:
            descriptor = self._descriptor
            if descriptor is None:
                return
            expires = datetime.now(UTC) + timedelta(seconds=LOCK_EXPIRY_SECONDS)
            record = {
                "document_type": "vamos.study-lock",
                "schema_version": "1.0.0",
                "worker_id": self.worker_id,
                "token": self._token,
                "acquired_at": self._acquired_at,
                "expires_at": expires.isoformat().replace("+00:00", "Z"),
            }
            payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.write(descriptor, payload)
            os.ftruncate(descriptor, len(payload))

    def _renew(self) -> None:
        """Renew the expiry every few seconds while the lock is held; end after an idle period."""
        while True:
            time.sleep(_RENEW_SECONDS)
            with self._record_mutex:
                if self._descriptor is None:
                    self._renewer = None
                    return
            try:
                self._write_record()
            except OSError:  # A missed renewal only ages the record; the next one retries.
                continue


def _record_expired(path: Path) -> bool:
    try:
        record = json.loads(path.read_bytes())
        expires = datetime.fromisoformat(str(record["expires_at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False  # A record being rewritten reads as unexpired.
    return expires < datetime.now(UTC)


class Participant:
    """One process's identity in a coordinated study: a worker UUID, its liveness lock, and the study lock.

    While registered, the participant holds an advisory lock on ``coordination/workers/<worker-id>.lock``. Other
    processes test that lock to tell a live worker from one that ended, so a lease whose holder ended can be
    recovered at once instead of after its expiry.
    """

    def __init__(self, root: Path, worker_id: str | None = None) -> None:
        self.root = root
        self.worker_id = worker_id or new_uuid4()
        self.lock = StudyLock(root, self.worker_id)
        self._descriptor: int | None = None

    @property
    def registered(self) -> bool:
        return self._descriptor is not None

    def register(self) -> None:
        """Publish this worker's liveness lock; the caller holds the study lock."""
        if self._descriptor is not None:
            return
        directory = coordination_path(self.root, "workers")
        _remove_ended_workers(directory)
        path = directory / f"{self.worker_id}.lock"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            descriptor = _open(path, create=True)
        except OSError as exc:
            raise _unsupported(path, exc) from exc
        with commit_section():
            if not _try_lock(descriptor):
                os.close(descriptor)
                raise AssertionError("a new worker liveness file is already locked")
            self._descriptor = descriptor

    def close(self) -> None:
        """Release the liveness lock and delete its file; nothing else is written."""
        with commit_section():
            descriptor = self._descriptor
            self._descriptor = None
        if descriptor is None:
            return
        try:
            _unlock(descriptor)
        except OSError:  # Closing the descriptor releases the lock as well.
            _logger().debug("Cannot unlock the liveness file; closing it releases the lock.", exc_info=True)
        os.close(descriptor)
        try:
            (self.root / COORDINATION / "workers" / f"{self.worker_id}.lock").unlink(missing_ok=True)
        except OSError:  # Another process is testing it; any later participant removes it.
            _logger().debug("Cannot delete the liveness file; a later participant removes it.", exc_info=True)


def worker_alive(root: Path, worker_id: str) -> bool:
    """Whether the worker ``worker_id`` still holds its liveness lock."""
    if len(worker_id) != _UUID_LENGTH or not all(char in "0123456789abcdef-" for char in worker_id):
        return False
    path = root / COORDINATION / "workers" / f"{worker_id}.lock"
    try:
        descriptor = _open(path, create=False)
    except FileNotFoundError:
        return False
    except OSError:
        return True  # The owner is deleting it, or the file is unreadable: assume the worker lives.
    try:
        if _try_lock(descriptor):
            _unlock(descriptor)
            return False
        return True
    except OSError:
        return True
    finally:
        os.close(descriptor)


def live_workers(root: Path, *, exclude: str | None = None) -> list[str]:
    """The UUIDs of the workers that hold their liveness lock, except ``exclude``."""
    directory = root / COORDINATION / "workers"
    try:
        names = sorted(entry.name for entry in directory.iterdir())
    except FileNotFoundError:
        return []
    workers = [name.removesuffix(".lock") for name in names if name.endswith(".lock")]
    return [worker for worker in workers if worker != exclude and worker_alive(root, worker)]


def _remove_ended_workers(directory: Path) -> None:
    """Delete the liveness files of ended workers; the caller holds the study lock, under which workers register."""
    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        name = entry.name.removesuffix(".lock")
        if entry.name.endswith(".lock") and not entry.is_symlink() and not worker_alive(directory.parent.parent, name):
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                continue


@dataclass(frozen=True, slots=True)
class CancellationRequest:
    """A durable request to cancel one execution of a study, honored by every process taking part in it."""

    execution_id: str
    code: str
    requested_at: str


def request_cancellation(root: Path, execution_id: str, code: str) -> CancellationRequest:
    """Record a cancellation request for ``execution_id`` unless one is pending; the caller holds the study lock."""
    pending = pending_cancellation(root, execution_id)
    if pending is not None:
        return pending
    request = CancellationRequest(execution_id=execution_id, code=code, requested_at=now_utc())
    document = {
        "document_type": "vamos.study-cancellation-request",
        "schema_version": "1.0.0",
        "execution_id": request.execution_id,
        "code": request.code,
        "requested_at": request.requested_at,
    }
    path = coordination_path(root, "cancel.json")
    write_bytes_atomic(path, stored_document_bytes(document))
    return request


def pending_cancellation(root: Path, execution_id: str | None) -> CancellationRequest | None:
    """The cancellation request for ``execution_id``, if one is recorded."""
    path = root / COORDINATION / "cancel.json"
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        payload = b""
    try:
        document = json.loads(payload)
        request = CancellationRequest(str(document["execution_id"]), str(document["code"]), str(document["requested_at"]))
    except (ValueError, KeyError, TypeError):
        # Writes are atomic, so an unreadable request was damaged; it still asks for cancellation.
        return CancellationRequest(execution_id or "", "USER_CANCELLATION", "")
    return request if execution_id is not None and request.execution_id == execution_id else None


def clear_cancellation(root: Path) -> None:
    """Delete the cancellation request once a cancellation committed or its execution ended."""
    try:
        (root / COORDINATION / "cancel.json").unlink(missing_ok=True)
    except OSError:  # A request left behind names an execution that ended, which every later one ignores.
        _logger().debug("Cannot delete the cancellation request.", exc_info=True)


__all__ = [
    "COORDINATION",
    "CancellationRequest",
    "LOCK_EXPIRY_SECONDS",
    "Participant",
    "StudyLock",
    "clear_cancellation",
    "coordination_path",
    "live_workers",
    "pending_cancellation",
    "request_cancellation",
    "worker_alive",
]
