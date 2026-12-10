"""Operational task leases: one per claimed task, renewed by its worker, fenced at publication."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from vamos.experiment.artifacts.models import deep_freeze

from .commits import append_event, checkpoint_manifest, commit_section
from .coordination import COORDINATION, coordination_path, worker_alive
from .errors import LeaseLostError, TaskAlreadyClaimedError
from .identity import new_uuid4
from .models import Study
from .serialization import stored_document_bytes
from .writing import write_bytes_atomic

LEASE_SECONDS = 300.0
HEARTBEAT_SECONDS = 60.0
LeaseStatus = Literal["active", "expired", "ended"]


@dataclass(frozen=True, slots=True)
class Lease:
    """The lease a worker holds on one claimed task attempt."""

    task_id: str
    worker_id: str
    attempt_id: str
    claim_epoch: int
    token: str
    acquired_at: str
    heartbeat_at: str
    expires_at: str

    def document(self) -> dict[str, Any]:
        return {
            "document_type": "vamos.study-lease",
            "schema_version": "1.0.0",
            "task_id": self.task_id,
            "worker_id": self.worker_id,
            "attempt_id": self.attempt_id,
            "claim_epoch": self.claim_epoch,
            "token": self.token,
            "acquired_at": self.acquired_at,
            "heartbeat_at": self.heartbeat_at,
            "expires_at": self.expires_at,
        }

    def fence(self) -> tuple[str, str, int, str]:
        """The fields that publication compares and sets: task, attempt, claim epoch, and token."""
        return (self.task_id, self.attempt_id, self.claim_epoch, self.token)


def _timestamp(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def lease_path(root: Path, task_id: str) -> Path:
    return coordination_path(root, "leases", f"{task_id.removeprefix('sha256:')}.json")


def leased_digests(root: Path) -> set[str]:
    """The task digests that have a lease file."""
    try:
        names = [entry.name for entry in (root / COORDINATION / "leases").iterdir()]
    except FileNotFoundError:
        return set()
    return {
        name.removesuffix(".json") for name in names if name.endswith(".json") and re.fullmatch(r"[0-9a-f]{64}", name.removesuffix(".json"))
    }


def read_lease(root: Path, task_id: str) -> Lease | None:
    """The lease on ``task_id``; a damaged lease reads as one that no live worker holds."""
    path = lease_path(root, task_id)
    try:
        document = json.loads(path.read_bytes())
        return Lease(
            task_id=str(document["task_id"]),
            worker_id=str(document["worker_id"]),
            attempt_id=str(document["attempt_id"]),
            claim_epoch=int(document["claim_epoch"]),
            token=str(document["token"]),
            acquired_at=str(document["acquired_at"]),
            heartbeat_at=str(document["heartbeat_at"]),
            expires_at=str(document["expires_at"]),
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        epoch = _timestamp(datetime.fromtimestamp(0, UTC))
        return Lease(task_id, "", "", 0, "", epoch, epoch, epoch)


def lease_status(root: Path, lease: Lease) -> LeaseStatus:
    """``active`` while unexpired and held by a live worker; ``ended`` once its worker ended; else ``expired``."""
    if not worker_alive(root, lease.worker_id):
        return "ended"
    try:
        expires = datetime.fromisoformat(lease.expires_at)
    except ValueError:
        return "expired"
    return "active" if datetime.now(UTC) < expires else "expired"


def grant_lease(root: Path, task_id: str, *, worker_id: str, attempt_id: str, claim_epoch: int) -> Lease:
    """Create the lease of a new claim; the caller holds the study lock. An active lease is never replaced."""
    current = read_lease(root, task_id)
    if current is not None and lease_status(root, current) == "active":
        raise TaskAlreadyClaimedError(
            operation="claim study task",
            reason="ACTIVE_LEASE",
            task_id=task_id,
            attempt_id=current.attempt_id,
            current_state="running",
            expected_state="pending, or a lease that expired or whose worker ended",
            expected="no active lease",
            actual={"worker_id": current.worker_id, "expires_at": current.expires_at},
            action="Another live worker holds this task; active leases are never stolen.",
        )
    now = datetime.now(UTC)
    lease = Lease(
        task_id=task_id,
        worker_id=worker_id,
        attempt_id=attempt_id,
        claim_epoch=claim_epoch,
        token=new_uuid4(),
        acquired_at=_timestamp(now),
        heartbeat_at=_timestamp(now),
        expires_at=_timestamp(now + timedelta(seconds=LEASE_SECONDS)),
    )
    write_bytes_atomic(lease_path(root, task_id), stored_document_bytes(lease.document()))
    return lease


def verify_lease(root: Path, lease: Lease) -> None:
    """Compare the stored lease with ``lease``; a worker whose lease changed or vanished may not publish."""
    current = read_lease(root, lease.task_id)
    if current is not None and current.fence() == lease.fence():
        return
    raise LeaseLostError(
        operation="publish study task outcome",
        reason="LEASE_FENCE_REJECTED",
        task_id=lease.task_id,
        attempt_id=lease.attempt_id,
        current_state="running",
        expected_state="the lease this worker was granted",
        expected={"attempt_id": lease.attempt_id, "claim_epoch": lease.claim_epoch},
        actual=None if current is None else {"attempt_id": current.attempt_id, "claim_epoch": current.claim_epoch},
        action=(
            "Another participant took this task over after the lease expired or its worker seemed to end; this worker's "
            "outcome is not committed, and its run is referenced only if that recovery found it published and verified."
        ),
    )


def renew_lease(root: Path, lease: Lease) -> Lease:
    """Heartbeat: extend an unchanged lease; the caller holds the study lock."""
    verify_lease(root, lease)
    now = datetime.now(UTC)
    renewed = replace(lease, heartbeat_at=_timestamp(now), expires_at=_timestamp(now + timedelta(seconds=LEASE_SECONDS)))
    write_bytes_atomic(lease_path(root, lease.task_id), stored_document_bytes(renewed.document()))
    return renewed


def release_lease(root: Path, lease: Lease) -> None:
    """Delete ``lease`` if it is still the stored one; the caller holds the study lock."""
    current = read_lease(root, lease.task_id)
    if current is not None and current.fence() == lease.fence():
        remove_lease(root, lease.task_id)


def remove_lease(root: Path, task_id: str) -> None:
    lease_path(root, task_id).unlink(missing_ok=True)


def append_lease_reclaimed(study: Study, lease: Lease, status: LeaseStatus) -> None:
    """Record that recovery took over the settled attempt's lease, then delete the lease file.

    The attempt is already terminal: reconciliation recovered its run or interrupted it. The task keeps its
    state, so the event is a self-transition of the task in the current execution.
    """
    task = next(item for item in study.tasks if item.task_id == lease.task_id)
    code = "LEASE_HOLDER_ENDED" if status == "ended" else "LEASE_EXPIRED"
    reason = cast(
        Mapping[str, Any],
        deep_freeze(
            {
                "category": "interruption",
                "code": code,
                "message": (
                    "The worker that held the task's lease ended before publishing an outcome."
                    if status == "ended"
                    else "The task's lease expired without a heartbeat from its worker."
                ),
                "retryable": True,
                "safe_action": "Inspect the task; recovery settled its attempt before any new claim.",
            }
        ),
    )
    with commit_section():
        event = append_event(
            study.root,
            study.events[-1],
            event_type="lease_reclaimed",
            entity_kind="task",
            entity_id=task.task_id,
            transition_from=task.state,
            transition_to=task.state,
            execution_id=study.manifest.execution_id,
            reason=reason,
            payload={"attempt_id": lease.attempt_id, "claim_epoch": lease.claim_epoch, "worker_id": lease.worker_id},
        )
        checkpoint_manifest(
            study.root,
            study.manifest,
            state=study.status,
            execution_id=study.manifest.execution_id,
            tasks=study.tasks,
            event=event,
        )
        remove_lease(study.root, lease.task_id)


__all__ = [
    "HEARTBEAT_SECONDS",
    "LEASE_SECONDS",
    "Lease",
    "LeaseStatus",
    "append_lease_reclaimed",
    "grant_lease",
    "lease_path",
    "lease_status",
    "leased_digests",
    "read_lease",
    "release_lease",
    "remove_lease",
    "renew_lease",
    "verify_lease",
]
