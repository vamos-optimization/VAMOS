"""Replay validation of the ``lease_reclaimed`` journal event."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Protocol

from .errors import StudyIntegrityError
from .models import AttemptRecord, AttemptState, StudyEvent, TaskState

_UUID4_PATTERN = r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
_SETTLED = {"interrupted", "succeeded", "failed"}


class _ReplayState(Protocol):
    task_states: dict[str, TaskState]
    attempt_states: dict[str, AttemptState]
    attempts: dict[str, AttemptRecord]


def validate_lease_reclaimed(state: _ReplayState, event: StudyEvent) -> None:
    """A reclaim follows the settlement of the attempt whose lease it takes over and changes no state."""
    current = state.task_states.get(event.entity_id)
    payload = event.payload
    attempt_id = payload.get("attempt_id")
    attempt = state.attempts.get(attempt_id) if isinstance(attempt_id, str) else None
    epoch = payload.get("claim_epoch")
    worker = payload.get("worker_id")
    valid = (
        current in _SETTLED
        and event.transition_from == current
        and event.transition_to == current
        and set(payload) == {"attempt_id", "claim_epoch", "worker_id"}
        and attempt is not None
        and attempt.task_id == event.entity_id
        and state.attempt_states.get(attempt.attempt_id) in _SETTLED
        and isinstance(epoch, int)
        and not isinstance(epoch, bool)
        and epoch >= 1
        and isinstance(worker, str)
        and re.fullmatch(_UUID4_PATTERN, worker) is not None
        and isinstance(event.reason, Mapping)
    )
    if not valid:
        raise StudyIntegrityError(
            operation="load study",
            reason="INVALID_EVENT_PAYLOAD",
            document_role="study_event",
            expected="a reclaim of a settled attempt's lease that leaves the task state unchanged",
            actual={"task_state": current, "transition": [event.transition_from, event.transition_to], "payload": dict(payload)},
            action="Restore the contiguous authoritative journal and matching checkpoints.",
        )


__all__ = ["validate_lease_reclaimed"]
