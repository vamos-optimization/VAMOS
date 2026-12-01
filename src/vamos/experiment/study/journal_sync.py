"""Incremental refresh of a participant's execution view from the journal, under the study lock."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from vamos.experiment.artifacts.jsonio import sha256_bytes

from .decoding import decode_manifest
from .errors import StudyIntegrityError
from .limits import StudyLoadLimits
from .models import Study, StudyEvent, StudyManifest, TaskRecord
from .record_decoding import decode_event, decode_task
from .serialization import read_json


class SyncedState(Protocol):
    root: Path
    execution_id: str
    manifest: StudyManifest
    tasks: list[TaskRecord]
    task_indexes: dict[str, int]
    event: StudyEvent
    limits: StudyLoadLimits


@dataclass(slots=True)
class ExecutionView:
    """What a participant tracks beyond the checkpoints: attempt owners, and this execution's failures and claims."""

    attempt_tasks: dict[str, str] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    claims: int = 0  # Durable claims of this execution by any participant, a dead one included.

    @classmethod
    def from_study(cls, study: Study, execution_id: str) -> ExecutionView:
        view = cls({attempt.attempt_id: attempt.task_id for attempt in study.attempts})
        for event in study.events:
            view.observe(event, execution_id)
        return view

    def observe(self, event: StudyEvent, execution_id: str) -> str | None:
        """Record ``event`` and return the task it changes, or ``None`` when it may change every task."""
        if event.entity_kind == "task":
            attempt_id = event.payload.get("attempt_id")
            if event.event_type == "task_claimed" and isinstance(attempt_id, str):
                self.attempt_tasks[attempt_id] = event.entity_id
            if event.event_type == "task_claimed" and event.execution_id == execution_id:
                self.claims += 1
            return event.entity_id
        if event.entity_kind == "attempt":
            named = event.payload.get("task_id")
            task_id = self.attempt_tasks.get(event.entity_id) or (named if isinstance(named, str) else None)
            if event.event_type == "attempt_failed" and event.execution_id == execution_id and task_id is not None:
                if task_id not in self.failed:
                    self.failed.append(task_id)
            return task_id
        return None


@dataclass(frozen=True, slots=True)
class Selection:
    """The tasks one execution may claim: pending tasks and interrupted ones, and failed ones when consented."""

    task_ids: frozenset[str]
    include_failed: bool


class JournalLagError(Exception):
    """The root checkpoint lags the journal: a participant ended between an event and its checkpoints."""


def sync_state(state: SyncedState, view: ExecutionView) -> None:
    """Apply the events that other participants appended since ``state.event``; the caller holds the study lock."""
    head = state.event
    appended: list[StudyEvent] = []
    while True:
        relative = f"events/{head.sequence + 1:020d}.json"
        path = state.root / relative
        if not os.path.lexists(path):
            break
        raw, payload = read_json(
            path,
            operation="synchronize study execution",
            role="study_event",
            max_bytes=state.limits.max_event_bytes,
            max_depth=state.limits.max_json_depth,
        )
        event = decode_event(raw, file_sha256=sha256_bytes(payload))
        if event.sequence != head.sequence + 1 or event.previous_event_sha256 != head.file_sha256:
            raise StudyIntegrityError(
                operation="synchronize study execution",
                reason="EVENT_HASH_CHAIN_BROKEN",
                document_role="study_event",
                path=relative,
                expected={"sequence": head.sequence + 1, "previous_event_sha256": head.file_sha256},
                actual={"sequence": event.sequence, "previous_event_sha256": event.previous_event_sha256},
                action="Restore the contiguous authoritative journal; no event is ever rewritten.",
            )
        appended.append(event)
        head = event
    if not appended:
        return
    raw_manifest, _ = read_json(
        state.root / "study-manifest.json",
        operation="synchronize study execution",
        role="study_manifest",
        max_bytes=state.limits.max_manifest_bytes,
        max_depth=state.limits.max_json_depth,
    )
    manifest = decode_manifest(raw_manifest)
    if (manifest.checkpoint_sequence, manifest.checkpoint_event_sha256) != (head.sequence, head.file_sha256):
        raise JournalLagError(head.sequence)
    touched: set[str] = set()
    everything = False
    for event in appended:
        task_id = view.observe(event, state.execution_id)
        if task_id is None:
            everything = True
        else:
            touched.add(task_id)
    for task_id in state.task_indexes if everything else sorted(touched):
        index = state.task_indexes.get(task_id)
        if index is None:
            continue
        relative = f"tasks/{task_id.removeprefix('sha256:')}/task.json"
        raw_task, _ = read_json(
            state.root / relative,
            operation="synchronize study execution",
            role="study_task",
            max_bytes=state.limits.max_task_bytes,
            max_depth=state.limits.max_json_depth,
        )
        state.tasks[index] = decode_task(raw_task)
    state.manifest = manifest
    state.event = head


__all__ = ["ExecutionView", "JournalLagError", "Selection", "SyncedState", "sync_state"]
