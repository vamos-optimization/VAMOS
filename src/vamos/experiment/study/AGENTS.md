# Scope

Applies only to `src/vamos/experiment/study/**`.

Inherits all repository-wide rules from `/AGENTS.md`. This file contains local deltas only.

## Responsibility and invariants

- `models.py`, `planning.py`, `preflight.py`, `creation.py`, and `loading.py` own the canonical durable model, immutable plan, read-only planning report, atomic creation, and data-only loaded view. `projection.py` is the only current-state interpretation service for immutable `StudyReport` and `StudySummary` values in `report_models.py`.
- `operations.py` owns one process's ownership of `run`, `resume`, or `retry`, in-process or with worker processes; `execution.py` owns durable task claims and executions for one participant, which claims ascending `task_id`; `plan_index` is presentation metadata. `scheduler.py` owns one participant's claims, heartbeats, and fenced commits; `workers.py` and `worker.py` own the worker pool and its processes; `coordination.py` and `leases.py` own the study lock, worker liveness, cancellation requests, and task leases. `failure_policy.py` owns persisted fail-fast/continue study outcomes, while `cancellation.py` owns durable cancellation, from this process or another one.
- `journal.py` validates and replays immutable events; `checkpoint_projection.py` validates lagging checkpoints and builds the effective immutable view without writes.
- `commits.py`, `run_publication.py`, and `writing.py` own event/checkpoint commits, verified RunManifest linkage, task-failure publication, and atomic file primitives. `reconciliation.py` owns evidence-driven recovery writes; `recovery.py` owns resume/retry selection and operation orchestration.
- `splitting.py` divides one resolved plan into studies that run apart, and `merging.py` joins finished parts in the study of that plan (contract §28). Parts and merged studies use the canonical documents; do not add a second format or let two processes share a part.
- A study summary may reference or aggregate verified RunManifest metadata but must not load or create a second copy of canonical per-run arrays or specifications. `Study.summarize()` is in-memory only; later output renderers must consume this same projection.
- RunManifest remains the sole authority for resolved per-run truth, environment, provenance, arrays, replayability, and outcome. Study attempts retain only bounded root-relative manifest references.
- Resume and explicit bounded retry reconcile before claims and preserve every terminal attempt. Failure policy is fixed in the published spec. One process owns a study at a time through the study lock; its worker processes claim tasks under leases, and cancellation is a durable request that the owner and its workers honor cooperatively.
- Locks, leases, worker processes, and cross-process cancellation follow contract §15.1 and §27 (Goal 6). Do not implement distributed coordination or format migration before their ordered contract Goals. `Study.inspect()` and `Study.summarize()` are data-only and write-free; the CLI exposes the complete current single-owner lifecycle and writes summaries only to an explicit derived destination.
- Preserve task order, explicit seeds, indicator failure reporting, and optional-dependency behavior.

## Change route

Follow [Changing studies](/docs/dev/studies.md) and the linked StudyManifest contract and acceptance inventory. Check run-artifact ownership before adding any persistence field or output. Implement roadmap slices in order and do not add a second layout, fallback reader, second execution service, or automatic retry.

## Targeted validation

Run `python -m pytest -q tests/experiment/study_manifest tests/experiment/run_artifacts/test_verification_replay.py tests/experiment/test_ablation_study_api.py tests/experiment/test_cli_ablation.py` plus the nearest study/indicator tests.

```agent-docs
path: src/vamos/experiment/study/models.py
path: src/vamos/experiment/study/planning.py
path: src/vamos/experiment/study/preflight.py
path: src/vamos/experiment/study/creation.py
path: src/vamos/experiment/study/loading.py
path: src/vamos/experiment/study/projection.py
path: src/vamos/experiment/study/report_models.py
path: src/vamos/experiment/study/execution.py
path: src/vamos/experiment/study/operations.py
path: src/vamos/experiment/study/scheduler.py
path: src/vamos/experiment/study/workers.py
path: src/vamos/experiment/study/worker.py
path: src/vamos/experiment/study/coordination.py
path: src/vamos/experiment/study/leases.py
path: src/vamos/experiment/study/cancellation.py
path: src/vamos/experiment/study/journal.py
path: src/vamos/experiment/study/journal_loading.py
path: src/vamos/experiment/study/checkpoint_projection.py
path: src/vamos/experiment/study/run_publication.py
path: src/vamos/experiment/study/reconciliation.py
path: src/vamos/experiment/study/recovery.py
path: src/vamos/experiment/study/splitting.py
path: src/vamos/experiment/study/merging.py
path: tests/experiment/study_manifest
path: tests/experiment/test_ablation_study_api.py
path: tests/experiment/test_cli_ablation.py
path: docs/dev/studies.md
path: docs/dev/study_manifest_contract.md
path: docs/dev/study_manifest_acceptance_tests.md
path: docs/dev/study_plan_acceptance_tests.md
path: docs/dev/study_manifest_examples/README.md
symbol: vamos.experiment.study.models:Study.run
symbol: vamos.experiment.study.models:Study.resume
symbol: vamos.experiment.study.models:Study.retry
symbol: vamos.experiment.study.models:Study.inspect
symbol: vamos.experiment.study.models:Study.summarize
symbol: vamos.study_artifacts:create_study
symbol: vamos.study_artifacts:load_study
symbol: vamos.study_artifacts:plan_study
cli: vamos study plan --help
cli: vamos study create --help
cli: vamos study run --help
cli: vamos study inspect --help
cli: vamos study resume --help
cli: vamos study retry --help
cli: vamos study summarize --help
command: python -m pytest -q tests/experiment/study_manifest tests/experiment/run_artifacts/test_verification_replay.py tests/experiment/test_ablation_study_api.py tests/experiment/test_cli_ablation.py
```
