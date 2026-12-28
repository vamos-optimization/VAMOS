# Creating, running, and loading durable studies

StudyManifest v1 separates planning from creation and execution. Planning
resolves and explains the exact immutable plan without publishing anything.
Creation resolves the same plan and atomically publishes a relocatable
directory. `Study.run()` executes a newly created study, sequentially or, with
the experimental `workers=N`, in up to N worker processes of the owning process.
`Study.resume()` and `Study.retry()` perform explicit recovery the same way.
One process owns a study at a time.
Loading verifies and derives the effective state without executing components
or repairing checkpoints. Inspection and summary projection reload that state,
verify referenced run metadata and bytes without materializing numerical arrays,
and never write or reconcile.

```python
from vamos import StudySpec, create_study, load_study, plan_study

spec = StudySpec(
    problems=["zdt1", "zdt2"],
    algorithms=["nsgaii"],
    seeds=[0, 1],
    max_evaluations=10_000,
    on_error="fail_fast",  # or "continue"; persisted before execution
)

report = plan_study(spec, output="studies/example")  # read-only
created = create_study(spec, output="studies/example")
completed = created.run()
loaded = load_study("studies/example")  # data-only
inspection = loaded.inspect()  # immutable current-state StudyReport
summary = loaded.summarize()  # immutable, one row per planned task

# Later, after a paused/interrupted execution:
resumed = loaded.resume()  # pending and eligible interrupted tasks
if resumed.inspect().retryable_failed_work:  # retry() refuses a study with none
    resumed = resumed.retry(failed_only=True)  # explicit failed-task consent
```

`inspection.as_dict()` and `summary.as_dict()` return detached JSON-safe values.
Inspection exposes counts, attempts, metadata-verified run references, event and
checkpoint relation, structured reference issues, runnable/retryable work, and
safe next actions. Summary rows are ordered by `plan_index` and use only the
persisted plan, task/attempt records, and verified RunManifest metadata. Missing
values remain `None`. The stable `generated_at` value is the applied study
state's persisted update timestamp, so projecting identical bytes is
deterministic.

`report.plan_id` and `report.task_ids` are exactly the identities later stored
by `create_study` for the same `StudySpec`. The report includes the exact total
evaluation budget, resolved built-in components, concrete seeds, populations,
termination categories, failure policy, duplicate result, output status,
warnings, and next action. Output availability is advisory: planning neither
creates nor reserves the path, so another process may occupy it afterward.

The equivalent CLI accepts one JSON object whose keys match the `StudySpec`
constructor:

```json
{
  "problems": ["zdt1", "zdt2"],
  "algorithms": ["nsgaii"],
  "seeds": [0, 1],
  "max_evaluations": 10000
}
```

```bash
vamos study plan study.json --output studies/example --json
vamos study create study.json --output studies/example --json
vamos study run studies/example --json
vamos study inspect studies/example --json
vamos study resume studies/example --retry-failed --json
vamos study retry studies/example --failed --json
vamos study summarize studies/example --format csv --output artifacts/studies/example.csv --json
```

**VAMOS 1.6.0:** an entry of `problems` is a problem name or an
object with `problem` and the optional `label`, `n_var`, `n_obj` and
`problem_kwargs` (`vamos.experiment.study.matrix`). Planning resolves each
entry with its own settings: its `n_var` and `n_obj` replace the study-wide
values, and its `problem_kwargs` apply over the study-wide ones key by key. The
label, the problem name unless given, is unique within a study
(`DUPLICATE_PROBLEM_LABEL`) and stays out of task identity. `plan_index`
numbers the problem-algorithm-seed product, so the summary projection reads
each row's `problem_label` from the stored spec and plan without resolving
anything. A spec written with names alone keeps the VAMOS 1.5.3 plan and task
IDs, which `test_plain_spec_identities.py` checks against identities recorded
with 1.5.3.

**VAMOS 1.6.0:** `algorithms` is a sequence of algorithm names or a
mapping from contender names to contenders (`vamos.experiment.study.contenders`),
each `{"algorithm", "config"}` or `{"algorithm", "space", "values"}`. `StudySpec`
checks their structure and orders them by name, the order canonical JSON stores.
Planning (`contender_planning.py`) checks what depends on the installed VAMOS:
the algorithm, a name that is another algorithm's (**Development after 1.6.0:**
of one that can run a problem of the study), the built-in parameter space
and its values. It turns a space configuration into the algorithm's
configuration with `config_from_assignment`, completed with the task's
population (the study's `pop_size`, or the default VAMOS computes for the
problem) and number of objectives, and applies it like a contender's `config`,
over the default configuration, which it sizes with the population the
configuration resolves (RVEA's bridge runs the largest lattice up to the study's
population, 91 for 100 individuals and three objectives). NSGA-III's bridge leaves the reference
directions to the run (`{}`), so planning drops that field and freezes the
lattice that the default derives from the population. The resolved run spec records the
result, so replay never reads the grammar. A contender's name, like a problem
label, stays out of task identity; summary rows report it as `contender`.

**VAMOS 1.6.0:** `StudySpec.indicators` and `reference_front` ask
for quality indicators (`vamos.experiment.study.indicators`). Planning freezes
one policy per problem label in the plan's optional `indicators` object: the
names, the reference-front source, the front, reference-point and
normalization rules, and per problem its packaged front (file, SHA-256, points)
and hypervolume reference point, or the reason it has none. When a run
succeeds, execution and the reconciliation that recovers a published run
compute the values from the verified stored run under that policy, before the
`attempt_succeeded` event. The event payload and the terminal attempt record
carry them as an optional `indicators` object, so a journal ahead of its
checkpoints derives them and a retry records its own run's values. The summary
projection only reads them (`indicator_records.py` checks both stored forms).
The RunManifest is unchanged: the values are study records about a run, not
part of its canonical truth. A value is never made up: an indicator without one
records why, from planning (`NO_REFERENCE_FRONT`, `PROBLEM_OPTIONS`,
`INVALID_REFERENCE_FRONT`) or from the run (`REFERENCE_FRONT_CHANGED`,
`NO_FEASIBLE_SOLUTION` for the distance indicators, `INVALID_RUN_FRONT`,
`UNDEFINED_VALUE`, `INDICATOR_FAILED`), and a computation error never fails the
task.

JSON mode emits one `vamos.study-command-result` version `1.0.0` document for
every command. Planning does not create a study or run a task. Creation freezes
the exact same plan and remains separate from execution. Mutating commands
declare the one-process, one-owner boundary. **VAMOS 1.6.0:** a second owner
exits 5 (`StudyLockedError`), `--workers N` runs worker processes, and
`vamos study cancel` cancels a study that another process runs.

`create_study` performs no optimization. It freezes the problem, dimensions,
algorithm, typed configuration, operators, backend, evaluation strategy,
population, termination, budget, and concrete seed into immutable `plan.json`.
Every task starts `pending` and creation writes no attempt or run.

`Study.run()` accepts no policy argument; its one scheduler argument is the
experimental `workers`. It reopens the persisted study, requires the pristine
`created` state, claims tasks in ascending canonical `task_id` order (worker
processes may finish them in another order), and returns a freshly loaded
immutable handle. The
old handle remains a `created` snapshot. `plan_index` is display metadata and
does not determine execution order or scientific identity.

Before objective evaluation, the runner durably publishes the execution start,
one created/running `AttemptRecord`, the `task_claimed` and `attempt_started`
events, and the matching task/root checkpoints. It reconstructs only supported
built-ins from the persisted resolved specification; it does not consult
current convenience defaults or call public replay.

Each successful task publishes one canonical RunManifest directory, fully
verifies and reloads it, and only then appends `attempt_succeeded`. The attempt
stores a bounded root-relative manifest descriptor; it does not copy resolved
configuration, environment, provenance, or numerical arrays. A new `run_id` is
always distinct from the `attempt_id`.

## Canonical layouts

A newly created nonempty study contains:

```text
<study>/
├── study-manifest.json
├── study-spec.json
├── plan.json
├── events/
│   └── 00000000000000000001.json
└── tasks/
    └── <task-digest>/
        └── task.json
```

After a successful task, the affected subtree also contains:

```text
<study>/
├── events/<20-digit-sequence>.json
├── tasks/<task-digest>/attempts/<attempt-id>.json
└── runs/<run-id>/
    ├── manifest.json
    ├── environment.json
    └── result.npz
```

An empty plan omits `tasks/`. Running it appends only the completion transition,
creates no attempt or run, and moves `created` directly to `completed`.
Execution and in-memory projection write no `derived/`, CSV, or summary path.
**VAMOS 1.6.0:** execution writes the operational `coordination/` files (the
study lock, task leases, liveness files, and cancellation requests), which are
not canonical study documents; see §15.1 and §27 of the
[StudyManifest v1 contract](study_manifest_contract.md).

## Journal and failure behavior

Events are immutable, gap-free, hash-chained canonical files. Root, task, and
nonterminal-attempt documents are mutable checkpoints. A valid event newer than
a checkpoint is authoritative: `load_study()` derives the effective immutable
view but leaves every byte unchanged. A checkpoint ahead of the journal, a gap,
a duplicate/forked event, an invalid transition, or an inconsistent run
reference is an integrity error.

The published `StudySpec.on_error` is the only execution policy. `run()` accepts
no policy override. Reconstruction and objective exceptions are task failures:
the runner first publishes and verifies a canonical failed run, then commits
the failed attempt and task. Under `fail_fast`, the study becomes `paused` and
later tasks remain `pending`. Under `continue`, later independent tasks run and
the final state is `completed_with_failures`. Both outcomes return a freshly
loaded immutable `Study`; failure details remain bounded and sanitized in the
attempt, task, and event records.

Journal, checkpoint, scheduler, publication, verification, integrity, and
atomic-storage failures are infrastructure failures. They stop both policies
immediately and raise a typed `StudyInfrastructureError`. When journal and
checkpoint authority remain trustworthy and writable, the root becomes
`failed` without inventing a task result. An inability to publish or verify a
terminal run leaves the attempt/task/study explicitly `running`, with any
complete run unreferenced, for later reconciliation.

## Cancellation

`Study.cancel()` durably cancels a `created` or `paused` study. Every unclaimed
task becomes `cancelled`, the study becomes `cancelled`, and the returned handle
is freshly loaded. If this process currently owns `Study.run()`, `cancel()`
records an in-memory cooperative request; the runner observes it at the next
safe boundary, cancels an active attempt without fabricating a RunManifest,
cancels all unclaimed tasks, and commits `study_cancelled`. The immediate return
from that request is the current running snapshot; the `run()` return carries
the terminal cancelled state.

`KeyboardInterrupt` during reconstruction or objective evaluation follows the
same durable cancellation protocol. A forced process death performs no later
write and leaves running work for the next explicit reconciliation operation.

Every journal event and the checkpoints that record it are written inside
`commits.commit_section()`. In the main thread it holds the Python handlers of
SIGINT and SIGTERM and runs each received one once the section ends, so Ctrl+C
and the Studio worker's stop take effect between commits, never between an
event and its root checkpoint. A new event/checkpoint pair goes inside the
section; a write before the event, such as the `created` attempt checkpoint,
stays outside, so a stop can still interrupt it.
**VAMOS 1.6.0:** `Study.cancel()`, or `vamos study cancel STUDY_DIR`, called
from another process records a durable cancellation request under
`coordination/`. The owner honors it at the end of the current optimization and
its worker processes at once; when the owner has ended, `cancel()` reconciles
the study first. Cross-process cancellation is experimental.

## Reconciliation, resume, and retry

Every resume or retry begins with a fresh verified load and an explicit
reconciliation write phase. A valid journal head refreshes lagging attempt,
task, and root checkpoints. One prior running attempt is recovered only from
its claim event's reserved run UUID: the exact expected RunManifest must verify
and match the immutable task/resolved specification. A missing expected output
interrupts the attempt; a corrupt or mismatched expected output is refused.
Unrelated run directories remain unreferenced and never imply success.

`Study.resume()` runs pending tasks and interrupted tasks that remain below the
persisted attempt bound. It never reruns success and does not include failed
tasks unless `retry_failed=True` is explicit. `Study.retry(failed_only=True)`
selects retryable failed tasks; `failed_only=False` also selects interrupted
tasks. Each retry keeps the task ID and immutable earlier attempts, while using
a fresh attempt, execution, and run UUID. Objective-execution failures are
retryable; deterministic reconstruction/configuration and integrity failures
are not. The persisted default limit is three attempts.

Both methods return a freshly loaded immutable `Study`; the calling handle
remains a snapshot. When no eligible task exists, resume returns a fresh handle
without adding an event or changing a byte, while retry raises
`RetryNotAllowedError` with reason `TERMINAL_TASK_NOT_RETRYABLE` (exit code 4
in the CLI) if any task succeeded, was skipped, or was cancelled. Callers check
`inspect().retryable_failed_work` before retrying. Before any new claim,
persisted built-in configuration is reconstructed and prior canonical run
evidence, when present, must match the current material environment exactly.
There is no environment-change override in this slice.

**Development after 1.6.0:** the requested tasks that cannot run
again (nonretryable failure, or no attempts left) are left out of the operation
with a logged warning, and the others run. `RetryNotAllowedError` with
`NONRETRYABLE_FAILURE` and `RetryLimitError` are raised, before any write, only
when no requested task can run. `inspect().runnable_task_ids` leaves out
interrupted tasks without attempts left. In VAMOS 1.6.0 and earlier, the first
task that could not run again refused the operation for all of them.

**VAMOS 1.2.0:** a study operation (`run`, `resume`, `retry`)
captures the current environment once and reuses it for every run it verifies
or compares; a separate `verify_run` call captures it again. Resume and retry
compare the manifest and environment of every earlier run with that capture
without verifying the run's artifacts a second time, since loading the study
has just verified them.

## Identities and immutable view

- `study_id` is a random UUIDv4 for one persisted study instance.
- `plan_id` identifies the sorted scientific task set.
- `task_id` is the canonical RunManifest identity of the complete resolved run.
- `attempt_id` identifies one durable attempt.
- `run_id` identifies its separate canonical RunManifest execution.

The returned handle exposes immutable `study_id`, `plan_id`, `status`, `spec`,
`plan`, `tasks`, `attempts`, `events`, and `root`, plus write-free `inspect()`
and `summarize()` methods. Nested JSON values are
defensive immutable copies. Moving the complete directory preserves persisted
identities and root-relative references.

## Deliberate limits

VAMOS 1.5.3 had no parallelism, cross-process ownership guarantee, lock, lease,
heartbeat, worker, or cross-process cancellation, and there is no migration.
**VAMOS 1.6.0:** Goal 6 adds the study lock, task leases, heartbeats,
fencing, worker processes, and cross-process cancellation; see §15.1 and §27
of the [StudyManifest v1 contract](study_manifest_contract.md).
**Development after 1.6.0:** `split_study` (`splitting.py`) divides a plan into
studies that run apart, and `merge_study` (`merging.py`) joins them, without
changing the format, the execution service or the single owner; see §28.
The CLI can write an explicit derived JSON/CSV summary atomically, but summary
files never become canonical state and existing destinations always collide.
Calling `run()` on `running`, `paused`, `completed`,
`completed_with_failures`, `failed`, or `cancelled` state is an actionable typed
error. Obvious same-process reentry is also rejected.

Installed ablation and benchmark callers partition heterogeneous campaign input
into explicit homogeneous `StudySpec` values, then use the canonical
plan/create/run/inspect/summarize lifecycle. Their specialized tables are
rendered from `StudySummary` rows and retain study, plan, task, attempt, run,
path, and manifest-hash traceability. Studio follows those summary references;
it does not infer study state by recursively discovering run manifests.

There is one installed study execution path. Package, UX, research, example,
notebook, and CLI consumers all delegate to canonical planning, persistence,
execution, inspection, and summary services.

Model-tuning and racing services optimize parameter candidates and fidelities;
`run_experiment` executes a single run. Those workflows are not
fixed problem/algorithm/seed StudyManifest matrices and remain on their
respective canonical service paths.

## Required validation

```bash
python -m pytest -q tests/experiment/study_manifest
python -m pytest -q tests/experiment/run_artifacts
python -m pytest -q tests/experiment/test_ablation_study_api.py tests/experiment/test_cli_ablation.py
```

```agent-docs
path: src/vamos/study_artifacts.py
path: src/vamos/experiment/study/models.py
path: src/vamos/experiment/study/planning.py
path: src/vamos/experiment/study/creation.py
path: src/vamos/experiment/study/loading.py
path: src/vamos/experiment/study/projection.py
path: src/vamos/experiment/study/report_models.py
path: src/vamos/experiment/study/execution.py
path: src/vamos/experiment/study/failure_policy.py
path: src/vamos/experiment/study/splitting.py
path: src/vamos/experiment/study/merging.py
path: src/vamos/experiment/study/cancellation.py
path: src/vamos/experiment/study/journal.py
path: src/vamos/experiment/study/journal_loading.py
path: src/vamos/experiment/study/checkpoint_projection.py
path: src/vamos/experiment/artifacts/resolved_reconstruction.py
path: tests/experiment/study_manifest
path: docs/dev/study_manifest_contract.md
path: docs/dev/study_manifest_acceptance_tests.md
path: docs/dev/study_plan_acceptance_tests.md
path: docs/dev/study_manifest_examples/README.md
symbol: vamos.study_artifacts:StudySpec
symbol: vamos.study_artifacts:create_study
symbol: vamos.study_artifacts:load_study
symbol: vamos.study_artifacts:plan_study
symbol: vamos.study_artifacts:split_study
symbol: vamos.study_artifacts:merge_study
cli: vamos study plan --help
cli: vamos study create --help
cli: vamos study run --help
cli: vamos study inspect --help
cli: vamos study resume --help
cli: vamos study retry --help
cli: vamos study split --help
cli: vamos study merge --help
cli: vamos study summarize --help
symbol: vamos.experiment.study.models:Study.run
symbol: vamos.experiment.study.models:Study.inspect
symbol: vamos.experiment.study.models:Study.summarize
command: python -m pytest -q tests/experiment/study_manifest
command: python -m pytest -q tests/experiment/test_ablation_study_api.py tests/experiment/test_cli_ablation.py
```
