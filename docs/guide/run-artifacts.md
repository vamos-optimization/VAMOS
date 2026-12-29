---
description: Save a VAMOS run to a folder, load and verify it later, and repeat it exactly.
---

# Save and load run artifacts

VAMOS writes one relocatable canonical v1 directory for each run.

```python
import vamos

result = vamos.optimize(
    "zdt1",
    algorithm="nsgaii",
    pop_size=40,
    max_evaluations=400,
    seed=7,
)

stored = vamos.save_result(result, "runs/zdt1-seed-7")
loaded = vamos.load_result(stored.root)
run = vamos.load_run(stored.root)

print(stored.manifest.run_id)
print(loaded.F.shape)
print(run.status, run.environment["python"])
```

## Directory contents

```text
runs/zdt1-seed-7/
├── manifest.json
├── result.npz
└── environment.json
```

The manifest contains requested intent, resolved execution state, the actual
seed, provenance, outcome, artifact hashes, and a semantic self-hash. The NPZ
contains numerical result/population/archive arrays. The environment document
contains a bounded privacy-conscious runtime snapshot.

**Development after 1.6.0:** a run with one objective also keeps, in
`result.npz`, the best solution it evaluated and, only when it ran with
`trace=True`, a fourth file, `trace.json`, with every improvement of that
solution. See [Optimize one objective](single-objective.md).

The directory may be moved as a unit. All references are relative and confined
to it. The destination passed to `save_result` must not exist; VAMOS never
overwrites or merges a run.

**VAMOS 1.2.0:** while it saves, VAMOS writes the run into a
sibling `.<name>.vamos-staging-<token>` directory and holds a
`.<name>.vamos-save.lock` file. The lock records the process ID, host and UTC
start time of the save. Both disappear when the save ends, but a process that
dies while saving leaves them behind, and VAMOS never removes them itself. A
later save to that destination then fails with `OutputCollisionError`. The
error names the lock, its holder and any staging directories of that
destination, and says to delete them if that process is no longer running.
In VAMOS 1.1.0 the error said only that another save owned the destination.

**Development after 1.6.0:** on Windows, an antivirus or an indexer can hold a
new file open for a moment, which blocks the save. VAMOS now waits up to 1.5
seconds at each step, for runs and for `create_study`. In VAMOS 1.6.0 and
earlier the save failed with a `PermissionError`, and the run was lost unless it
was still in memory.

## Requested and generated seeds

An explicit seed, including zero, is used unchanged:

```python
result = vamos.optimize("zdt1", seed=0)
print(result.meta["seed"])  # 0
```

Pass `None` to ask VAMOS to generate a seed. Generation happens before any
stochastic execution object is constructed:

```python
result = vamos.optimize("zdt1", seed=None)
actual_seed = result.meta["seed"]
stored = vamos.save_result(result, "runs/generated-seed")

print(stored.manifest.requested_spec["defaults"]["seed"])  # None
print(stored.manifest.resolved_spec["seed"])                # actual integer
```

## Manual results

`OptimizationResult` instances created by `vamos.optimize` already carry their
complete run context. A manually constructed result must provide both the
requested and resolved specs:

```python
stored = vamos.save_result(
    manual_result,
    "runs/manual",
    requested_spec=requested_spec,
    resolved_spec=resolved_spec,
)
```

Without both mappings, saving raises `vamos.IncompleteRunMetadataError`. VAMOS
does not invent a seed or execution configuration from arrays.

**VAMOS 1.2.0:** a run's problem is built in only when it was
requested by registry name, or when it is an instance of the class that the
registry builds for its name. A problem from `vamos.make_problem`, or any other
user code, is recorded with provider `custom_python`, a component ID taken from
the module and qualified name of its function or class (such as
`custom.problem:__main__.my_objective`), and replayability `manual`, whatever
its `name`. VAMOS 1.1.0 recorded such a problem as a built-in component named
after its `name` with `exact` replayability. One named `zdt1` then shared the
task ID of the registered ZDT1, and `reproduce` ran the registered ZDT1
instead of the user's function.

**VAMOS 1.2.0:** saving a result returned by `load_result` again
records a manual copy: replayability `manual` with the reason
`loaded_result_saved_again`, the entry point `vamos.save_result`, and the time
of the new save, with `runtime_ms` 0. The loaded arrays can be changed before
saving, so the copy no longer claims to be the original execution. VAMOS 1.1.0
saved it as an `exact` run of `vamos.optimize` with the original timestamps.

## Loading and verification

Loading is data-only. It does not rerun optimization, resolve plugins, import
recorded custom components, use pickle, invoke a shell, or access the network.
Inspection and verification have the same inert trust boundary. Replay is an
explicit separate operation.

Verification modes are:

- `verify="manifest"`: validate manifest syntax, semantics, task ID, and
  self-hash;
- `verify="required"` (default): also verify artifacts required for loading;
- `verify="all"`: verify every known referenced artifact.

`load_run` returns an immutable manifest and lazy `.result`/`.environment`
access. `load_result` is the convenient numerical path. A failed run remains
inspectable through `load_run`, while `.result` raises `IncompleteRunError`.

## Inspect and verify

Inspect metadata without loading full arrays:

```bash
vamos results inspect runs/zdt1-seed-7
vamos results inspect runs/zdt1-seed-7 --json
```

The summary includes identity, problem/algorithm/backend, requested and
resolved seed, population/budget/outcome, array shapes/dtypes, replayability,
and lineage. It explicitly reports that full artifact verification was not
performed.

Full verification checks integrity, schema/path/NPZ safety, material
environment compatibility, built-in reconstructability, and effective
replayability as separate dimensions:

```bash
vamos results verify runs/zdt1-seed-7
vamos results verify runs/zdt1-seed-7 --require-level exact
```

The Python equivalent is:

```python
from vamos import verify_run

verification = verify_run("runs/zdt1-seed-7", require_level="exact")
print(verification.environment.level)
```

Exact compatibility requires matching VAMOS implementation content, Python
major/minor, material NumPy/SciPy/backend evidence, OS/architecture, BLAS, and
allowlisted thread controls. Missing material evidence does not qualify as
exact. Verification never installs or contacts anything.

**Development after 1.6.0:** when the environment is not the same,
`vamos results verify` and the error of `vamos reproduce` name what changed, for
example `OMP_NUM_THREADS (1 in the run, 4 now)`. In VAMOS 1.6.0 and earlier they
said only that it did not match; `verification.environment.findings` compares
every item in Python.

**Development after 1.6.0:** a saved run also records the processor model, which
verification does not compare. Check it before comparing the times of runs from
different machines or cluster nodes:

```python
from vamos import load_run

print(load_run("runs/zdt1-seed-7").environment["platform"]["cpu_model"])
```

## Exact built-in replay

```bash
vamos reproduce runs/zdt1-seed-7
vamos reproduce runs/zdt1-seed-7 --output runs/replays/zdt1-seed-7
```

Or from Python:

```python
from vamos import reproduce

replay = reproduce(
    "runs/zdt1-seed-7",
    output="runs/replays/zdt1-seed-7",
)
print(replay.exact, replay.output_root)
```

Replay never modifies the source. It creates a new canonical run, uses the
persisted resolved configuration and concrete seed, and never substitutes
current defaults. `F`, `X`, and deterministic auxiliary arrays are compared by
dtype, shape, logical order, and exact bytes. The new manifest stores bounded
source/root lineage and per-array comparison evidence.

Without `--output`, the replay goes to `<source-parent>/replays/<new-run-id>`,
inside the results tree of its source. **VAMOS 1.3.0:** `vamos
summarize`, `vamos open-results` and `discover_runs` in `vamos.ux.analysis`
leave replays out, so a seed is listed once; `discover_runs(...,
include_replays=True)` lists them too, with `RunInfo.replay` set. VAMOS 1.2.0
counted each replay as one more run of its seed.

A replay that does not match its source is still stored as a completed run,
so its outcome reads `succeeded`, and `vamos reproduce` reports the mismatch
with exit code 7. Read the replay's manifest to tell the two apart:
`lineage.comparison.status` is `exact_match` or `mismatch`,
`lineage.comparison.arrays` gives the comparison of each array, and
`replayability.declared_level` is `unavailable` for a mismatch.

This slice executes only same-environment, same-backend registered built-ins.
Custom Python, plugins, cross-backend execution, and best-effort environments
are outside the exact-replay contract, and it never installs dependencies. A pre-execution
refusal creates nothing; a failure after execution begins creates an inspectable
failed canonical attempt.

### Replayable operators

Replay rebuilds the crossover, mutation, selection, initializer and repair of a
run only when each has one of the names below. They are all the operators that
VAMOS provides, except the two that need something of yours: the `custom`
initializer, a function, and the `gradient` repair, the functions of the
constraints. The manifest records the stable name, so every spelling of an
operator replays the same way. An operator that you register is recorded as a
component that replay cannot rebuild, and `vamos reproduce` refuses the run
before executing anything.

**Development after 1.6.0:** the list has every operator. In VAMOS 1.6.0 and
earlier it had only the default ones: `bitflip`, `clip`,
`differential_evolution`, `mixed`, `neighborhood`, `order`, `polynomial`,
`random`, `sbx`, `swap`, `tournament` and `uniform`, with the names `de`, `ox`
and `pm`. Those versions record any other operator, such as `blx_alpha`, `pmx`
or `hux`, as unavailable, so their manifests stay out of replay.

| Configuration name | Recorded as |
| --- | --- |
| `1point` | `one_point` |
| `2point` | `two_point` |
| `aex` | `aex` |
| `alternating_edges` | `aex` |
| `arithmetic` | `arithmetic` |
| `bit_flip` | `bitflip` |
| `bitflip` | `bitflip` |
| `blend` | `arithmetic` |
| `blx_alpha` | `blx_alpha` |
| `blx_alpha_beta` | `blx_alpha_beta` |
| `boltzmann` | `boltzmann` |
| `boundary` | `boundary` |
| `cauchy` | `cauchy` |
| `clamp` | `clip` |
| `clip` | `clip` |
| `creep` | `creep` |
| `cx` | `cycle` |
| `cycle` | `cycle` |
| `de` | `differential_evolution` |
| `differential_evolution` | `differential_evolution` |
| `displacement` | `displacement` |
| `edge` | `edge` |
| `edge_recombination` | `edge` |
| `erx` | `edge` |
| `fuzzy` | `fuzzy` |
| `gaussian` | `gaussian` |
| `halton` | `halton` |
| `hux` | `hux` |
| `insert` | `insert` |
| `inversion` | `inversion` |
| `laplace` | `laplace` |
| `levy_flight` | `levy_flight` |
| `lhs` | `lhs` |
| `linked_polynomial` | `linked_polynomial` |
| `midpoint` | `midpoint` |
| `midpoint_base` | `midpoint` |
| `mixed` | `mixed` |
| `neighborhood` | `neighborhood` |
| `non_uniform` | `non_uniform` |
| `obl` | `obl` |
| `one_point` | `one_point` |
| `opposition` | `obl` |
| `order` | `order` |
| `ox` | `order` |
| `oxd` | `order` |
| `pcx` | `pcx` |
| `pm` | `polynomial` |
| `pmx` | `pmx` |
| `polynomial` | `polynomial` |
| `pos` | `position` |
| `position` | `position` |
| `position_based` | `position` |
| `power_law` | `power_law` |
| `random` | `random` |
| `random_reset` | `reset` |
| `ranking` | `ranking` |
| `reflect` | `reflect` |
| `resample` | `random` |
| `reset` | `reset` |
| `round` | `round` |
| `sbx` | `sbx` |
| `scatter` | `scatter` |
| `scatter_search` | `scatter` |
| `scramble` | `scramble` |
| `segment_inversion` | `segment_inversion` |
| `simplex` | `simplex` |
| `single_point` | `one_point` |
| `sobol` | `sobol` |
| `spx` | `one_point` |
| `sus` | `sus` |
| `swap` | `swap` |
| `tournament` | `tournament` |
| `two_opt` | `two_opt` |
| `two_point` | `two_point` |
| `undx` | `undx` |
| `uniform` | `uniform` |
| `uniform_reset` | `uniform_reset` |
| `whole_arithmetic` | `whole_arithmetic` |
| `wrap` | `wrap` |
| `wrapping` | `wrap` |

### Parallel evaluation

A run with `eval_strategy="multiprocessing"` or `"dask"` (CLI:
`--eval-strategy`) is recorded with replayability `best_effort`, because those
execution paths are not declared deterministic, and `vamos reproduce` refuses
it. The evaluation backend changes only where the objectives are computed, not
the algorithm's random stream. To check such a run, repeat it serially with the
same seed and resolved configuration. For built-in algorithms on a built-in
problem, the serial run returns the same `F` and `X`; in VAMOS 1.6.0 and
earlier, [some problems could differ](../reference/problems.md#one-value-per-solution).
On Windows and macOS, worker processes start by importing the main module, so a
script that calls `optimize(..., eval_strategy="multiprocessing")` must run under
`if __name__ == "__main__":`; see the
[cookbook recipe](cookbook.md#11-multiprocessing-evaluation).

### Runs that end early

**Development after 1.6.0:** a run that a live callback's `should_stop`, Studio's
Stop button or the [`stopping.hv_convergence`](../experiment/stopping_and_archive.md)
block ends before its termination criterion does is recorded with
`outcome.termination_reason` `callback` or `hv_convergence` and with replayability
`manual`, for the reason
`stopped_early`. The resolved configuration does not hold what stopped it, so
`vamos reproduce` refuses the run before any evaluation; repeat it with the same
callback or block. After `load_result`, `result.meta["early_stop"]` has the
reason. A stop at the point where the termination criterion ends the run too does
not count: the last evaluation of the budget, the last generation of `n_gen` or the
generation that reaches the target of `hv`. VAMOS 1.6.0 and earlier recorded
`max_evaluations` and `exact` for these runs, so their replay ran the whole budget
and did not match.

## Numerical safety and limits

NPZ loading always uses `allow_pickle=False`. V1 accepts fixed-width boolean,
integer, unsigned integer, and floating arrays. It rejects executable/object,
string, structured, complex, and datetime dtypes.

Readers validate bounded JSON, artifact count/size, ZIP member layout, NPY
headers, shapes, dtype, total elements/uncompressed bytes, and compression
ratio before materializing arrays. A trusted caller can explicitly provide a
different `vamos.LoadLimits`; limits are never raised automatically.

## Unsupported directories

VAMOS 1.x and 2.x write the public `vamos.run-manifest` `1.0.0` schema, and VAMOS 2.x
reads the runs of both. A directory
without that manifest is rejected with guidance to regenerate the run using the
current version. Schema `1.0.0` is the sole supported reader/writer path.

SHA-256 detects accidental modification; it is not a digital signature.
