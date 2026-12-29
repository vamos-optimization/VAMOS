---
description: Plan, run, resume, inspect and summarize a study of problems, algorithms and seeds, from Python or from the command line.
---

# Run a reproducible study

A durable study freezes a problem-by-algorithm-by-seed matrix before any task runs. It preserves task identity, attempts, state transitions, and verified references to each canonical run.

For a connected learning sequence, start with
[T06: a fair comparative study](../tutorials/t06-fair-study.md), then
[T07: quality and budget](../tutorials/t07-quality-and-budget.md) and
[T08: results to report](../tutorials/t08-study-report.md). This lifecycle guide
remains the detailed reference for planning, execution, inspection, resume and retry.

The important step is not merely calling `StudySpec(...)`: it is deciding **what comparison you intend to make**, fixing that design before execution, checking its cost, and keeping every reported row traceable to the run that produced it.

For a bounded repository-checkout example that you can run unchanged, use the [Run a reproducible study executable journey](../examples.md#run-a-reproducible-study).

## Start from an experimental question

Suppose you want to compare NSGA-II and MOEA/D on ZDT1 and ZDT2 under the same evaluation budget and the same explicit seed schedule.

The maintained teaching journey uses this matrix:

| Factor | Values |
| --- | --- |
| problems | `zdt1`, `zdt2` |
| algorithms | `nsgaii`, `moead` |
| seeds | `0`, `1` |
| maximum evaluations per task | `80` |
| population size | `20` |
| kernel backend | `numpy` |

That is `2 × 2 × 2 = 8` planned tasks and a maximum planned budget of `8 × 80 = 640` objective evaluations.

The numbers are intentionally tiny so the example remains runnable in documentation CI. **Two seeds and 80 evaluations are not evidence that one algorithm is better than another.** For a scientific study, choose the replication count, evaluation budget, indicators, tuning protocol, and statistical analysis according to the question and observed variability rather than copying tutorial values.

## 1. Define the complete matrix explicitly

```python
from vamos import StudySpec

spec = StudySpec(
    problems=["zdt1", "zdt2"],
    algorithms=["nsgaii", "moead"],
    seeds=[0, 1],
    max_evaluations=80,
    pop_size=20,
    engine="numpy",
    eval_strategy="serial",
    on_error="continue",
)
```

`StudySpec` requires the seed sequence explicitly. All defaults selected while resolving the study are frozen into each task's resolved run specification before the study is published.

Using the same seed list for every algorithm makes the random-seed schedule explicit and prevents accidentally comparing different sets of runs. It does **not** by itself create common random numbers or a statistically paired experiment: different algorithms can consume randomness differently.

The example holds population size constant for clarity. That is not a universal rule for algorithm comparison. If algorithms need different scientifically justified settings, freeze those settings or their tuning protocol explicitly rather than forcing an inappropriate common configuration.

### Settings per problem

**VAMOS 1.6.0:** an entry of `problems` can be an object with the problem's own settings. One study can then hold problems with different numbers of objectives or variables, or one problem under several settings:

```python
spec = StudySpec(
    problems=[
        "zdt1",
        {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3obj"},
        {"problem": "dtlz2", "n_obj": 5, "n_var": 14, "label": "dtlz2-5obj"},
    ],
    algorithms=["nsgaii"],
    seeds=[0, 1],
    max_evaluations=2_000,
    pop_size=100,
    engine="numpy",
)
```

An entry takes `problem` and, optionally, `label`, `n_var`, `n_obj` and `problem_kwargs`. A problem name is an entry without settings of its own. The study-wide `n_var`, `n_obj` and `problem_kwargs` still apply to every entry: an entry's `n_var` or `n_obj` replaces the study-wide value for that problem, and its `problem_kwargs` apply over the study-wide ones key by key. In VAMOS 1.5.3 these three fields held one value for the whole study, so ZDT1 and a three-objective DTLZ2 could not share a study.

Summary rows name each entry with `problem_label`: its `label`, or the problem name. Studio, its comparison and SAES export, `study_summary_to_dataframe` and the ablation and benchmark tables group runs by this label, so the entries stay apart; tables built from several studies also keep apart two problems that share a label. Labels must be unique, so two entries of one problem need labels; planning refuses repeated labels with `DUPLICATE_PROBLEM_LABEL`. Labels are presentation only. They do not enter task or plan identity, and a study written with problem names alone plans to the same plan and task IDs as in VAMOS 1.5.3. VAMOS 1.5.3 and earlier cannot load a study whose specification uses entry objects.

### Several configurations of one algorithm

**VAMOS 1.6.0:** `algorithms` can be a mapping from a contender's name to a contender. One study then compares several configurations of one algorithm, such as NSGA-II with SBX and with differential evolution, or a tuned configuration with the default one:

```python
spec = StudySpec(
    problems=["zdt1", "zdt2"],
    algorithms={
        "nsgaii": {"algorithm": "nsgaii"},
        "nsgaii-de": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}},
        "nsgaii-tuned": {
            "algorithm": "nsgaii",
            "space": "nsgaii",
            "values": {
                "offspring_ratio": 1.0,
                "selection": "tournament",
                "tournament_size": 2,
                "external_archive": "none",
                "initial_solutions": "auto",
                "crossover": "sbx",
                "crossover_probability": 1.0,
                "sbx_distribution_index": 5.0,
                "mutation": "polynomial",
                "mutation_probability_factor": 1.0,
                "polynomial_mutation_distribution_index": 20.0,
                "repair": "auto",
            },
        },
    },
    seeds=[0, 1],
    max_evaluations=2_000,
    pop_size=100,
    engine="numpy",
)
```

A contender gives `algorithm` and its configuration in one of two forms:

- `config`: the configuration fields that `algorithm_configs` takes for that algorithm.
- `space` and `values`: a configuration of a built-in parameter space, one of the spaces that `vamos tune` samples (see [Parameter spaces as grammars](../topics/tuning.md#parameter-spaces-as-grammars)). `values` holds a value for each parameter that the configuration activates, as a tuning result reports them. Planning turns it into the algorithm's configuration with the task's population and number of objectives, as tuning does.

A contender with neither runs the algorithm's default configuration. Each task's resolved specification records the configuration it runs, so a replay needs neither the contender's name nor the parameter space. Summary rows name each task's contender in `contender`, which is the algorithm's name in the list form; the plan orders contenders by name. Studio, its comparison and SAES export, `study_summary_to_dataframe` and the ablation and benchmark tables group runs by contender and show its name as given, so `tuned` and `TUNED`, or `nsgaii` and `NSGA-II`, stay two contenders; `"auto"` keeps the name of the algorithm it resolved.

Contender names are presentation, like problem labels. Two contenders that resolve to the same configuration are one task, which planning refuses with `DUPLICATE_CANONICAL_TASK`. A name may be its own algorithm's name but not another algorithm's, nor `auto` in any case, which names the list form's automatic selection (`CONTENDER_NAME_COLLISION`). **Development after 1.6.0:** the name of an algorithm that can run none of the study's problems is accepted, so a contender of a study with several objectives can be called `de`, although [DE](../algorithms/de.md) is now an algorithm for one objective. With contenders, `algorithm_configs` is refused, since each contender carries its configuration, and `"auto"` as an algorithm stays in the list form. Planning also refuses an unknown algorithm (`UNKNOWN_ALGORITHM`), a space that is not a built-in space of the contender's algorithm or of the problem's encoding (`UNKNOWN_PARAMETER_SPACE`, `UNRESOLVED_TASK`), and values that are not a configuration of the space (`INVALID_PARAMETER_VALUES`). As with `algorithm_configs`, a configuration can use only [the operators that exact replay supports](run-artifacts.md#replayable-operators); another one is refused with `UNAVAILABLE_COMPONENT`. **Development after 1.6.0:** they are all the operators of VAMOS, so every configuration of a built-in space can be a contender. VAMOS 1.6.0 and earlier refused those with an operator that no algorithm has by default, such as BLX-α crossover, and cannot run a study that has one.

In VAMOS 1.5.3 an algorithm could appear once in a study, with one configuration from `algorithm_configs`. VAMOS 1.5.3 and earlier cannot load a study whose specification uses contenders.

## 2. Plan before spending the budget

`plan_study(...)` resolves the matrix without creating a study or executing an optimization:

```python
from vamos import plan_study

preview = plan_study(spec, output="studies/comparison")

print(preview.status)
print(preview.task_count)
print(preview.total_evaluation_budget)
print(preview.problem_ids)
print(preview.algorithm_ids)
print(preview.seeds)
```

For the teaching matrix, `task_count` is `8` and `total_evaluation_budget` is `640`.

Use this stage to catch accidental scope growth before a campaign begins. If you add one more algorithm to a study with 10 problems and 30 seeds, you have added 300 tasks; the plan makes that multiplication visible before execution.

`plan_study(...)` is read-only. Its output-path check is advisory and does not reserve the destination, so another process could still occupy that path before creation.

## 3. Publish the plan, then execute it

```python
from vamos import create_study

study = create_study(spec, output="studies/comparison")
assert study.plan_id == preview.plan_id

completed = study.run()
```

`create_study(...)` publishes the durable study and its immutable resolved plan; it does not run an optimization. `run()` is the separate execution step.

Checking the `plan_id` is useful when a workflow has a review or approval step between planning and execution: it confirms that the study you created is the same resolved plan you inspected.

VAMOS 1.5.3 executes a durable study sequentially under a single mutating owner. `eval_strategy` belongs to evaluation inside an individual optimization task; it does not make the study itself a concurrent multi-owner scheduler.

**VAMOS 1.6.0:** `run(workers=N)` runs up to N tasks at a time in worker processes, with the results of a sequential run; see [Worker processes and cancellation](#worker-processes-and-cancellation). The study still has one owner, the process that calls `run`, and each task still evaluates serially.

**VAMOS 1.2.0:** a study executes tasks with serial evaluation only. `StudySpec` still accepts `eval_strategy="multiprocessing"` or `"dask"`, but `plan_study` and `create_study` now reject them with `UNSUPPORTED_EVALUATION_BACKEND`, and reject negative seeds with `INVALID_STUDY_SPEC`; nothing is published. In 1.1.0 those plans were reported `ready` and every task then failed. Use `vamos.optimize(..., eval_strategy=...)` for parallel evaluation of a single run.

On Windows without long paths enabled, keep the output path short: the staging directory and the `tasks/<task hash>/` folders add about 130 characters to it. **VAMOS 1.2.0:** when the path length makes creation fail, the `actual` field of the `ATOMIC_PUBLICATION_FAILED` error says so; see [Troubleshooting](troubleshooting.md#saving-fails-on-windows-with-a-long-path). **Development after 1.6.0:** a study that is moved to a path too long to run there is refused before anything changes, and reading it says that the path is the problem.

## 4. Inspect operational state before interpreting results

```python
report = completed.inspect()

print(report.state)
print(report.counts)
print(report.verified_run_count)
print(report.issues)
```

`inspect()` answers operational questions: which tasks succeeded, which failed or remain unfinished, whether referenced run metadata could be verified, and whether recovery work is required.

**VAMOS 1.3.0:** `load_study(path)` verifies every referenced run completely, so one damaged or missing run makes it raise. To inspect such a study, load it with `verify="metadata"`: the load checks each run's manifest and artifact hashes without reading its arrays, and `inspect()` and `summarize()` report the damaged run as an issue instead of failing. `run()`, `resume()` and `retry()` still reload with complete verification and refuse damaged evidence.

```python
from vamos import load_study

report = load_study("studies/example", verify="metadata").inspect()
print(report.issues)
```

A trusted study that needs larger bounds, such as long `metadata` strings or very large result arrays, takes them once: `load_study` and `create_study` accept `limits=` (a `StudyLoadLimits` for the study documents) and `run_limits=` (a `LoadLimits` for the study's runs), and the returned handle keeps both for every reload by `run()`, `resume()`, `retry()`, `cancel()`, `inspect()` and `summarize()`. VAMOS 1.2.1 and earlier had no tolerant load in the public API, accepted no run limits, and reloaded with the default limits, so a study created with larger limits could be loaded but not inspected or run.

A completed study is not automatically a scientifically adequate study. Operational success means the planned tasks and their evidence are in a coherent durable state; it does not establish convergence, sufficient replication, a meaningful indicator, fair tuning, statistical significance, or practical importance.

## 5. Trace every summary row to its run

`StudySummary` has one deterministic row for every planned task. The row keeps the experimental factors and the run evidence together:

```python
summary = completed.summarize()

for row in summary.rows:
    print(
        row.problem_label,
        row.problem_id,
        row.contender,
        row.algorithm_id,
        row.seed,
        row.evaluation_budget,
        row.state,
        row.evaluations,
        row.selected_run_id,
        row.run_manifest_path,
    )
```

For a successful task, `selected_run_id` identifies the selected successful run and `run_manifest_path` points to its canonical manifest inside the study directory. **VAMOS 1.6.0:** `problem_label` names the task's problem entry, the problem name unless the entry gives a label, and `contender` names its contender, the algorithm's name in the list form; a study created by VAMOS 1.5.3 gets its problem and algorithm names. The summary also carries fields such as `run_manifest_sha256`, `run_metadata_available`, termination information, runtime, and failure information when applicable.

This is the key provenance chain:

```text
experimental factor combination
        ↓
planned task_id
        ↓
selected attempt
        ↓
canonical run_id
        ↓
run manifest and numerical artifacts
```

Do not discard `problem_id`, `algorithm_id`, `seed`, or the run identifiers when exporting results for downstream analysis. A table of indicator values without provenance is much harder to audit or reproduce.

### Quality indicators of each run

**VAMOS 1.6.0:** a study can compute quality indicators for each successful run and keep them with the study:

```python
spec = StudySpec(
    problems=["zdt1", {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3obj"}],
    algorithms=["nsgaii", "moead"],
    seeds=[0, 1],
    max_evaluations=2_000,
    pop_size=100,
    engine="numpy",
    indicators=["hv", "igd_plus"],
    reference_front="vamos",
)
completed = create_study(spec, output="studies/indicators").run()
for row in completed.summarize().rows:
    print(row.problem_label, row.contender, row.seed, row.metrics["hv"], row.metrics["igd_plus"])
```

`indicators` takes `hv`, `igd`, `igd_plus`, `epsilon_additive`, `epsilon_multiplicative` and `avg_hausdorff`, or their aliases such as `igd+`; MooCore computes them (`pip install "vamos-optimization[compute]"`). `reference_front` chooses the packaged reference fronts: `"vamos"` (the default) or `"jmetal"`. When a run succeeds, the study computes the indicators and records them with the attempt; `summarize()` reads them into each row's `metrics`, next to `hv_reached`, and into `indicators`, which gives each one's value or the reason it has none. Summarizing computes nothing. In VAMOS 1.5.3, `metrics` held only `hv_reached`.

Every indicator follows one policy, which the plan records (`plan_study(...).plan.indicators`, and the `indicators` object of `vamos study plan --json`):

- **Front:** the run's feasible solutions (every stored constraint `G <= 0`) that no other one dominates, from its stored `F`.
- **Reference front:** the problem's packaged front for its number of objectives from the chosen source. The plan records its file name, SHA-256 and number of points; a run whose installed file differs gets no value, with the reason `REFERENCE_FRONT_CHANGED`.
- **Hypervolume reference point:** the nadir of the reference front plus 10% of its range in each objective, the point that the command line's hypervolume termination (`--hv-threshold`, which sets `hv_reached`) and `vamos profile` derive from the reference front. The plan records it. Solutions that do not dominate it add no volume, and a run without feasible solutions has hypervolume 0.
- **Normalization:** none; the indicators measure the problem's own objective values.

A problem without a packaged front for its number of objectives gets no indicator, with the reason `NO_REFERENCE_FRONT`, and so does one with `problem_kwargs` (`PROBLEM_OPTIONS`), since the packaged fronts are those of the default options. A run without feasible solutions gets the reason `NO_FEASIBLE_SOLUTION` for the indicators other than the hypervolume. VAMOS never substitutes a value. The indicators do not change the plan or task identities, and a study without them keeps its VAMOS 1.5.3 files. VAMOS 1.5.3 and earlier cannot load a study that computes indicators.

## 6. Separate durable evidence from statistical conclusions

A study summary is a deterministic projection of the planned tasks and canonical run evidence. It is not an automatic leaderboard and does not decide that one algorithm "wins".

Before making comparative claims, define the analysis separately. Typical questions include:

- which performance indicator is appropriate for the problem and objective count;
- whether all algorithms received comparable computational budgets;
- how algorithm-specific hyperparameters were chosen;
- how many independent runs are needed to characterize stochastic variability;
- what statistical comparison and effect-size reporting are appropriate across problems;
- whether failed or incomplete tasks must be resolved before analysis.

The durable study layer gives that analysis a stable evidence base. It deliberately does not replace experimental-design judgment.

## Python lifecycle in one block

```python
from vamos import StudySpec, create_study, load_study, plan_study

spec = StudySpec(
    problems=["zdt1", "zdt2"],
    algorithms=["nsgaii", "moead"],
    seeds=[0, 1],
    max_evaluations=80,
    pop_size=20,
    engine="numpy",
    eval_strategy="serial",
    on_error="continue",
)

preview = plan_study(spec, output="studies/example")  # read-only
study = create_study(spec, output="studies/example")  # no optimization yet
assert study.plan_id == preview.plan_id
completed = study.run()                               # sequential study execution

report = completed.inspect()
summary = completed.summarize()
print(preview.task_count, preview.total_evaluation_budget)
print(report.state, report.counts, report.verified_run_count)
print(len(summary.rows))

loaded = load_study("studies/example")                # data-only
```

`Study` is an immutable snapshot. A mutating method returns a newly loaded snapshot; the previous object does not update in place. Inspection and summary verify and project persisted metadata without materializing result arrays or executing components.

## CLI lifecycle

The configuration file contains one JSON object whose keys match `StudySpec`:

```json
{
  "problems": ["zdt1", "zdt2"],
  "algorithms": ["nsgaii", "moead"],
  "seeds": [0, 1],
  "max_evaluations": 80,
  "pop_size": 20,
  "engine": "numpy",
  "eval_strategy": "serial",
  "on_error": "continue"
}
```

```bash
vamos study plan study.json --output studies/example --json
vamos study create study.json --output studies/example --json
vamos study run studies/example --json
vamos study inspect studies/example --json
vamos study summarize studies/example --format csv --output artifacts/studies/example.csv --json
```

Plan first and review the task count and total budget before `create` or `run`. JSON mode writes one `vamos.study-command-result` document to stdout; diagnostics and warnings go to stderr.

**VAMOS 1.6.0:** the configuration file takes problem entries and contenders as JSON objects, and `indicators` and `reference_front`, as in Python:

```json
{
  "problems": ["zdt1", {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3obj"}],
  "algorithms": {
    "nsgaii": {"algorithm": "nsgaii"},
    "nsgaii-de": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}
  },
  "seeds": [0, 1],
  "max_evaluations": 2000,
  "pop_size": 100,
  "indicators": ["hv", "igd_plus"]
}
```

## Resume and retry

After a crash or a killed process, reload the directory, resume the pending
and interrupted work, and retry the failed tasks if there are any:

```python
from vamos import load_study

study = load_study("studies/example").resume()
if study.inspect().retryable_failed_work:
    study = study.retry(failed_only=True)
```

**VAMOS 1.3.0:** a study whose process was killed after it wrote
its first journal event and before its root checkpoint recorded that event
loads and resumes like one stopped at any later event. VAMOS 1.2.1 and earlier
rejected it with `CHECKPOINT_JOURNAL_INCONSISTENCY`.

**The same environment.** All the runs of a study use one environment, so
`resume()` and `retry()` run nothing unless the current one is the environment of
its earlier runs, failed ones included: the same VAMOS, Python (major and minor version),
NumPy, SciPy, engine package and BLAS, the same operating system and machine
architecture, and the same values of `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS`. Another terminal with another
`OMP_NUM_THREADS`, or an upgrade of VAMOS or NumPy, is enough for a
`ResumeEnvironmentIncompatibilityError` (exit code 7). To finish a study, keep its
Python environment until the last task has run, and set the thread variables in
the script or job that starts it. If the environment is lost, create a new study
for the remaining tasks; `load_study` and `summarize()` still read the finished
ones. A study without any run yet can use any environment whose VAMOS can rebuild
its tasks.

**Development after 1.6.0:** the error names what changed, for example
`Expected {'OMP_NUM_THREADS': '1'}; received {'OMP_NUM_THREADS': '4'}`, also in its
`expected` and `actual` fields. While something differs, `vamos study inspect` gives
it as a warning on standard error and does not suggest `vamos study resume` or
`vamos study retry`. The JSON document of `--json` does not change: it describes the
stored study, and its `next_actions` can name a command that needs that environment.
In VAMOS 1.6.0 and earlier the error said only that the environment was
`compatible` instead of exact, and `inspect` suggested the command that failed.

**A study that another version of VAMOS created.** A study keeps the complete
configuration of every task, and another version of VAMOS may not have one of its
options. **Development after 1.6.0:** `run()` checks every task before the first one
starts. If it cannot rebuild one, it raises `ResumeEnvironmentIncompatibilityError`
(reason `RUN_ENVIRONMENT_INCOMPATIBLE`, exit code 7) and leaves the study as it was;
a part of `vamos study split` has the same check. Run the study with the VAMOS version
that created it, or create it again at another path, from the same configuration file
or with `create_study(load_study("old_study").spec, output="new_study")`. In VAMOS
1.6.0 and earlier such a task failed when its turn came, and no retry could finish it.

The check has a limit: a study that never ran does not record the version that created
it. If all its tasks can be rebuilt, it runs without a warning, with its recorded
configurations and the code of the VAMOS version that runs it, so its results can
differ from those of the version that created it.

`resume()` does nothing when no task is pending or interrupted. `retry()` needs
a failed task that can be retried. On a study whose tasks all succeeded, it
raises `RetryNotAllowedError` (a `StudyError`) with reason
`TERMINAL_TASK_NOT_RETRYABLE`, and `vamos study retry` exits with code 4.
Check `retryable_failed_work` first, as above.

**Development after 1.6.0:** a task that cannot run again no longer keeps the
others from running. `resume()` and `retry()` run the requested tasks that can,
log a warning with the number of tasks left as they are, and refuse the
operation only when none of them can run. A task cannot run again when its
failure is deterministic or when it has used its `max_attempts_per_task`
attempts. In VAMOS 1.6.0 and earlier, one such task made `retry()` refuse the
whole study with `NONRETRYABLE_FAILURE` or `RETRY_LIMIT_REACHED`, although
`retryable_task_ids` named tasks to retry, and one task that ended the process
in every attempt kept `resume()` from running the pending ones. After such a
`resume()` the study stays `paused`, because that task never got a result, and
`inspect()` no longer suggests resuming it.

The CLI equivalents are:

```bash
vamos study resume studies/example --json
vamos study resume studies/example --retry-failed --json
vamos study retry studies/example --failed --json
```

`vamos study inspect studies/example --json` reports `retryable_failed_work`
and `retryable_task_ids`. `vamos study resume --retry-failed`, or
`resume(retry_failed=True)` in Python, resumes and retries in one step, and
does nothing when no task is left to run.

Ctrl+C is different. It cancels the study: the running attempt is recorded as
cancelled, and `cancelled` is final, so `resume()` and `retry()` refuse the
study; create a new one for the work left. A process that is killed or crashes
leaves the study `running`, and `resume()` reconciles it and continues. In
Studio, **Stop** on the Batch Comparison page ends the worker without
cancelling the study, which can then be resumed. **VAMOS 1.3.0:**
`inspect()` and the `vamos study` commands no longer suggest resuming a
cancelled or failed study. VAMOS 1.2.1 and earlier told `vamos study run` users to run
`vamos study resume` after Ctrl+C, which then failed with
`INVALID_STATE_TRANSITION`. A Ctrl+C that arrives before execution starts, or
while `vamos study inspect` or `summarize` reads the study, changes nothing:
the command reports `interrupted` and points to `vamos study inspect` without
claiming that the study was cancelled.

**Development after 1.6.0:** Ctrl+C also cancels a study whose task runs
NSGA-II in the study's own process. In VAMOS 1.6.0 and earlier it did not:
NSGA-II ended early, the study recorded its shortened run as succeeded and went
on with the other tasks. `vamos bench`, `vamos ablation`, `vamos tune` and
`vamos profile` did the same. With `--workers`, the study was cancelled. `bench`
and `ablation` now stop at the cancelled study, whatever the algorithm; they
used to go on with the next one. To find shortened runs in a study that you
already have:

```python
from vamos import load_study

for row in load_study("studies/example").summarize().rows:
    if row.termination_reason == "interrupted":
        print(row.problem_label, row.contender, row.seed, f"{row.evaluations} of {row.evaluation_budget}")
```

The CSV of `vamos study summarize` has the same `termination_reason` column, and
each run's `manifest.json` has `outcome.interrupted`. Leave those runs out of
any comparison; a study cannot repeat a succeeded task, so run them again in a
new study.

Retry is explicit and bounded by `max_attempts_per_task`. VAMOS does not mutate the immutable study plan or silently substitute current convenience defaults.

A retry creates new attempt evidence for the same planned task; it does not quietly turn the study into a different experimental matrix. When analyzing a retried study, retain the selected-attempt and run provenance recorded by the summary.

**VAMOS 1.2.0:** a failed task records its cause. For a VAMOS error, its `message` (in the task, the attempt and the failed run) is the error type and its text on one line, up to 500 characters. Absolute paths are replaced by `<path>`, including paths with spaces, and the field of a typed artifact error is included. For any other exception, only its type is recorded, because its text may hold credentials, tokens or personal paths. The process that runs the study logs the same message at error level under `vamos.experiment.study`, with the type, file name, line and function where each exception in the chain was raised; it never logs the exception text itself. A failure that the same task would repeat is not retryable, and `retry` refuses it with `NONRETRYABLE_FAILURE`: a `ConfigurationError` or problem error, an evaluation that writes non-finite or misshaped objectives or constraints, or a failed reconstruction. Other failures after the optimization starts stay retryable. In VAMOS 1.1.0 every failure stored the same fixed text with no cause, and any failure after the optimization started counted as retryable, so `retry` repeated deterministic failures until `max_attempts_per_task`.

## Worker processes and cancellation

**VAMOS 1.6.0:** this section describes experimental behavior; a
minor release may change it. `run()`, `resume()`, and `retry()` accept
`workers=N`, and `vamos study run`, `resume`, and `retry` accept
`--workers N`:

```python
completed = create_study(spec, output="studies/parallel").run(workers=4)
```

```bash
vamos study run studies/parallel --workers 4 --json
```

The calling process owns the study and starts N worker processes, fresh Python
interpreters that import the same VAMOS installation. Each worker claims the
pending task with the lowest task ID, runs it, and publishes its run, so a task
runs in one worker at a time. Every task runs its persisted resolved
specification with its seed, so the study's task IDs, runs, result arrays, and
summary rows are those of a sequential run; only the order in which tasks
finish, the order of journal events, and the timings differ. Nothing in the
calling script runs again in the workers, so it needs no
`if __name__ == "__main__":` guard. Workers pay off when tasks take seconds or
more: each worker imports VAMOS once, and each task still writes and verifies
its run. Without `workers`, tasks run one at a time in the calling process, as
in 1.5.3.

Another process can follow and stop the study while it runs:

- `load_study(path).inspect()`, `summarize()`, `vamos study inspect`, and
  Studio read the study without writing to it. A read that overlaps a write and
  finds the study between two of its files reads it again, so it reports the
  journal as of some point of the run and never a half-written transition.
- `load_study(path).cancel()` or `vamos study cancel STUDY_DIR` records a
  durable cancellation request and returns the study, still `running`;
  `vamos study cancel` reports `"cancellation_requested": true` and exits 0.
  The process that runs the study stops claiming tasks. A worker process stops
  its task at once; a study run without workers stops at the end of the
  current optimization. The stopped attempts are recorded as cancelled without
  a run, the tasks nobody claimed as cancelled, and the study as `cancelled`;
  tasks that succeeded keep their runs. The command that ran the study returns
  the cancelled study and exits 8. A study that no process runs is cancelled at
  once, as before.
- `run`, `resume`, or `retry` from another process stop with
  `StudyLockedError`, a `StudyError` (exit code 5), reason `ACTIVE_LEASE` or
  `ACTIVE_STUDY_OWNER`, and write no study document. To run more tasks at a
  time, pass `workers` to the process that owns the study.

When a worker process dies, another worker of the same execution recovers its
task at once: it adopts the run the dead worker published, if any, or records
the attempt as interrupted and runs the task again. When the owning process is
killed, its workers stop without writing, the study stays `running`, and
`resume()` recovers every unfinished task the same way. The journal records
each recovery as a `lease_reclaimed` event. A request to cancel that the owner
could not honor before it died is honored by the next `resume()`, and so is a
`cancel()` after it died: the study is cancelled even when the runs it left
complete every task, as the owner would have done. Those runs are kept.

**Development after 1.6.0:** `vamos study inspect` names `vamos study resume` for a
`running` study, in case its process has ended: a killed process cannot record
that. In VAMOS 1.6.0 and earlier it only said to wait for the owner, however long
the process had been dead. If the process is still running, `resume` is refused
with exit code 5 and changes nothing.

Coordination needs a local filesystem on one host. The study keeps
operational files under `coordination/`: the study lock, one lease per running
task, one liveness file per process, and a pending cancellation request. They
are not study documents, and loading, inspection, and summaries never read
them.

## Split a study into parts

**Development after 1.6.0:** this section describes experimental behavior; a
minor release may change it. `vamos study split` makes a study in several parts
that run apart, such as the jobs of a cluster array, and `vamos study merge`
joins them in one study:

```bash
vamos study split study.json --parts 30 --output studies/comparison-parts
vamos study run studies/comparison-parts/part-1        # and each of the others, anywhere
vamos study merge studies/comparison-parts --output studies/comparison
```

```python
from vamos.study_artifacts import merge_study, split_study

parts = split_study(spec, parts=30, output="studies/comparison-parts")
for part in parts:  # or each one in a job of its own
    part.run()
study = merge_study("studies/comparison-parts", output="studies/comparison")
```

The whole study is planned once, before it is divided. Each part, `part-1` to
`part-N`, is a study with some of its tasks, which keep their task IDs, seeds and
resolved specifications, so `run`, `resume`, `retry`, `inspect` and `summarize`
work on it as on any other. The seeds are divided first: with 30 seeds and 30
parts, each part has one seed of every problem and algorithm. With more parts
than seeds, the problems of each seed are divided too, and then the algorithms.
A study has at most one part per task.

`merge` takes the directory of the split, or the directory of each part in any
order, and publishes a new study. It has the specification and the plan of
`vamos study create study.json`, with the same plan ID, and every
attempt and every run of the parts, with their identifiers and times. The parts do
not change. `merge` publishes nothing and names what is wrong, with exit code 4,
when:

- a part belongs to another study, or to a split of this one into another number of
  parts (`PART_OF_ANOTHER_STUDY`), or a study is not a part (`NOT_A_STUDY_PART`);
- a task is in two of the given parts (`REPEATED_TASKS`) or in none
  (`MISSING_TASKS`, which also names the parts to add);
- a task has not finished (`UNFINISHED_TASKS`, which also names the parts to run or
  resume). A task that failed has finished, and the merged study can retry it.

To run a part from the start again, for example one that was cancelled, split the
same file at another output and use the part of that split with the same number.

All the runs of a study use [one environment](#resume-and-retry), also when they
come from several parts. `merge` refuses parts whose runs differ in it
(`PARTS_OF_ANOTHER_ENVIRONMENT`, exit code 7) and names the difference, such as
another `OMP_NUM_THREADS` in one job, or another `modact` in two parts with MODAct
problems. Use one Python environment for every part and set the thread variables in
the script that runs them, as below.

The jobs of an array often land on nodes with different processors. That is the same
environment: `merge` accepts those parts, and `resume` and `retry` continue a part on
another node. The times of the runs are not comparable then, so `merge` logs a
warning with the processor of each part. When you compare running times, ask the
scheduler for one type of node.

### Example: an array of Slurm jobs

Short jobs usually start sooner than long ones, so make parts that end well within
the limit you ask for. Time a few tasks first and work out the number of parts. With
10 problems, 4 algorithms and 30 seeds, there are 1200 tasks; at 6 minutes each and
4 at a time, they take 30 hours, so 30 parts take about 1 hour each and fit in a
limit of 2 hours:

```bash
vamos study split study.json --parts 30 --output studies/comparison-parts
```

`run_part.sh` runs one part, the one with the index of its job in the array:

```bash
#!/bin/bash
#SBATCH --job-name=comparison
#SBATCH --array=1-30
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%a.out

# The same environment for every part: one thread per task, and 4 tasks at a time.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
source .venv/bin/activate

vamos study "${1:-run}" "studies/comparison-parts/part-${SLURM_ARRAY_TASK_ID}" --workers "$SLURM_CPUS_PER_TASK"
```

Submit it from the directory that holds `studies` and `.venv`, and merge the parts
when every job has ended:

```bash
mkdir -p logs
sbatch run_part.sh
vamos study merge studies/comparison-parts --output studies/comparison
vamos study summarize studies/comparison --format csv --output comparison.csv
```

Adapt the time, the memory and the options that your cluster asks for. A job that
reaches its time limit leaves its part `running`, with the runs that it finished.
`merge` then names the parts to resume, and some of the tasks left. Submit those
parts again, for example 7 and 12, with `resume` instead of `run`:

```bash
sbatch --array=7,12 run_part.sh resume
```

Each part has one owner, so the jobs of an array never share one, and
[the locks](#worker-processes-and-cancellation) of a part are used from one node
only. They need a file system with `flock`. If the shared one of your cluster has
none, copy the part to the local disk of the node, run it there and copy it back.

## Ownership boundary

VAMOS 1.5.3 permits one mutating owner per study. Do not run `run`, `resume`, or `retry` concurrently against the same directory. Nothing detects a second owner: two processes can run the same task twice, and one of them usually stops with `EVENT_APPEND_COLLISION` when it finds the journal entry that the other has just written. Execution is sequential; distributed workers, multiprocess ownership, and cross-process cancellation are unsupported. See [Known limitations](../project/known-limitations.md).

**VAMOS 1.6.0:** VAMOS detects the second owner. A study lock and a lease per running task coordinate the processes that work on a study, and a second process's `run`, `resume`, or `retry` stops with `StudyLockedError` before it changes a study document, so a task can no longer run twice. Worker processes and cross-process cancellation are described in [Worker processes and cancellation](#worker-processes-and-cancellation).

**VAMOS 1.2.0:** reading a study while another process runs it (`load_study`, `inspect()`, `summarize()`, `vamos study inspect`, or Studio's Batch Comparison page) no longer fails on the files that process is writing. On Windows, the running process waits for a concurrent read to finish instead of stopping with `CHECKPOINT_WRITE_FAILED`, and the reader waits for a replace to finish instead of failing. A process killed in the middle of a write leaves a `.tmp-` file next to the document; loading ignores it and `resume` deletes it. VAMOS 1.1.0 refused to load such a study until the file was removed by hand.

## Next steps

- [Run artifacts & replay](run-artifacts.md) — inspect and verify the canonical evidence behind an individual task.
- [Understanding optimization results](understanding-results.md) — interpret `X`, `F`, fronts, populations, and archives inside a run.
- [Algorithms & Backends](../reference/algorithms.md) — make algorithm/backend choices explicit before a comparison.
- [Analysis & Visualization](../topics/analysis.md) — move from durable execution into downstream result analysis.
- [Stability and versioning](../project/stability-and-versioning.md) — understand the 2.x compatibility surface.
