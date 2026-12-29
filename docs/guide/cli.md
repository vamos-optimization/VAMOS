---
description: Commands, configuration files, output and exit codes of the vamos command line.
---

# CLI and config files

Install the [published package](installation.md) before using these commands.
The examples target VAMOS 1.6.0; use `vamos --help` or `vamos <command> --help`
for the parser in your installed version.

| Command family | Status in 1.6.0 | Use it for |
| --- | --- | --- |
| Main optimization runner | **Stable** core invocation | One run or a configured problem set |
| `results inspect`, `results verify`, `reproduce` | **Stable** | Canonical run inspection, integrity, and exact replay |
| `study plan/create/run/inspect/resume/retry/summarize` | **Stable**, single-owner | Durable experiment matrices |
| `quickstart`, `summarize`, `open-results` | **Experimental** | Interactive onboarding and convenience helpers |
| `bench`, `tune`, `ablation`, `profile`, `zoo`, `studio`, `check` | **Experimental** | Optional workflows and diagnostics |

Stable commands have compatibility guarantees under the
[stability policy](../project/stability-and-versioning.md). Experimental
workflows may change in a minor release. Dask, third-party integrations, and
visualization remain Experimental even when selected through the main runner.

**VAMOS 1.4.0:** the experimental `vamos assist` command is
removed with the `vamos.assist` package, and VAMOS no longer calls any LLM
provider. Use `vamos quickstart` to write a config file, or
`vamos study plan` to check a study before running it.

Quickstart wizard
-----------------

The **Experimental** wizard writes a config file and executes a single run:

```bash
vamos quickstart
```

If you are new to Python, start with [Minimal Python](minimal-python.md).

List available templates:

```bash
vamos quickstart --template list
```

Run a template non-interactively:

```bash
vamos quickstart --template physics_design --yes --no-plot
```

Skip optional dependency warnings:

```bash
vamos quickstart --no-preflight
```

Template keys (short list):

- `demo`: quick benchmark demo (ZDT1)
- `physics_design`: mixed-variable structural design (welded beam)
- `bio_feature_selection`: real-data feature selection (requires `examples` extra)
- `chem_hyperparam_tuning`: SVM hyperparameter tuning (requires `examples` extra)

The config is saved under `results/quickstart/` and can be re-run with `vamos --config <path>`.

**VAMOS 1.2.0:** a seed whose run directory already exists cannot
be reused. Without `--seed`, quickstart takes the first free seed from the
template's (42, then 43, ...) and says so. With a taken `--seed`, it stops with
exit code 8 before writing its config. Its closing `Re-run:` line adds a free
`--seed` to the command. VAMOS 1.1.0 always used seed 42, so a second run, or
its own `Re-run:` command, optimized and then failed when saving.

**Development after 1.6.0:** a `--budget` or `--pop-size` below 1, or a negative
`--seed`, stops quickstart with exit code 2. VAMOS 1.6.0 and earlier used the
default value instead, without a warning. A config that `--validate-config`
refuses, for example with an unknown problem, a population of 1 or
`--algorithm smpso --problem zdt5`, also stops it with exit code 2, and no longer
leaves a file that cannot be run.

Results helpers
---------------

The **Experimental** convenience helpers summarize or open run folders.
For stable data access, use the canonical commands in the next section.

Summarize recent runs:

```bash
vamos summarize --results results
```

**Development after 1.6.0:** `evals_per_sec` also has a value for the runs of a study and
of `save_result`, from their evaluations and time. Without runs, `--format json` prints
`[]`, and the sentence that says so goes to standard error.

Show only the latest run:

```bash
vamos summarize --latest
```

Open the latest run folder:

```bash
vamos open-results --open
```

## Canonical run commands (Stable)

Inspect one canonical run without materializing arrays:

```bash
vamos results inspect results/ZDT1/nsgaii/numpy/seed_7
vamos results inspect results/ZDT1/nsgaii/numpy/seed_7 --json
```

Fully verify integrity and exact replay compatibility without optimization:

```bash
vamos results verify results/ZDT1/nsgaii/numpy/seed_7
vamos results verify results/ZDT1/nsgaii/numpy/seed_7 --require-level exact
```

Execute a verified same-environment built-in replay as a new canonical run:

```bash
vamos reproduce results/ZDT1/nsgaii/numpy/seed_7
vamos reproduce results/ZDT1/nsgaii/numpy/seed_7 --output results/replays/zdt1-seed-7
```

Add `--json` to any of these commands for one machine-readable stdout
document. Replay never overwrites or modifies its source.

Durable studies
---------------

Resolve a durable study before creating a directory or executing an objective:

```json
{
  "problems": ["zdt1", "zdt2"],
  "algorithms": ["nsgaii"],
  "seeds": [0, 1],
  "max_evaluations": 10000,
  "pop_size": 80
}
```

```bash
vamos study plan study.json
vamos study plan study.json --output studies/comparison-01
vamos study plan study.json --json
vamos study create study.json --output studies/comparison-01
vamos study run studies/comparison-01
vamos study inspect studies/comparison-01 --json
vamos study summarize studies/comparison-01
vamos study summarize studies/comparison-01 --format csv --output artifacts/studies/tasks.csv
```

Planning is read-only: it creates no study, runs no task, and does not reserve
the proposed output. Its `plan_id` and task IDs match later Python
`vamos.create_study(...)` creation from the same `StudySpec`. Every study
command emits exactly one `vamos.study-command-result` version `1.0.0`
document in JSON mode. Creation and execution are separate. `inspect` and an
in-memory `summarize` are read-only; JSON/CSV summary files are written only
when `--output` is explicit and never overwrite an existing path.

**VAMOS 1.6.0:** an entry of `problems` can be an object with the
problem's own settings, such as `{"problem": "dtlz2", "n_obj": 3, "label":
"dtlz2-3obj"}`; see [Settings per problem](studies.md#settings-per-problem).
`algorithms` can be an object of named contenders, several configurations of
one algorithm; see
[Several configurations of one algorithm](studies.md#several-configurations-of-one-algorithm).
`indicators` and `reference_front` ask for the quality indicators of each
successful run; see [Quality indicators of each run](studies.md#quality-indicators-of-each-run).

**VAMOS 1.2.0:** without `--json`, `vamos study summarize` prints
its task table: one row per task with its index, state, problem, algorithm,
seed and evaluations. Its suggested next step reads
`vamos study inspect STUDY_DIR`. In VAMOS 1.1.0 it printed only the study
header, without the table, and suggested a bare `inspect`.

Use `vamos study resume STUDY_DIR` for eligible pending/interrupted work and
`vamos study retry STUDY_DIR --failed` for explicit bounded failed-task retry.
One process at a time owns a study's mutation. VAMOS 1.5.3 had no
cross-process cancel command; foreground Ctrl+C uses graceful durable
cancellation, and a cancelled study cannot be resumed
(see [Resume and retry](studies.md#resume-and-retry)).

**VAMOS 1.6.0:** `vamos study run`, `resume`, and `retry` accept
`--workers N` to run up to N tasks at a time in worker processes, and the new
`vamos study cancel STUDY_DIR [--json]` cancels a study, or asks the process
that runs it to cancel it. Both are experimental. A second `run`, `resume`, or
`retry` while another process runs the study exits 5 without changing it. A
cancellation request exits 0 with `"cancellation_requested": true` in its
payload, and the command that ran the study then exits 8; cancelling a study
that nothing runs exits 8 at once. See
[Worker processes and cancellation](studies.md#worker-processes-and-cancellation).

**Development after 1.6.0:** `vamos study split CONFIG --parts N --output DIR
[--json]` makes a study in N parts that run apart, such as the jobs of a cluster
array, and `vamos study merge PART_DIR... --output STUDY_DIR [--json]` joins the
finished parts in one study. Both are experimental. `merge` publishes nothing and
exits 4 when a part belongs to another study or a task is repeated, missing or
unfinished, and exits 7 when the parts ran in different environments. See
[Split a study into parts](studies.md#split-a-study-into-parts), with an example for
Slurm.

**VAMOS 1.3.0:** a Ctrl+C that arrives while the study writes a
journal event and the checkpoints that record it takes effect once those writes
finish, so the cancelled study always loads. Before, a Ctrl+C right after
`execution_started` could leave the root checkpoint behind the journal, and
`vamos study run` then failed with `CANCELLATION_PUBLICATION_FAILED`.

Main runner
-----------

Use `vamos` for single runs and problem sets.

Quick walkthroughs
------------------

Single run (default output under `results/`):

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 5000 --population-size 80 --seed 7
```

Python equivalent (preferred for scripting):

```python
from vamos import optimize

result = optimize("zdt1", algorithm="nsgaii", max_evaluations=5000, pop_size=80, seed=7)
```

After a single run, the runner (and `vamos quickstart`) prints
`Hypervolume (reference [...]): ...`; a command with several runs prints the
reference point under its summary table. That point comes from the fronts of
the same command: for each objective, the worst value among the runs of that
problem plus 10% of its magnitude (at least 0.1). Compare these values only
between runs of one command. Another command derives another point, so a longer
run can print a lower hypervolume than a shorter one. To compare runs of
different commands, compute the hypervolume against one fixed reference point,
as in [Compute hypervolume](cookbook.md#19-compute-hypervolume).

**Development after 1.6.0:** the fronts are the non-dominated feasible solutions
of each run or, when none is feasible, the least violated ones. The saved `X` and
`F` are the final population (see
[the command line and `optimize`](../reference/algorithms.md#the-command-line-and-optimize)),
and in VAMOS 1.6.0 and earlier NSGA-II's whole population counted, so an
infeasible solution could raise the printed value.

**Development after 1.6.0:** the command computes the exact hypervolume only
where it takes seconds, because its cost grows exponentially with the number of
objectives. With MooCore, which the `compute` extra installs, that means any
front with up to five objectives, and at most 1000 points with six, 200 with
seven, 100 with eight, 75 with nine, 50 with ten, 20 with 11 to 15 and 10 with
more. For a larger front it prints
`Hypervolume, approximate (reference [...]): ...`, or the column `HV approx` in
the summary table. That value comes from `HVApproxIndicator` with
`samples=100000` (see
[Hypervolume, exact and approximate](../topics/analysis.md#hypervolume-exact-and-approximate));
do not compare it with an exact one. One command uses the same method for all
its runs of a problem. Without MooCore the exact value is computed for any front
with up to three objectives, and for at most 100 points with four, 50 with five,
20 with six or seven and 5 with more; otherwise the command says that it did not
compute the hypervolume. It does the same above 31 objectives, MooCore's limit.
VAMOS 1.6.0 always computed the exact value after saving the results. With the
default population of 100 the command did not end in 100 seconds with 12
objectives, nor in 60 with six and no MooCore, and above 31 objectives it ended
with an error. The saved results were complete in every case.

Run a predefined continuous problem set with one compatible algorithm:

```bash
vamos --problem-set zdt --algorithm nsgaii --max-evaluations 3000 --seed 7
```

The `families` preset mixes real and permutation problems, so it is not
compatible with every algorithm selected by `--algorithm both`. Check the
[capability matrix](../reference/algorithms.md#capability-matrix) before
combining problem sets and algorithms.

Compare backends on one problem:

```bash
vamos --problem zdt1 --experiment backends --max-evaluations 2000
```

Install optional kernels with
`python -m pip install "vamos-optimization[compute]==1.6.0"`.
The `--experiment backends` comparison skips unavailable optional kernels with
a warning. An explicit single-run `--engine numba` or `--engine moocore`
instead fails if that dependency is missing; it never switches silently.

Multiprocessing evaluation for expensive problems:

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 8000 --eval-strategy multiprocessing --n-workers 4
```

**VAMOS 1.2.0:** the run keeps one pool of worker processes from
its first evaluation to its end, instead of starting one per generation, and
without `--n-workers` it uses the number of CPUs, at most 8. It only pays off
when each evaluation is expensive. See
[Multiprocessing evaluation](cookbook.md#11-multiprocessing-evaluation).

Enable Experimental live visualization and save plots (requires the
[`analysis` extra](installation.md#optional-extras)):

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 2000 --live-viz --plot
```

Early stop when hypervolume reaches a target fraction:

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 15000 --hv-threshold 0.9
```

**VAMOS 1.2.0:** the target is a fraction of the reference front's
hypervolume measured against the front's nadir plus 10% of its range in each
objective (1.1 after normalization, as in pymoo and jMetal). VAMOS 1.1.0 and
earlier added at least 5 to every objective, so a target of 0.5 was met by a
random ZDT1 population; thresholds from those versions are not comparable.

Run every built-in algorithm on one problem:

```bash
vamos --problem zdt1 --algorithm both --max-evaluations 2000
```

**VAMOS 1.2.0:** the Experimental third-party baselines are
removed: `--include-external`, `--external-problem-source`, the
`pymoo_nsga2`, `jmetalpy_nsga2` and `pygmo_nsga2` algorithm names, and the
`research` extra that installed them. VAMOS 1.1.0 added those NSGA-II runs to
`--algorithm both` on ZDT1 when given `--include-external`.

**VAMOS 1.2.0:** a failed run no longer stops `--algorithm both`
or `--problem-set`. The error is logged, the remaining runs and the summary
complete, and the command then exits with a nonzero status that lists the
failed runs. RVEA derives its reference-vector partitions from
`--population-size`, so the default population of 100 runs on two objectives.
A population with no exact Das-Dennis lattice for the problem's objectives,
such as 100 on three objectives, is rejected before optimizing, and the error
names the nearest valid sizes (91 or 105).

**Development after 1.6.0:** Ctrl+C during an NSGA-II run saves what it has
found, marked `interrupted` in its manifest and in `vamos summarize`, and then
stops the command with a nonzero status: no other algorithm or problem runs. A
second Ctrl+C stops at once and saves nothing, and so does the first one with
`--eval-strategy multiprocessing`. The other algorithms always stop at once.
VAMOS 1.6.0 and earlier went on with the next run and ended with status 0.

**VAMOS 1.6.0:** such a population runs the Riesz s-energy set
of seed 0, from the number of objectives to 5000 individuals, as `optimize`
does. MOEA/D's weights without a `weight_vectors` option are those of
`optimize` too, the lattice of the population or the Riesz s-energy set,
instead of the directory of packaged jMetal files, which the command line
read for every MOEA/D run and where it saved the lattices it generated (see
[reference and weight vectors](../reference/algorithms.md#reference-and-weight-vectors)).

Walkthrough: run and inspect outputs
------------------------------------

1) Run a single optimization:

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 5000 --population-size 80 --seed 7
```

2) Inspect the canonical artifact under `results/` (default):

- `manifest.json`: requested/resolved configuration, actual seed, outcome, provenance, and hashes
- `result.npz`: objective, decision, constraint, population, and archive arrays
- `environment.json`: bounded runtime environment details

3) Save plots as presentation output outside the canonical run leaf. Use
another seed (or another `--output-root`): the run of step 1 already holds
`results/ZDT1/nsgaii/numpy/seed_7`, and a run directory is never overwritten.

```bash
vamos --problem zdt1 --algorithm nsgaii --max-evaluations 5000 --population-size 80 --seed 8 --plot
```

**VAMOS 1.2.0:** every run directory of the command is checked
before the first optimization. If one already exists, or two runs of the
command would share one, the command exits with code 8, the output-collision
code of `vamos results` and `vamos reproduce`, without optimizing anything.
VAMOS 1.1.0 optimized first and then stopped with a traceback and exit code 1
when saving, and a series stopped at the first collision.

Key flags
---------

- `--algorithm`: agemoea, ccmo, cmoeams, ctaea, gde3, ibea, moead, nsgaii, nsgaiii, paes, pesa2, pps, rvea, smpso, smsemoa, spea2, top, or both. **Development after 1.6.0:** `de`, `shade`, `lshade`, `ils`, `sa`, `vns`, `tabu`, `cmaes`, `pso`, `ga`, `cro` and `crosl`, for problems with one objective; `both` runs, for each problem, the algorithms that take its number of objectives and its encoding, ILS, SA, VNS and tabu search ignore `--population-size`, and L-SHADE, CMA-ES and PSO start from `--population-size` solutions, 100 when it is not given, instead of the number of their papers
- `--engine`: numpy | numba | moocore | auto. The deterministic default is `numpy`; `auto` prefers available Numba with a NumPy fallback. See the [automatic engine policy](../reference/algorithms.md#automatic-engine-selection) for the selection and replay rules in VAMOS 1.6.0.
- `--problem`: any registry key (see [Problems](../reference/problems.md))
- `--problem-set`: predefined sets (e.g., `families`)
- `--validate-config`: validate `--config` with the checks that precede a run and exit
- `--output-root`: directory for run artifacts (default: `results/`)
- `--no-preflight`: skip optional dependency warnings
- `--population-size`, `--offspring-population-size`
- `--max-evaluations`
- `--hv-threshold` and `--hv-reference-front` (**VAMOS 1.3.0:** a CSV path, or `jmetal` for jMetal's packaged front of ZDT and DTLZ, see [Reference fronts](../reference/problems.md#reference-fronts))
- `--selection-pressure`
- `--external-archive-size` and `--external-archive-pruning`: the [external archive](../reference/algorithms.md#results-and-cardinality) of NSGA-II, SMPSO and SPEA2. The other algorithms run without one. **Development after 1.6.0:** a warning says so also when the size comes from a config file (`external_archive_size` in `defaults` or `problems.<name>`) or with `--algorithm both`, and when a pruning comes without a size. In VAMOS 1.6.0 and earlier only the option with a single algorithm warned.
- `--eval-strategy`: serial | multiprocessing (with `--n-workers`) | dask (Experimental; with `--dask-address`, see [Dask](../scaling/dask.md))
- `--live-viz` with `--live-viz-interval`, `--live-viz-max-points`
- `--plot`: save Pareto front plots after runs, as `pareto_front_<date>-<time>.png`
  in the problem's folder of `--output-root`. **Development after 1.6.0:** it works
  with Matplotlib 3.9 or later; in VAMOS 1.6.0 and earlier, `--plot` and
  `vamos quickstart`, which plots unless `--no-plot` is given, saved the runs and
  then failed with `AttributeError`
- Variation overrides per algorithm (examples):
  - `--nsgaii-crossover sbx --nsgaii-crossover-prob 1.0 --nsgaii-mutation polynomial --nsgaii-mutation-prob 1/n`
  - `--moead-crossover sbx --moead-mutation polynomial --moead-aggregation pbi`
  - `--smsemoa-mutation polynomial --nsga3-crossover sbx`

**VAMOS 1.2.0:** the `--nsga3-*` options and a `defaults.nsgaiii`
block of a config file reach NSGA-III; before, NSGA-III ignored them and used
SBX (probability 1.0, eta 20) and polynomial mutation (1/n, eta 20). An
operator parameter such as `--nsgaii-crossover-prob` needs the operator it
configures (`--nsgaii-crossover sbx`). Before running, the CLI also rejects a
negative `--seed`, a `--n-var` or `--n-obj` below 1, a different `--n-obj` or
`--n-var` on a problem with a fixed number of objectives or variables (see the
[problem catalog](../reference/problems.md)), a `--selection-pressure` larger than the
population a problem runs with (after its `problems.<name>` overrides), and `--track-genealogy` with an algorithm that records no genealogy. It
warns about algorithm-specific flags that the selected algorithm ignores.

**VAMOS 1.5.0:** NSGA-III selects its parents at random, as
`NSGAIIIConfig.default()` does, and `--selection-pressure` no longer sizes a
tournament for it; a `selection` of `tournament` with its `size` in the
`nsgaiii` block of a config file runs jMetal's NSGA-III tournament (see
[NSGA-III](../algorithms/nsgaiii.md#variants-and-their-effect)).

**VAMOS 1.2.0:** `--track-genealogy` (or `track_genealogy` in a
config file) works with NSGA-II, MOEA/D, SMS-EMOA, NSGA-III, SPEA2, IBEA and
SMPSO; AGE-MOEA and RVEA record no genealogy, so the CLI rejects it with them
and with `--algorithm both`. VAMOS 1.1.0 accepted it only with NSGA-II. In
the Python API, the genealogy of IBEA, MOEA/D and SPEA2 now follows the
survivors of each generation (in 1.1.0 it reported that no offspring reached
the final front), and NSGA-III and IBEA record both parents of each SBX child.

Config files (YAML/JSON)
------------------------

Use `--config path/to/spec.yaml`; CLI flags override file values.

```yaml
version: "1"
defaults:
  title: My run
  algorithm: nsgaii
  engine: numpy
  population_size: 120
  max_evaluations: 20000
  moead:
    crossover: {method: sbx, prob: 1.0, eta: 20}
    mutation: {method: pm, prob: "1/n", eta: 20}
problems:
  zdt1:
    hv_threshold: 0.8
  bin_knapsack:
    algorithm: nsgaii
    n_var: 30
    population_size: 150
    nsgaii:
      crossover: {method: uniform}
      mutation: {method: bitflip, prob: "1/n"}
```

The `moead` block applies only when MOEA/D is selected, for example with
`--algorithm moead`. `hv_threshold` is in the block of `zdt1` because it needs a
reference front, and `bin_knapsack` has none: in `defaults` it would apply to
both, and `bin_knapsack` would stop with an error that asks for
`hv_reference_front`.

**Development after 1.6.0:** an option on the command line wins over every value
of the file, those of `problems.<name>` included. With the file above,
`--problem bin_knapsack --population-size 40 --seed 3` runs 40 solutions with
seed 3 and keeps the other settings of the block. An operator option changes only
the parameter that it names, as explained below for `defaults`. In VAMOS
1.6.0 and earlier a problem block won over the options without a warning: that
command ran 150 solutions, `--algorithm smsemoa` still ran NSGA-II, and a sweep of
`--seed` over a block with a `seed` repeated the same run. The folder of the run
and `manifest.json` say which algorithm, seed and settings ran.

**VAMOS 1.2.0:** a key repeated in the same mapping of a YAML or
JSON config file is an error; VAMOS 1.1.0 kept the last value without warning.
**Development after 1.6.0:** the merge key `<<` counts as any other, and the
file of `vamos bench --config` is read with the same rule. Merge several anchors
with one key and a list, `<<: [*budget, *size]`: with two `<<` in the same
mapping, PyYAML 6.0.5 keeps only the last one. If two anchors of the list hold
the same key, PyYAML 6.0.5 takes the first, as YAML says, and earlier versions
took the last.
Keys under `problems` are case-insensitive, like the problem registry:
`ZDT1` applies to `zdt1`, and two keys that differ only in case are an error.
In VAMOS 1.1.0 `problems.ZDT1` passed validation but none of its overrides
reached the run. The `stopping` and `archive` blocks merge key by key across
`defaults`, the top level and `problems.<name>`; see
[Stopping and archive](../experiment/stopping_and_archive.md).

**VAMOS 1.2.0:** `algorithm`, `engine`, `eval_strategy`,
`external_archive_pruning`, `problem_set` and `experiment` take the values of their command-line option, in `defaults` and
in `problems.<name>`. `engine` and `eval_strategy` may use any case, such as
`NUMPY`, as in VAMOS 1.1.0; the other keys need the exact spelling, such as
`nsgaii`. Any other value stops the command, and `--validate-config`, with exit
code 2 and an error that names the key, the value and the valid values. In
VAMOS 1.1.0 a config file skipped the check that
the command line makes: an unknown `algorithm` printed `No runs were executed`
and exited with code 0, an unknown `engine` or pruning policy stopped the run
with a traceback, `experiment` in a problem block was ignored, and `--validate-config` accepted most of them.

**Development after 1.6.0:** the numbers of a config file are checked in the same
way, in `defaults` and in `problems.<name>`. An option that takes an integer
accepts any whole number, such as `200`, `200.0` or `"200"`. A list, a mapping,
`true` or `40.5` stops the command, and `--validate-config`, with exit code 2 and
an error that names the key. In VAMOS 1.6.0 and earlier `--validate-config`
accepted some of them, such as `seed: 3.0`, and the run stopped with a traceback.

**VAMOS 1.2.0:** an operator that names the algorithm's default
operator keeps the default parameters it does not set. With NSGA-II,
`crossover: {method: sbx, eta: 5}` is SBX with probability 0.9 and eta 5, and
MOEA/D's `crossover: {method: de, f: 0.7}` keeps `cr: 1.0`. An operator with
another name gets exactly the parameters given, completed by that operator's
own defaults. Inside an operator, a
parameter set to `null` takes its default. A `problems.<name>` operator
replaces the `defaults` one whole, and an entry set to `null` there, or
`repair: auto`, keeps the value already in effect. In VAMOS 1.1.0 every
operator override replaced the default operator, so changing only `eta` also
lowered the SBX probability from 1.0 to 0.9, and the saved configuration did
not record it.

**Development after 1.6.0:** the operators under `defaults.<algorithm>` reach
the run as they are written, like those under `problems.<name>`, and a
command-line option changes only the parameter that it names:

- `--nsgaii-mutation-eta 30` keeps the operator, the probability and the other
  parameters of the file.
- An option that names the operator of the file, such as `--nsgaii-crossover sbx`,
  keeps the parameters that the file gives it.
- An option that names another operator discards the parameters of the file's one.
- A mutation probability, such as `--nsgaii-mutation-prob 0.5`, also takes the
  place of a `prob_factor` or `mutation_prob_factor` of the file.

In VAMOS 1.6.0 and earlier, the `defaults` blocks of NSGA-II, MOEA/D, SMS-EMOA,
NSGA-III, AGE-MOEA and RVEA lost two kinds of crossover and mutation parameters
without a warning, and the operator ran with its own defaults:

- a mutation probability written as a number: `prob: 0.3` ran as `1/n`, whereas
  `prob: "1/n"` and `prob: "0.3"` were applied;
- a parameter without a command-line option, such as `f` and `cr` of `de`, those
  of `pcx`, or the `sigma` of `gaussian`.

`manifest.json` records the values that each run used. A misspelt parameter under
`defaults`, or a probability outside `[0, 1]`, now stops the command; it was lost too.

**VAMOS 1.2.0:** every field of an algorithm block reaches the
algorithm configuration, in `defaults` and in `problems.<name>` (which wins).
Examples include MOEA/D's `neighbor_size`, `delta`, `replace_limit` and
`batch_size`, NSGA-III's `reference_directions`,
SMS-EMOA's `reference_point` and `eliminate_duplicates`, SMPSO's
`archive_size`, NSGA-II's `steady_state` (in VAMOS 1.6.0 and earlier, with
`offspring_population_size: 1`), and `constraint_mode`, `result_mode`,
`initializer` and `mutation_prob_factor` for every algorithm. They are
validated as in the Python configurations: an out-of-domain value in any
problem stops the command before any run, and fields that conflict with each
other stop it, with exit code 2, when the configuration is built.

NSGA-II generates as many offspring as its population unless
`offspring_population_size` says otherwise, so `bin_knapsack` in the first
example of this section runs with 150 of each. **Development after 1.6.0:** the
size follows a `population_size` of `problems.<name>`. In VAMOS 1.6.0 and earlier
it kept the population of `defaults`, or of `--population-size`: that problem ran
with 150 solutions and 120 offspring. To repeat such a run, set
`offspring_population_size` in the problem's block.

**VAMOS 1.5.0:** RVEA's block takes `reference_vectors`, and
MOEA/D's `weight_vectors` and NSGA-III's `reference_directions` take
`inner_divisions` (see
[reference and weight vectors](../reference/algorithms.md#reference-and-weight-vectors)).
With a weight file, RVEA runs a population that is not a lattice:

```yaml
version: "1"
defaults:
  algorithm: rvea
  population_size: 100
  rvea:
    reference_vectors: weights/W3D_100.dat  # a file, or a directory of jMetal's W<m>D_<n>.dat files
```

Fields that the config sets elsewhere are rejected:
- `pop_size`: use `population_size`;
- `offspring_size`: use `offspring_population_size`;
- `external_archive`: use the `archive` block;
- `track_genealogy`: set it in `defaults` or the problem block;
- the Python callbacks `generation_callback`, `generation_callback_copy` and
  `parent_selection_filter`.

In VAMOS 1.1.0, `--validate-config` accepted all of these fields and the run
ignored most of them without warning: for example, `moead: {neighbor_size: 7}`
ran with 20. For NSGA-II, MOEA/D, SMS-EMOA, NSGA-III, AGE-MOEA and RVEA, a
`defaults` block also lost every field that no command-line option reads (a
command-line option reads crossover and mutation, plus NSGA-II's repair and
MOEA/D's aggregation), its `selection` and `repair` included.

**Development after 1.6.0:** a mutation probability of `problems.<name>`, such as
`mutation: {method: pm, prob: 0.5}`, wins over a `mutation_prob_factor` of
`defaults`. In VAMOS 1.6.0 and earlier the factor stayed and set the probability
of that problem too, without a warning. Within one block, the factor takes the
place of `prob`, as before.

**VAMOS 1.2.0:** `hv_threshold` (or `--hv-threshold`) stops only
NSGA-II early. With another algorithm the run logs a warning and uses its full
evaluation budget; with `--algorithm both`, only the NSGA-II run can stop early.

Validate a config without running:

```bash
vamos --config configs/experiment.yaml --validate-config
```

**VAMOS 1.2.0:** `--validate-config` runs every check that precedes
the first run: the option values (for example a negative `max_evaluations` or
a crossover `prob` above 1), each selected problem's settings after its
`problems.<name>` overrides, its algorithm fields, and its `stopping` and
`archive` hooks. It prints `Config OK.` and exits with code 0 only when they
pass; otherwise it exits with code 2 and the error. An error about an option
whose value comes from the config file names its key, such as
`defaults.nsgaii.crossover.prob`. In VAMOS 1.1.0 it checked only the keys, so a
config could pass and then fail when run.

Run a config with a CLI override:

```bash
vamos --config configs/experiment.yaml --algorithm smsemoa --max-evaluations 10000
```

Other subcommands
-----------------

The following commands are **Experimental**. Run `vamos help` for the full list.
Install any required [optional extras](installation.md#optional-extras) first.

- Self-check: `vamos check`
- Benchmarking: `vamos bench --list` and `vamos bench ZDT_small --algorithms nsgaii moead --output report/`
- Fast benchmark verification: `vamos bench ZDT_small --algorithms nsgaii --output report/ --smoke`
- Tuning: `vamos tune --instances zdt1,zdt2,zdt3 --algorithm nsgaii --backend optuna --backend-fallback random --split-strategy suite_stratified --budget 5000 --tune-budget 200 --n-jobs -1`
- Ablation plans: `vamos ablation --config configs/ablation.yaml`
- Profiling: `vamos profile --problem zdt1 --engines numpy,numba --budget 2000 --output report/profile.csv`
- Problem zoo: `vamos zoo list`, `vamos zoo info zdt1`, `vamos zoo run zdt1 --algorithm nsgaii --budget 3000`; **VAMOS 1.5.1:** `vamos zoo fetch-fronts` downloads the MODAct reference fronts that VAMOS does not package (see [Downloading the other MODAct fronts](../reference/problems.md#downloading-the-other-modact-fronts))
- Studio (interactive, needs `studio` extra): read the [Studio walkthrough and launcher limitation](studio.md) before starting.

**VAMOS 1.2.0:** `vamos --version` prints the installed version.
`vamos check` prints one line per check, without the summary of each tiny run,
and a failed NumPy check exits with code 1 and a message instead of a
traceback. `vamos zoo info` with an unknown problem exits with code 1, `vamos zoo
list` names the encoding of real-valued problems `real` for all of them (some
said `continuous`), and `vamos zoo run` no longer prints `HV: None`: it
computes no hypervolume, which needs a reference point.

**Development after 1.6.0:** a value that a command cannot use, or a file or folder
that it cannot read or write, ends any command with a message and exit code 2. Add
`--traceback` to see where the error was raised. In VAMOS 1.6.0 and earlier many of
these errors were a traceback with exit code 1, for example `--n-var 1` with ZDT1,
an `--output-root` that is a file, a mistake in the config of `vamos ablation`, or
an unknown engine in `vamos zoo run`. `vamos profile` checks `--seed` and the folder
of `--output` before it measures, and `vamos tune` checks `--seed` and `--n-jobs`
before it writes anything. `vamos tune` also checks that the evaluations per run of every
stage it runs cover the initial population
([Budgets that do not cover the population](../topics/tuning.md#budgets-that-do-not-cover-the-population)).

**VAMOS 1.2.0:** `vamos profile` runs each engine once untimed, to
pay one-time costs such as Numba compilation, then `--repeats` timed runs
(default 3). It reports their median, which the speedups use, and their range.
An unknown engine or problem stops the command with exit code 2 before any run.
An engine whose run fails is listed with its error, with empty cells in the
CSV, and the command exits with code 1. The hypervolume uses the feasible
solutions inside a reference point: the nadir of the problem's reference front
plus 10% of its range, or `--hv-reference`. It works with any number of
objectives. Without a matching reference front and without `--hv-reference`, it
is not computed and a warning says so. The CSV has the columns `engine`,
`time_seconds` (median), `time_min`, `time_max`, `repeats`, `n_solutions`,
`hypervolume` and `error`, and leaves a missing value empty. VAMOS 1.1.0 timed
a single cold run per engine, so the first Numba run measured mostly
compilation. It recorded a failed engine with time 0 and exit code 0. Its
hypervolume used the reference `[1.1, ..., 1.1]` whatever the problem's scale,
so the value was meaningless for a front outside the unit range (ZDT3,
DTLZ1, WFG) and for problems without a reference front. It was missing with
three or more objectives, and the CSV stored 0.0 where the table said N/A.

**VAMOS 1.2.0:** `vamos bench` and `vamos ablation` build the
indicator references per problem and number of objectives. The HV reference
point (`hv_reference`, with `hv_source` set to `problem`) and the reference
front for IGD, IGD+, epsilon and Hausdorff come from the non-dominated union of
that problem's runs in the same benchmark or ablation. The values are relative
to those runs, so do not compare them across problems or with another
benchmark. VAMOS 1.1.0 built one reference for the whole suite, which distorts
its indicator values and significance tests; rerun those benchmarks before
comparing them.

**VAMOS 1.2.0:** the indicators and their references use only the
feasible solutions of each run, those whose stored constraint values are all
`G <= 0`. A run without feasible solutions gets HV 0 and +inf for IGD, IGD+,
epsilon and Hausdorff, the worst values, and stays in the rank tests, which
count two such runs, or two such means, as a tie. The
`n_feasible` column counts the feasible solutions of each run. When a run
stores no constraint values, `feasibility_known` is `false` and every solution
counts as feasible: this is the case for unconstrained problems, and for
SPEA2 and SMPSO with `constraint_mode: none`. VAMOS 1.1.0 also measured
infeasible solutions, so its values for constrained problems are not valid.

**VAMOS 1.2.0:** `vamos bench` checks its inputs before any run:

- `--config` takes a JSON or YAML mapping with the keys `population_size`,
  `offspring_population_size`, `max_evaluations`, `seeds`, `engine` and
  `eval_strategy`. `max_evaluations` and `seeds` replace the budget and the
  seeds of every experiment of the suite, also with `--smoke`. Any other key,
  or an invalid value, stops the command with exit code 2. VAMOS 1.1.0 ignored
  `max_evaluations`, `seeds` and unknown keys without a warning.
- **Development after 1.6.0:** `offspring_population_size` applies to NSGA-II,
  the only algorithm with that setting; the command says which algorithms run
  without it. `--smoke` works with every algorithm and with every suite. In
  VAMOS 1.6.0 and earlier, both stopped with `UNRESOLVED_TASK` when the
  algorithms included one other than `nsgaii`, `moead` and `smpso`.
- An unknown suite name exits with code 2 and suggests the closest names.
- Every study of the suite is planned before the first one runs. If a
  `study-NNNN` directory of the suite already exists under `--output`, the
  command exits with code 5, as `vamos study create` does, and runs nothing.
  VAMOS 1.1.0 stopped with a traceback, after running the studies before the
  occupied one.
- `--only-report` also rewrites `summary/metrics.csv` with the `--metrics` it
  is given, so it can recompute the indicators of a finished benchmark. Without
  studies of the suite under `--output` it exits with code 2. VAMOS 1.1.0 left
  `metrics.csv` as the run wrote it, which could disagree with the tables.
- **Development after 1.6.0:** a `--metrics` name that the report cannot use
  stops the command with exit code 2 before any run. Valid names are `hv`,
  `hv_approx`, `igd`, `igd_plus`, `epsilon_additive`, `epsilon_multiplicative`
  and `avg_hausdorff`, any of their aliases (such as `HV`, `igd+` or `eps`), and
  the measures of each run `time_ms`, `runtime_ms`, `evals`, `evaluations`,
  `evals_per_sec` and `n_feasible`. If every metric given needs MooCore and it
  is not installed, the command stops in the same way, and so it does without
  pandas, which the report needs and the `analysis` extra installs. VAMOS 1.6.0
  ran the whole suite first. Then it ended with a traceback, also with `HV` in
  capitals, or left the unknown metric out and exited with code 0. The runs of
  such a benchmark are complete: `--only-report` with valid names, and with
  pandas installed, reports them.
- The report draws its figures without `pyplot`, so it no longer switches the
  process-wide matplotlib backend to `Agg`, and its plots work with every
  matplotlib version that VAMOS supports (3.7 or newer).

**VAMOS 1.2.0:** the statistics of `vamos bench` changed:

- The LaTeX tables bold the best mean of each problem. They mark an algorithm
  whose runs differ from those of the best in a two-sided rank-sum
  (Mann-Whitney U) test at `alpha`: `-` if it is significantly worse and
  `+` if it is significantly better. Runs with the same seed are independent,
  so they are not paired. VAMOS 1.1.0 paired them in a signed-rank test, which
  cannot reach p < 0.05 with five seeds, so its tables carried no marks.
  **Development after 1.6.0:** the names in the captions, the columns and the
  rows are escaped, so the tables compile as they are written, with
  `\usepackage{booktabs}` in the document. In VAMOS 1.6.0 and earlier the `_`
  of names such as `ZDT_small`, `igd_plus` or `cec2009_uf1` stopped LaTeX with
  "Missing $ inserted".
- Few runs cannot show a significant difference: without ties, the smallest
  two-sided p-value of the exact test is 0.1 with three runs per algorithm and
  0.0079 with five. When such a pair cannot reach `alpha`, the table caption
  says so and a warning is logged. With ties SciPy uses the asymptotic test,
  as `lab/` does, and its p-value can fall below that floor.
- Only the hypervolume family is maximized. IGD, IGD+, the epsilon indicators
  and the Hausdorff distances are minimized under every alias (`eps`,
  `epsilon_add`, `hausdorff`, `avg_hausdorff`), in the tables, the rank tests
  and `lab/`. VAMOS 1.1.0 put the worst value in bold for some of these aliases.
- `statistics.json` gains a `pairwise` list per indicator: a signed-rank test
  on the per-problem means for every pair of algorithms, also when there are
  only two, with its Holm-adjusted p-value (`p_value_holm`) and whether it is
  `significant` at `alpha`.
- A mean of +inf, from a run without feasible solutions, shows as `inf` with no
  spread.

In `lab/wilcoxon/Wilcoxon-<indicator>.csv`, each cell holds one character per
problem, from a rank-sum test of the row algorithm against the column
algorithm: `+` means the row algorithm is significantly better, `o`
significantly worse, and `-` no significant difference. There, unlike in the
LaTeX tables, `-` does not mean worse. The problems are in the order in which
they first appear in `lab/QualityIndicatorSummary.csv`.

**Development after 1.6.0:** the direction comes from the statistic of the test,
as in the LaTeX tables. VAMOS 1.6.0 and earlier compared the medians, which can
tie or point the other way when the test is significant. A tie, for example when
both algorithms end more than half of their runs without feasible solutions, was
always written as `+`. A `?` marks a problem in which one of the two algorithms
has no value of the indicator. Earlier versions wrote nothing there, so the
marks of the following problems moved one place to the left.

Tuning quick notes (`vamos tune`)
---------------------------------

Use this guide for quick usage. For the complete, maintained `tune` reference
(all backends, split/fallback behavior, finisher/validation/test, and artifact
contracts), see:

- [Hyperparameter tuning](../topics/tuning.md)

Recommended robust invocation:

```bash
vamos tune \
  --instances zdt1,zdt2,zdt3,dtlz1,dtlz2,wfg1 \
  --algorithm nsgaii \
  --backend optuna \
  --backend-fallback random \
  --split-strategy suite_stratified \
  --budget 5000 \
  --tune-budget 200 \
  --n-jobs -1
```

Quick verification path (built-in backend, tiny budgets):

```bash
vamos tune --instances zdt1,zdt2,zdt3,dtlz1,dtlz2,wfg1 --algorithm nsgaii --backend random --smoke --output-dir results/tuning_smoke
```

**Development after 1.6.0:** [with one objective](../topics/tuning.md#one-objective-the-best-objective-value), the score is the best objective value:

```bash
vamos tune --algorithm de --problem rastrigin --n-var 10 --pop-size 50 --budget 5000 --tune-budget 200 --n-seeds 5 --backend racing
```

Ablation config example
-----------------------

```yaml
algorithm: nsgaii
engine: numpy
output_root: results/ablation_demo
default_max_evals: 2000
problems: [zdt1]
seeds: [1, 2, 3]
base_config:
  population_size: 60
  offspring_population_size: 60
variants:
  - name: baseline
  - name: small_population
    config_overrides:
      pop_size: 40
  - name: sbx_half
    variations:
      nsgaii:
        crossover: {method: sbx, prob: 0.5, eta: 20}
summary_dir: results/ablation_demo/summary
```

The CLI writes a summary CSV by default to `<output_root>/summary/ablation_metrics.csv` (override with `summary_path` or `summary_dir`).

**VAMOS 1.2.0:** each variant writes its studies to `<output_root>/<variant>/study-NNNN` (`--flat-output` keeps them all in `<output_root>`), and a key of `base_config` or `config_overrides` that is neither an ablation setting nor a field of the algorithm configuration is rejected before any run. See [Ablation planning](../topics/tuning.md#ablation-planning).
