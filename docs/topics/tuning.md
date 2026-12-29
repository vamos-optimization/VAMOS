---
description: Tune the parameters of an algorithm with vamos tune, its search methods, budgets, seeds and results.
---

# Hyperparameter Tuning

VAMOS can tune **algorithm configuration**: operator probabilities, distribution
indices, population-related settings, and other parameters that control a MOEA.
A tuning campaign evaluates candidate configurations over explicit problem and
seed blocks and ranks them by a scalar quality score.

!!! warning "Experimental surface in VAMOS 1.6.0"
    The tuning/racing implementation and the `vamos tune` and `vamos ablation`
    commands are **experimental**. They are supported for evaluation but may
    change incompatibly in a minor release. Stable optimization calls used by
    the tuning runtime remain governed by the
    [stability policy](../project/stability-and-versioning.md).

This page is about configuring optimization algorithms. If the variables in
*your optimization problem* are model hyperparameters (for example SVM `C` and
`gamma`), that is a different workflow; see
[`examples/tuning/hyperparam_tuning.py`](https://github.com/vamos-optimization/VAMOS/blob/main/examples/tuning/hyperparam_tuning.py) for that formulation.

## Changes included in 1.0.1

The install command below selects **VAMOS 1.6.0**, which keeps the corrected
scoring, archive-search, and persistence behavior introduced in 1.0.1 and
described on this page:

| Behavior | VAMOS 1.0.0 | VAMOS 1.0.1 |
| --- | --- | --- |
| HV input | Top-level `result.F`; may be population, archive, or SMPSO leaders depending on the algorithm/configuration | Feasible non-dominated final population |
| External-archive search parameters | Included where defined by the search-space builder | Removed from ordinary CLI tuning |
| Optuna persistent study name | User-supplied name, without the scoring-contract suffix | Adds `__vamos_cli_final_population_hv_v1` |
| AGE-MOEA/RVEA constraint handling | Constraints are not used in survival | Feasibility-aware behavior when enabled |

Record the package version and any source commit with a tuning campaign. Do not
mix persisted trials from the two scoring contracts: their result sources and
search spaces differ. See also the
[algorithm changes](../reference/algorithms.md#changes-included-in-101).

## Programmatic API status

VAMOS 1.6.0 does **not** expose a curated public programmatic facade for the
algorithm-configuration tuner. Maintained user workflows should therefore use
`vamos tune` rather than import deep `vamos.engine.*` implementation modules.

The implementation-level tuning and racing classes remain documented for
advanced evaluation and contributors under the
[experimental tuning API reference](../reference/api/experimental/tuning.md),
but those deep imports are not a compatibility commitment or a copy-paste
learning path.

**VAMOS 1.2.0:** the helpers without internal use are removed from
`vamos.engine.tuning`: the `convergence` module (`ConvergenceProfile`,
`ConvergenceDiagnostic`, `TuningCallback`, `diagnose`, `score_with_profile`),
`save_checkpoint` and `load_checkpoint` of the racing I/O (a race cannot be
resumed from them), and `AlgorithmConfigSpace.to_unit_vector` and
`from_unit_vector`. `TwoPhaseTuner` stays.

## What a tuning experiment must define

Before tuning, fix the experimental protocol just as you would for an algorithm
comparison:

1. **Parameter space** — what may change and its legal range.
2. **Training instances** — the problems on which candidate configurations are
   selected.
3. **Algorithm seeds** — stochastic replicates used for every candidate.
4. **Evaluation-budget schedule** — the optimization budget or fidelity levels
   given to each candidate/problem/seed run.
5. **Scoring contract** — the metric, reference point, result source, direction,
   runtime penalty, and failure handling actually used by the selected tuning
   interface.
6. **Aggregation rule** — how repeated problem/seed scores become one scalar
   tuning score.

### CLI scoring contract: hypervolume

In VAMOS 1.6.0, the maintained `vamos tune` CLI has **no metric selector**. It scores
candidate runs with **hypervolume (HV) and maximizes that score**. With one objective it
scores [the best objective value](#one-objective-the-best-objective-value) instead.

The score source is fixed: VAMOS takes the **final population**, removes
infeasible rows when constraint values are present, Pareto-filters the remaining
objective vectors, and computes HV on that feasible non-dominated population.
It does not score top-level `result.F`, because that field can refer to an
external archive for archive-enabled algorithm configurations.

**VAMOS 1.2.0:** on unconstrained problems, SMPSO is scored on its
leaders archive instead, because its final swarm is not elitist. Constrained
SMPSO runs keep scoring the swarm: the leaders carried no constraint values when
this contract was set, and scoring them now would change the tuning scores. Persistent Optuna studies for SMPSO
take the suffix `__vamos_cli_leaders_hv_v1`, so they do not mix with trials
scored on the swarm.

The maintained CLI also removes `use_external_archive`, `archive_unbounded`, and
`archive_prune_policy` from its built-in search space. This keeps the optimized
parameter space aligned with the set actually used for scoring. Archive design
can still be studied explicitly in a separate controlled experiment, but it is
not mixed into ordinary `vamos tune` comparisons.
**VAMOS 1.4.0:** the built-in spaces express the archive as one
choice, `external_archive`, which the CLI removes with `archive_prune_policy`.

!!! note "Constrained AGE-MOEA and RVEA (1.0.1)"
    Since VAMOS 1.0.1, AGE-MOEA and RVEA preserve population-aligned constraint values whenever
    constraint handling is active, so constrained runs can use the same
    final-population HV scoring contract as the other maintained algorithms.
    Their stable `constraint_mode="none"` setting remains an explicit opt-out:
    in that mode constraints are ignored and no `G` values participate in
    survival, archives, or population results.

- `--ref-point` supplies one HV reference point for the tuning run.
- If it is omitted (or cannot be parsed with the required dimensionality), the
  current default is `[10.0, ..., 10.0]`, one value per objective.
- `--runtime-penalty` changes the scalar score to
  `HV - lambda * log1p(runtime_seconds)`; its default is `0.0`, so the default
  score is plain HV.
- `--failure-score` (default `0.0`) is the score of a failed evaluation: a run
  of the candidate algorithm that raised, or a score that is not finite (see
  below).
- `--aggregate-mode` then combines the per-block scores using `mean`, `median`,
  `p25`, or `p10`.

**VAMOS 1.2.0:** a failed evaluation has one meaning in every
backend: the run raised, or its score is not finite (NaN or infinite). It
scores `--failure-score` in `vamos tune` (`TuningTask.failure_score` in Python,
-1e30 when maximizing and 1e30 when minimizing if unset), it is counted, and the
model-based backends and irace never receive a NaN. A run that fails in the
`vamos tune` evaluator is marked as failed instead of scoring like a valid
front with no point inside the reference, so the validation's `fail_rate`
counts it, and `tuning_summary.json` records `evaluations` and
`failed_evaluations` for the tuning phase. Racing, random-search and irace
histories record `failed_evaluations` per configuration. When every tuning
evaluation fails, `vamos tune` stops with exit code 1 and the first failure,
and `RacingTuner` and `RandomSearchTuner` raise `TuningFailedError`. VAMOS 1.1.0
reported `fail_rate=0` for runs that could not execute, let a single NaN stop
every elimination of a race, let an exception abort `--backend random`, and
ended a search in which nothing ran with exit code 0 and an arbitrary
configuration.

**Development after 1.6.0:** the screening of `TwoPhaseTuner` follows the same
rule, with `TuningTask.failure_score` and the task's `aggregator`, and its trials
record `failed_evaluations`. In VAMOS 1.6.0 and earlier a NaN or an infinite score
went into its ranking as it was: the order was then arbitrary, failed
configurations could reach the race and good ones could be dropped. An evaluation
that raised always scored -1e30 or 1e30, and the history averaged the scores
whatever the aggregator.

Choose and report a reference point that is meaningful for **all** problems in
the tuning campaign. The CLI uses the same supplied reference point across the
selected instances. In particular, validate that the reference point is valid
for the objective values produced by every selected problem before a long run;
`--failure-score` should not be relied on to rescue an invalid HV scoring
setup. If you need IGD, IGD+, epsilon indicators, or another selection metric,
the current maintained CLI cannot select it; that requires a custom/experimental
workflow rather than a `vamos tune` flag.

### One objective: the best objective value

**Development after 1.6.0.** With one objective, a run scores its **best feasible
objective value with its sign changed**, so a higher score is still better. It is the
value that `optimize` returns for the same configuration, budget and seed:

```bash
vamos tune --algorithm de --problem rastrigin --n-var 10 --pop-size 50 \
  --budget 5000 --tune-budget 200 --n-seeds 5 --backend racing
```

VAMOS 1.6.0 and earlier scored the hypervolume here too, up to the reference point, 10
by default. Every configuration whose best objective was above 10 had the same score, 0,
so the tuning could not tell them apart. The scores with two or more objectives do not
change.

- **`--n-obj` is 1 by default for the algorithms that only take one objective.** The
  others need it: `--algorithm nsgaii --n-obj 1`.
- **`--ref-point` is an error**, because there is no hypervolume.
- **A run without a feasible solution scores `--failure-score`**, as a run that fails
  does. Its default is -1e30 with one objective: 0, the default with several, would be
  better than any positive objective value. Write a value of your own with an equals
  sign, `--failure-score=-1e9`.
- **`tuning_summary.json` says what the scores are**: `"score": "best_objective"`, or
  `"hypervolume"` with several objectives.

**The backends do not compare the scores in the same way**, which matters when the
objectives of your problems have different sizes:

| Backend | What it compares |
| --- | --- |
| `racing` | The rank of each configuration on each problem and seed, to eliminate; the aggregate score, to choose among those that are left |
| `racing` with `--multi-fidelity` or `--no-use-statistical-tests` | The aggregate score, the mean by default |
| `random`, `optuna`, `bohb_optuna`, `smac3`, `bohb` | The aggregate score |
| `irace` | It receives the score of each run, and compares them with the test of irace |

VAMOS does not normalize the objectives. In a mean, the problem with the largest values
decides, so tune with problems of similar values, or with `racing`.

In Python, your own function scores a run: with one objective, return
`-result.F[0, 0]`.

### Current CLI seed coupling

The current CLI also has an important seed-coupling constraint: `--seed` is the
global tuning seed **and** the base used to derive the training algorithm-seed
schedule. `--n-seeds` changes how many training seeds are derived; it does not
let you provide an independent training-seed list.

Therefore changing `--seed` changes both configuration-search randomness and
training evaluation randomness. Record `--seed` and `--n-seeds` together and
do not interpret them as independently controlled factors. `--split-seed`
separately controls the problem split, while validation/test seed lists can be
overridden with `--validation-seeds` and `--test-seeds`.

For scientific use, reserve **held-out problems and/or seeds** for validation or
final testing. Do not choose a configuration on the same test blocks used for
the final claim.

## Install

The built-in `random` and `racing` backends use the core installation.

Model-based backends (`optuna`, `smac3`, `bohb`, and `bohb_optuna`) require the
optional tuning dependencies:

```bash
python -m pip install "vamos-optimization[tuning]==1.6.0"
```

For an editable development installation, follow
[Install from a source checkout](../guide/installation.md#install-from-a-source-checkout)
and select the `tuning` extra from the repository root.

The `irace` backend needs no Python extra. It needs R with `Rscript` and the
CRAN package irace 4.4.4 or newer (`install.packages("irace")` in R); see
[The irace backend](#the-irace-backend).

## Start with a core-installation run

The `vamos tune` CLI currently defaults to **`optuna`**, so omitting
`--backend` requires the optional tuning extra. For a command that works with a
core installation, choose a built-in backend explicitly:

```bash
vamos tune \
  --algorithm nsgaii \
  --problem zdt1 \
  --backend random \
  --budget 1000 \
  --tune-budget 20 \
  --n-jobs 1
```

The important budgets are different quantities:

- `--budget` is the candidate-run MOEA evaluation budget for `random` and the
  ordinary non-racing path; it also supplies the baseline budget used by
  downstream validation/test stages unless those stages override it.
- `--tune-budget` is the configuration-search budget (trials/experiments,
  depending on backend).

Do not report only `--tune-budget` when estimating compute cost. Candidate
configurations are evaluated across the selected instances and seeds, and each
of those runs consumes its own algorithm budget.

### Racing has its own fidelity-budget schedule

`racing` is a special case. In VAMOS 1.1.0, the CLI enables multi-fidelity
racing by default; see the note at the end of this section.
If `--fidelity-levels` is omitted, the current racing schedule is
**`1000,3000,10000` evaluations**. Those values are passed directly as the
candidate-run budgets at successive fidelity levels; they are not capped by
`--budget`. Therefore, for example, `--backend racing --budget 5000` can still
execute promoted candidate blocks with a 10,000-evaluation budget.

For a fixed-budget racing experiment, disable multi-fidelity explicitly:

```bash
vamos tune \
  --algorithm nsgaii \
  --problem zdt1 \
  --backend racing \
  --budget 5000 \
  --no-multi-fidelity
```

For multi-fidelity racing, specify the schedule explicitly and include it in the
experimental record. If 5000 evaluations is intended to be the maximum
fidelity, for example:

```bash
vamos tune \
  --algorithm nsgaii \
  --problem zdt1 \
  --backend racing \
  --budget 5000 \
  --fidelity-levels 1000,3000,5000
```

Treat `--fidelity-levels`, rather than `--budget`, as the authoritative tuning
budget schedule while multi-fidelity racing is enabled. `--fidelity-promotion-ratio`
and `--fidelity-min-configs` additionally affect how many configurations reach
each level, so compute estimates should account for the schedule and promotion
policy together.

**VAMOS 1.2.0:** `--backend racing` runs the statistical race by
default, at `--budget` per run, with `--alpha`, `--use-statistical-tests`,
`--elimination-fraction` and `--min-blocks-before-elimination`; pass
`--multi-fidelity` for the schedule above. The other backends keep
`--multi-fidelity` on by default. Multi-fidelity racing is successive halving:
at each level it keeps the configurations with the best mean score and runs no
statistical test, so it ignores those four options and warns when one of them
is set. Its first level evaluates every initial configuration on every training
instance/seed block; when that exceeds `--tune-budget`, the command now fails
before writing any output and names the options to change. In VAMOS 1.1.0 it
wrote the splits and then stopped with `RuntimeError` without evaluating
anything, as the split-based example below did with `--backend racing`. With
warm starts, each block now resumes only its own run: a block whose run failed
starts again from scratch, where it used to receive another block's checkpoint.

**Development after 1.6.0:** when `--tune-budget` pays for the first level but not
for the last, the search still ends with the configurations of the last level it
paid for, and it now says so. A warning names the level it could not pay for and
the budget of the runs that decide, the last message counts the levels that ran,
and `tuning_summary.json` has `fidelity_levels_run` and `best_config_budget`, the
largest budget with which the returned configuration ran. While that is less than
`budget_per_run`, the configuration was never tried with the budget asked for:
raise `--tune-budget`, or lower `--initial-configs`. In that case `best_score`
averages its runs at all the levels. VAMOS 1.6.0 and earlier reported all the
levels as run. In Python, a `max_experiments` below the first level raises a
`RuntimeError` that says how many experiments that level needs.

**VAMOS 1.3.0:** the statistical race eliminates with F-race
(Birattari et al., 2002), as irace does. Each instance/seed block ranks the
alive configurations, so problems whose scores lie on different scales weigh
the same. A Friedman test on those ranks comes first; when its p-value is below
`--alpha`, Conover's post-hoc test on the rank sums keeps the best
configuration and every configuration within the critical difference of it.
With two configurations alive, a paired Wilcoxon signed-rank test decides
instead. It drops the blocks where the two tie, and the sign of its statistic
over the other blocks says which configuration it eliminates, whatever their
order. When `Scenario.min_survivors` asks for more configurations than a test
keeps, the race keeps them all and adds the best of the others by aggregate
score. The first test waits for `Scenario.first_test` blocks (5, irace's
`firstTest`) or `--min-blocks-before-elimination`, whichever is larger. VAMOS
1.2.0 compared each configuration with the one of best mean through paired
t-tests on the raw scores, with Holm's correction. When half of the blocks had
scores 100 times larger, those tests eliminated no configuration out of eight
on ten blocks, against about three for F-race. `racing` runs a single race over
its initial configurations: it does not sample new ones around the elites as
irace's iterated racing does. For that, use `--backend irace`; see
[The irace backend](#the-irace-backend).

**Development after 1.6.0:** `TwoPhaseScenario(phase2_first_test=...)` sets the
first test of the race of `TwoPhaseTuner`, also 5 by default. In VAMOS 1.6.0 and
earlier it could not be changed, so a `phase2_min_blocks_before_elimination`
below 5, such as its default 3, had no effect with statistical tests, and a task
with fewer than 5 instance/seed blocks eliminated nothing.

### Budgets that do not cover the population

Every run starts by evaluating its initial population, so its budget must cover
it: `--pop-size` evaluations for most algorithms, twice as many for CCMO, one per
weight vector for C-TAEA, and one for PAES. PESA-II's space tunes the size of its
initial population, 2 to 50. MOEA/D, PPS and RVEA with three or more objectives
run the largest population up to `--pop-size` that has weight vectors, which is
smaller only above 5000: 5995 for 6000 with three objectives.

**Development after 1.6.0:** `vamos tune` checks this before it writes anything,
for each stage that it runs: `--budget` or `--fidelity-levels` for the search,
`--finisher-budget`, `--validation-budget` and `--test-budget`. It also checks
that `--pop-size` is not below the algorithm's smallest population. When no
configuration could run, it stops with exit code 2 and names the option. In
VAMOS 1.6.0 and earlier every run failed with a traceback. With a short
`--budget` the command ended with exit code 1; with a short budget of another
stage it ended with exit code 0, and that stage had no results.

### Model-based backends run one fidelity unless given levels

**VAMOS 1.2.0:** without `--fidelity-levels` (`budget_levels=None`
in Python), `optuna`, `bohb_optuna`, `smac3` and `bohb` evaluate every
candidate once, at `--budget`, on every training instance and seed. A trial
then costs one run per instance/seed pair, and `optuna` and `bohb_optuna` prune
nothing. VAMOS 1.1.0 and earlier invented a schedule instead: Optuna evaluated
each trial at `b/3`, `2b/3` and `b` (about `2b` evaluations per pair), and
SMAC3 and BOHB ran Hyperband from 1 evaluation, so most of their runs had too
few evaluations for any population and failed.

With `--fidelity-levels`, the largest level is the full budget of the search,
whatever `--budget` says. With `--budget 5000 --fidelity-levels 500,1000`, no
configuration runs for more than 1000 evaluations during the search; with
`--fidelity-levels 1000,9000`, the last level runs for 9000. The statistical
finisher, the validation and the test still use `--budget` unless
`--finisher-budget`, `--validation-budget` or `--test-budget` is given, so end
the levels at `--budget` to search with the budget of the final comparison.
`--no-multi-fidelity` does not drop the levels of these backends: it cuts them
at `--budget`, which becomes the last one. `budget_levels` in Python works that
way too, with the `budget_per_run` of the task. `random` has one fidelity and
runs at the largest level, or at `--budget` with `--no-multi-fidelity`.

- `optuna` and `bohb_optuna` evaluate a trial at each level in turn, each from
  scratch, so a trial that is never pruned costs the sum of the levels per
  instance/seed pair. The median pruner (`optuna`) or the Hyperband pruner
  (`bohb_optuna`) can stop a trial after any level but the last. A pruned trial
  stays in the history with state `PRUNED` and its last score, but it is never
  returned as the best configuration.
- `smac3` and `bohb` run Hyperband between the smallest and the largest level;
  the intermediate budgets are the largest level divided by powers of η (3 for
  SMAC3, `--bohb-reduction-factor` for BOHB), not the intermediate levels.
  `--tune-budget` counts SMAC3 runs (one per configuration and budget) and the
  configurations that BOHB samples.
- `smac3` and `bohb` return the best configuration evaluated at the full
  budget, and fail with an error when the search ends before any configuration
  reaches it. VAMOS 1.1.0 and earlier returned the best score of any budget, and
  BOHB ignored `--tune-budget`.

## Cheap verification path

Use `--smoke` when you only want to verify the CLI, evaluator, and artifact
pipeline:

```bash
vamos tune \
  --instances zdt1,zdt2,zdt3,dtlz1,dtlz2,wfg1 \
  --algorithm nsgaii \
  --backend random \
  --smoke \
  --output-dir results/tuning_smoke
```

`--smoke` clamps budgets and workers and disables validation, test, and
statistical-finisher stages. It is a real execution path and is exercised by
the documentation smoke suite, but its tiny design is **not** intended for
scientific conclusions.

**VAMOS 1.2.0:** `--smoke` also caps the sampled populations at
half of its 30-evaluation run budget (`--pop-size`, 15), so that every sampled
configuration can run, including the opposition-based initializer, which
evaluates a population and its opposite; for RVEA it caps `n_partitions`, whose
reference directions are the population. VAMOS 1.1.0 kept the [20, 200]
population range, and `optimize` rejected most smoke configurations, which
received `--failure-score`. A `vamos tune` run in which more than half of the
evaluations fail, but not all of them, now ends with a warning.
**VAMOS 1.4.0:** the spaces no longer sample the population, so
`--smoke` runs every configuration with `--pop-size` capped at 15, or with the
smallest reference lattice of MOEA/D, NSGA-III or RVEA when that is larger, and
records it under `fixed_parameters` in its smoke profile. When that lattice is
more than half the smoke budget (MOEA/D with 16 objectives runs 16 individuals
in 30 evaluations), the smoke space no longer offers the opposition-based
initializer, which evaluates a population and its opposite.
Without `--name`, the output folder is named after the `--instances` (the first
three and the number of the others), not after `--problem`.

**Development after 1.6.0:** `--name` must stay inside `--output-dir`. A name such
as `../run1` or an absolute path stops the command before any run; VAMOS 1.6.0
and earlier wrote there. `pilot/run1` stays inside and is valid.

## Choose a backend deliberately

The current backend families are:

- `random` — built-in random search;
- `racing` — built-in racing that progressively allocates experiments and can
  eliminate weak candidates; since VAMOS 1.2.0, the CLI runs
  its statistical race unless `--multi-fidelity` is given;
- `optuna` — current CLI default; requires the tuning extra. In Python,
  `ModelBasedTuner(optuna_sampler=...)` chooses its sampler: `tpe` (the default),
  `random`, `nsgaii`, `nsgaiii`, `qmc`, `cmaes` or `gp`. The last two need a
  package that the extra does not install, `cmaes` and `torch`. **Development
  after 1.6.0:** without it the tuner stops before the first evaluation and names
  the package; before, it failed with `ModuleNotFoundError` after one or ten
  evaluations;
- `bohb_optuna`, `smac3`, and `bohb` — optional model-based backends from the
  tuning extra;
- `irace` — iterated racing with the R package irace, run through `Rscript`.

A racing run uses the same scientific ingredients as any other tuning run:
problem blocks, algorithm seeds, an explicit fidelity/budget schedule, the CLI
HV score, and an aggregation rule. Its statistical elimination is an
**allocation mechanism during tuning**; it is not a substitute for an
independently designed final comparison on held-out blocks.

**VAMOS 1.2.0:** racing returns the best of the configurations
still alive when the race ends, aggregated over the problem/seed blocks that
all of them were evaluated on; with multi-fidelity racing, over the last
fidelity level they reached. VAMOS 1.1.0 and earlier compared every evaluated
configuration on its own blocks, so a configuration the race had already
eliminated could be returned.

**VAMOS 1.2.0:** with elitist restarts
(`Scenario(use_elitist_restarts=True)`), each configuration spawned to refill
the race is first evaluated on the blocks the race has already played, so it
enters the elimination tests on the same blocks as the elites. A restart
spawns only as many configurations as `max_experiments` leaves room to catch
up. Neighbours of an elite keep the active assignment of the space: a
parameter that the perturbation activates is drawn from its own range. In
VAMOS 1.1.0, restarts failed with a `KeyError` on any conditional space,
including every built-in one, and with statistical tests no configuration was
eliminated after the first refill.

**Development after 1.6.0:** the configurations that a restart does not create
as neighbours of an elite are sampled from a model of the survivors of the
elimination. In VAMOS 1.6.0 and earlier the model still held the population
from before it. In the first refill, that was the whole initial population, so
those samples were almost random. `Scenario(convergence_window=w)` stops after
`w` stages without improvement. VAMOS 1.6.0 and earlier looked at one stage
fewer, and with `w=1` stopped every race after its first stage.

**Development after 1.6.0:** the neighbours of a restart come from the elites of
the elimination that precedes it: the best `elite_fraction` of the configurations
still alive, at most `max_elite_archive_size`. irace also takes its parents only
from the configurations that survive the race (López-Ibáñez et al., 2016), although
it favours the best of them, and VAMOS draws them with equal probability. In VAMOS
1.6.0 and earlier the elites of every elimination were added to one archive, which
held several copies of a configuration and others that the race had already
eliminated. On a synthetic problem with five parameters and a known optimum, the
median error of the returned configuration over 300 seeds goes from 0.029 to 0.023
with 600 experiments, and from 0.0124 to 0.0090 with 1500. The results of a race
with restarts change; `vamos tune` does not use them.

### Conditional parameters

A trial contains only the parameters that are active for the rest of its
assignment: `crossover_eta` only for SBX, `archive_prune_policy` only when the
external archive is enabled and bounded, and, since VAMOS 1.1.0 for real-valued
operator spaces, `mutation_eta` only for polynomial and linked polynomial
mutation. The evaluation callback, the trial history, and the returned best
configuration contain that active assignment. Before VAMOS 1.1.0, the
model-based backends kept every parameter, and `random` and `racing` could keep
a parameter whose own conditions held while its parent was inactive. They now
still draw every value in declaration order, so their seeded values do not
change, and keep a parameter only when its parents are kept.

**VAMOS 1.2.0:** racing's model-based sampler and
`filter_active_config`, which writes the trial history and
`best_config_active.json`, apply the same rule. In VAMOS 1.1.0 they could still
keep a grandchild such as `x_eta` (active when `x_kind == 'b'`) while its
grandparent `use_x` was false, in spaces with conditions on the direct parent
only. The built-in spaces were not affected.

**Development after 1.6.0:** the model-based sampler learns `Boolean` parameters
as it learns `Categorical` ones, and a neighbour of an elite changes them as often.
VAMOS 1.6.0 and earlier drew them at random or left them as the elite had them.

**VAMOS 1.3.0:** the SMS-EMOA spaces choose the mating selection,
`random` or `tournament`, with `selection_pressure` only for a tournament, and
the offset of the reference point, `reference_point_offset` in [0.1, 2.0].
Both ranges include the defaults of `SMSEMOAConfig`: random selection and an
offset of 1.0. The spaces of VAMOS 1.2.0 always used a tournament and an
offset of 0.1, so no assignment reproduced the default configuration; an
assignment without the new parameters still builds that tournament
configuration.

**VAMOS 1.5.0:** the NSGA-III spaces choose the mating selection,
`random` (the default, Deb and Jain's) or `tournament` (jMetal's NSGA-III
tournament on rank), with `tournament_size` in [2, 10] only for a tournament,
as Evolver's `NSGAIIIDouble` space does. Evolver's space also offers Boltzmann,
ranking and stochastic universal sampling selection, which VAMOS's NSGA-III does
not run. The spaces of VAMOS 1.4.0 offered only `tournament_size`, and NSGA-III
then ran a binary tournament on rank and crowding distance whatever its
selection, so no assignment ran the published algorithm; an assignment with
`tournament_size` and without `selection` still builds a tournament of that
size, which now compares ranks only (see
[NSGA-III](../algorithms/nsgaiii.md#variants-and-their-effect)).

**Development after 1.6.0:** the NSGA-II spaces are the same, but two of the
selections that they offer now do what their names say. Up to VAMOS 1.6.0,
`ranking` chose the parents at random and `sus` mated most solutions with
themselves or with their neighbours, so a tuning run of those versions rated
other algorithms under these names (see
[NSGA-II](../algorithms/nsgaii.md#parent-selection)).

**VAMOS 1.3.0:** the MOEA/D and SMS-EMOA spaces offer what
Evolver's `MOEADDouble` and `SMSEMOADouble` spaces offer, so that a
configuration tuned or published with Evolver is a point of them:

- every MOEA/D space: `neighbor_size` in [5, 50] and `delta` in [0, 1]
  (before, [5, 40] and [0.5, 0.95]), the `modified_tchebycheff` aggregation
  with `mtch_rho`, which only the permutation space offered, and `pbi_theta`
  up to 200 (before, 10), log-uniform because the usual value, 5, lies at the
  low end;
- the real-coded MOEA/D spaces (`moead`, `moead_constrained`):
  `linked_polynomial` mutation, with `mutation_eta` active for both polynomial
  mutations, `initializer` (`random`, `lhs`, `scatter`) and `repair` (`clip`,
  `reflect`, `random`);
- the real-coded MOEA/D and SMS-EMOA spaces: `mutation_prob_factor` in
  [0.25, 3.0], the probability being the factor divided by the number of
  variables, as in NSGA-II's space, instead of an absolute `mutation_prob` in
  [0.01, 0.5], which depends on the problem. Evolver's factor lies in [0, 2];
  VAMOS rejects a factor of 0.

An assignment saved from the earlier spaces builds the configuration it built:
an absolute `mutation_prob` stays absolute, and without `initializer` or
`repair` MOEA/D keeps its defaults. Seeded MOEA/D and SMS-EMOA tuning runs draw
different trials.

**VAMOS 1.4.0:** the real-coded MOEA/D and SMS-EMOA grammars
(`moead`, `moead_constrained`, `smsemoa`, `smsemoa_constrained`) also offer
the choices of Evolver's spaces that VAMOS runs for them:

- the initializers of NSGA-II's space among the `initial_solutions`: `sobol`,
  `halton` and `obl`, the opposition-based initialization (Evolver's
  `oppositionBased`); Evolver's `cauchy` initialization has no VAMOS
  counterpart;
- the `levy_flight` (`levy_beta`, `levy_scale`) and `power_law`
  (`power_index`) mutations;
- the `laplace` (`laplace_a`, `laplace_b`) and `fuzzy` (`fuzzy_d`) crossovers,
  and in SMS-EMOA `blx_alpha_beta` and `whole_arithmetic`, so that both offer
  the two-parent crossovers of NSGA-II's space;
- in MOEA/D, a `variation` node, as Evolver's `MOEADDouble`:
  `differential_evolution` (the default, with `de_crossover_rate` and
  `de_scale_factor`) or `crossover_and_mutation`, whose `crossover` is `sbx`,
  `blx_alpha`, `blx_alpha_beta`, `whole_arithmetic`, `arithmetic`, `laplace` or
  `fuzzy`, with `crossover_probability`;
- `sbx_distribution_index` and the two polynomial indices in [5, 400], Evolver's
  range (the default stays 20).

PCX and UNDC stay out: MOEA/D and SMS-EMOA mate two parents, and those
crossovers need three. Each new parameter defaults to its operator's own value,
and an assignment saved with `crossover: de` or `crossover: sbx` builds what it
built.

**VAMOS 1.4.0:** every MOEA/D grammar also offers the options of
Evolver's MOEA/D that the engine runs (see
[the MOEA/D configuration](../reference/api/algorithms/moead.md)), each off by
default, so the defaults still build the configuration of VAMOS 1.3.0:

- `subproblem_order`: `random_permutation` (the default) or `cyclic`, Evolver's
  `subProblemIdGenerator`;
- the aggregations `augmented_tchebycheff` (`atch_rho`, default `1e-4`,
  log-uniform in [1e-6, 0.1]; Evolver fixes it), `inverted_pbi` (`ipbi_theta`,
  default 0.1, log-uniform in Evolver's [0.01, 200]) and
  `inverse_weight_tchebycheff` (Evolver's `modifiedTschebyscheff`);
- `normalize_objectives`, `"false"` (the default) or `"true"`, a global
  sub-parameter of `aggregation_function` as Evolver's `normalizeObjectives`,
  with `normalization_epsilon` under `"true"` (default `1e-6`, log-uniform in
  Evolver's [1e-8, 25]);
- in the real-coded spaces, under `variation: differential_evolution`,
  `de_scheme` (`rand_1_bin`, the default, `rand_1_exp`, `rand_2_bin`,
  `rand_2_exp`; Evolver's `differentialEvolutionCrossover`) and `de_base`
  (`current`, the default, or `random`, as Evolver's MOEA/D).

The neighbourhood's range, [5, 50], starts at the largest number of random
parents that a scheme and base need (5, for rand/2 with a random base), so every
point of a grammar runs; a run whose population is smaller than 5 caps the
neighbourhood below it, and MOEA/D then rejects the schemes that need more.
The name table writes Evolver's `invertedPenaltyBoundaryIntersection` for
`inverted_pbi`, which Evolver always normalizes: `from_evolver` reads it with
`normalize_objectives: "true"` (and jMetal's epsilon, `1e-6`, when the line has
none), and `to_evolver` refuses `inverted_pbi` without normalization. Evolver's
MOEA/D also draws the base of the DE mutant at random: `from_evolver` reads a DE
configuration with `de_base: random`, and `to_evolver` refuses `de_base:
current`, which Evolver cannot express.

### Parameter names and Evolver's

**VAMOS 1.3.0:** the built-in spaces name their parameters after
Evolver's, in snake_case, so that a configuration tuned with VAMOS can be read
by Evolver and the other way round. The earlier names remain aliases:
`config_from_assignment` accepts both, and an assignment saved from an earlier
space builds the configuration it built. The fields of the configuration
classes (`MOEADConfig.neighbor_size`, ...) keep their names until VAMOS 2.0.
The paragraphs above use the earlier names.
`vamos.engine.tuning.racing.parameter_names` holds the table, with
`to_evolver` and `from_evolver` to exchange assignments:

| Earlier name | Space name | Evolver |
| --- | --- | --- |
| `pop_size` | `pop_size` | `populationSize` |
| `crossover_prob` | `crossover_probability` | `crossoverProbability` |
| `crossover_eta` | `sbx_distribution_index` | `sbxDistributionIndex` |
| `mutation_eta` | `polynomial_mutation_distribution_index` | `polynomialMutationDistributionIndex` |
| `mutation_eta` | `linked_polynomial_mutation_distribution_index` | `linkedPolynomialMutationDistributionIndex` |
| `mutation_prob_factor` | `mutation_probability_factor` | `mutationProbabilityFactor` |
| `neighbor_size` | `neighborhood_size` | `neighborhoodSize` |
| `delta` | `neighborhood_selection_probability` | `neighborhoodSelectionProbability` |
| `replace_limit` | `maximum_number_of_replaced_solutions` | `maximumNumberOfReplacedSolutions` |
| `aggregation` | `aggregation_function` | `aggregationFunction` |
| `pbi_theta` | `pbi_theta` | `pbiTheta` |
| `de_cr` | `de_crossover_rate` | `CR` |
| `de_f` | `de_scale_factor` | `F` |
| `initializer` | `initial_solutions` | `createInitialSolutions` |
| `selection_pressure` | `tournament_size` | `selectionTournamentSize` |
| `selection_size` | `tournament_size` | `selectionTournamentSize` |
| `crossover` | `crossover` | `crossover` |
| `mutation` | `mutation` | `mutation` |
| `selection` | `selection` | `selection` |
| `variation` | `variation` | `variation` |
| `subproblem_order` | `subproblem_order` | `subProblemIdGenerator` |
| `normalize_objectives` | `normalize_objectives` | `normalizeObjectives` |
| `normalization_epsilon` | `normalization_epsilon` | `epsilonParameterForNormalization` |
| `ipbi_theta` | `ipbi_theta` | `ipbiTheta` |
| `de_scheme` | `de_scheme` | `differentialEvolutionCrossover` |
| `replacement` | `replacement` | `replacement` |

Values that change: mutation `pm` becomes `polynomial` (the name the other
spaces already used) and crossover `undx` becomes `undc` (Evolver's `UNDC`).
The real-coded `uniform_reset` keeps its name: `random_reset` is the integer
reset mutation, and renaming one to the other broke integer runs. Evolver writes some values
differently, and the exchange functions translate them: `SBX`, `blxAlpha`,
`blxAlphaBeta`, `wholeArithmetic`, `fuzzyRecombination`, `PCX` and `UNDC`;
`linkedPolynomial`, `nonUniform`, `levyFlight` and `powerLaw`;
`tschebyscheff`, `weightedSum`, `penaltyBoundaryIntersection` and
`modifiedTschebyscheff`; `default` (random; **VAMOS 1.4.0:** `auto`), `latinHypercubeSampling`,
`scatterSearch` and `oppositionBased`; `stochasticUniversalSampling`;
**VAMOS 1.5.0:** AGE-MOEA's `replacement` `agemoeaII`
(`agemoea_ii`).

**VAMOS 1.4.0:** Evolver's `modifiedTschebyscheff` is jMetal's
`ModifiedTschebyscheff`, `max |f - z*| / w`, which VAMOS calls
`inverse_weight_tchebycheff`: the exchange translates it to that name, where it
used to give `modified_tchebycheff`, and `augmentedTschebyscheff` to
`augmented_tchebycheff`. VAMOS's `modified_tchebycheff` (the augmented formula
with `rho = 1e-3`) has no Evolver equivalent, and `to_evolver` raises
`ValueError` for it instead of writing `modifiedTschebyscheff`.

`pop_size` keeps its name: Evolver passes the population size to the algorithm
rather than tuning it, and the CLI and Studio treat it as a run setting
(**VAMOS 1.4.0:** the spaces no longer offer it). The
external archive parameters (`use_external_archive`, `archive_unbounded`,
`archive_prune_policy`) keep theirs until they become one choice, Evolver's
`algorithmResult` and `archiveType`, in the planned VAMOS-CONFIG grammar.
**VAMOS 1.4.0:** the archive is one choice, `external_archive`; the
table gains `linked_polynomial_mutation_distribution_index` and CCMO's and
CMOEA-MS's `variation` (`crossoverAndMutationVariation`,
`differentialEvolutionVariation`), and Evolver's
`createInitialSolutions default` reads as `auto`.
The exchange translates names and values only: parameters that VAMOS and
Evolver structure differently, such as Evolver's `variation` or its per-operator
repair strategies, keep their names and are ignored by the other side.

### Parameter spaces as grammars

**VAMOS 1.4.0:** `vamos.engine.tuning.grammar` reads parameter
spaces written as strict grammars with defaults, under the schema
`vamos.parameter-space` 1.0.0, from YAML, from JSON or from a parsed mapping.
PyYAML, which reads the YAML, is a dependency of VAMOS. A categorical parameter chooses between productions,
one per value, and the production of a value holds the parameters that the
value activates; `global_sub_parameters` are active whatever the value.
Numeric and boolean parameters are terminals, with a `range` (both ends
included, `log` for a log-uniform scale) or nothing more:

```yaml
schema: vamos.parameter-space
schema_version: 1.0.0
name: nsgaii_small
algorithm: nsgaii
encoding: real
parameters:
  crossover:
    type: categorical
    default: sbx
    global_sub_parameters:
      crossover_probability: {type: real, range: [0.6, 1.0], default: 0.9}
    values:
      sbx:
        conditional_parameters:
          sbx_distribution_index: {type: real, range: [5.0, 40.0], default: 20.0}
      blx_alpha:
        conditional_parameters:
          crossover_alpha: {type: real, range: [0.0, 1.0], default: 0.5}
```

Reading a space checks rules G1 to G6 and fails with a `ParameterSpaceError`
that names the rule and the place:

| Rule | Statement |
| --- | --- |
| G1 | Parameter names are unique in the space and match `^[a-z][a-z0-9_]*$`. |
| G2 | Each parameter has one parent; there are no condition expressions. A parameter that applies to some values of a node is duplicated under each of their productions, with its own name. |
| G3 | Every parameter has a `default`, inside its domain. |
| G4 | Ranges have finite ends and are ordered, `log` needs a positive lower end, and integer ranges have integer ends. |
| G5 | `values` is not empty and has no duplicates, and no two values are written alike on the command line (`1` and `"1"`); a string value is one command-line token (not empty, no whitespace) and a number is finite; a categorical with a production has string values only, since its document is a mapping whose keys are text. |
| G6 | `schema` and `schema_version` are known; `algorithm` and `encoding` exist in VAMOS. |
| G7 | The default configuration runs as the algorithm's `default()` configuration. |

G7 runs the algorithm, so reading a space does not check it:
`check_default_configuration(space, problem)` runs the space's defaults and
the algorithm's `default()` configuration with the same seed and fails unless
both give the same final population. The schema has no forbidden clauses,
because a space offers only configurations that run, and one `range` per
parameter, the same for tuning and for editing a configuration by hand. A
space is identified by its `name`, its `schema_version` and the SHA-256 of its
canonical JSON form without labels and descriptions (`space.identity`).

A configuration is a derivation of the grammar: it holds exactly the active
parameters, each inside its domain. `configuration(space, values)` checks one,
and it has three forms that read back into the same configuration: the
document `vamos.parameter-configuration` 1.0.0 (`to_document()`, with the
space's identity), the flat mapping of its values (`to_values()`), which
`config_from_assignment` reads, and the command line of Evolver's
`VAR_CONF.txt` (`to_command_line()`), with VAMOS's names or, with
`evolver=True`, Evolver's: `--crossover SBX --sbxDistributionIndex 20.0`.

**VAMOS 1.6.0:** the stable `vamos.parameter_spaces` exports this
model (`ParameterSpace`, `Parameter`, `ParameterConfiguration`, ...) and its
readers, and `vamos.algorithms.config_from_values(space, values, n_obj=...,
pop_size=...)` builds the algorithm configuration of a configuration's values,
which must be the space's own parameter names; `config_from_assignment` stays
the experimental bridge that also reads earlier names. The model and the two
schemas are stable, the built-in spaces' contents are not (see
[Parameter-space grammars](../reference/api/parameter-spaces.md)).

**VAMOS 1.4.0:** the built-in tuning spaces are such grammars,
packaged with VAMOS as YAML files in `vamos/resources/parameter_spaces`, one
per space (`nsgaii.yaml`, `moead_permutation.yaml`, ...).
`builtin_parameter_space("nsgaii")` reads one, and `build_nsgaii_config_space()`
returns the flat view that the tuners sample. The YAML files are the source of
truth, which VAMOS reads at run time: they were written once from the Python
builders of VAMOS 1.3.0 and are maintained as YAML.
`python tools/update_parameter_spaces.py` checks every file and writes the
snapshot of what the bridges build from them; a test fails when a grammar, or
what a bridge builds from it, changes without its snapshot. Compared with the spaces of VAMOS 1.3.0:

- `pop_size` is not a parameter of any space: it is a run setting, as for
  Evolver and Studio. The caller adds it to the assignment, as it adds `n_obj`
  (see [Populations that depend on the number of objectives](#populations-that-depend-on-the-number-of-objectives));
  `vamos tune` gives every algorithm `--pop-size` (100 by default), which must
  fit in `--budget`. An assignment without it builds a population of 100.
- Every parameter has a default, and the defaults of a space run as its
  algorithm's `default()` configuration for the encoding, which a test checks
  for every space by comparing seeded runs (rule G7). `initial_solutions` and
  `repair` offer `auto`, the configuration's automatic choice, as their
  default, as Evolver's `createInitialSolutions: default`.
- In the mixed spaces, `crossover` and `mutation` choose between `mixed`, the
  default mixed operators, with one probability for every segment
  (`crossover_probability`, and `mutation_probability_factor` over the number
  of variables), and `per_segment`, an operator and a probability per segment
  (`perm_crossover`, `real_mutation_prob`, ...). Their default is `mixed`, so
  the mixed spaces pass G7 too; their segment parameters used to be active in
  every configuration, whose defaults ran differently from the default mixed
  operators.
- The segment settings of the mixed spaces of MOEA/D, NSGA-III, SMS-EMOA and
  SPEA2 (`real_mutation`, `int_crossover_prob`, ...) reach the run. Their mixed
  variation gave the operators the problem's segments without the
  configuration's settings, so every point of those spaces ran as the default
  mixed operators, and a mixed configuration of these algorithms that sets them
  runs differently now.
- The external archive is one choice, `external_archive`: `none`,
  `unbounded` or `bounded`, with `archive_prune_policy` under `bounded`, instead
  of `use_external_archive` and `archive_unbounded`.
- Polynomial and linked polynomial mutation have an index each,
  `polynomial_mutation_distribution_index` and
  `linked_polynomial_mutation_distribution_index`, instead of one shared by both.
- The rates hang from their operators: `crossover_probability` from
  `crossover`, the mutation probability from `mutation`. CCMO's and CMOEA-MS's
  spaces choose a `variation`, `crossover_and_mutation` (with `crossover` and its
  probability) or `differential_evolution` (with `de_crossover_rate`,
  `de_scale_factor` and, for CMOEA-MS, `de_variant`), as Evolver's.
- Polynomial mutation is `polynomial` in the integer spaces too (`pm` still
  builds it).
- The mutation probability is `mutation_probability_factor` in [0.25, 3.0],
  divided by the number of variables, in every space but the permutation spaces
  of the algorithms other than NSGA-II and the `per_segment` operators of the mixed spaces,
  whose probability applies to a whole solution or segment and defaults to a
  constant. The real-coded spaces of NSGA-III, SPEA2, IBEA, SMPSO, AGE-MOEA,
  RVEA, CCMO, C-TAEA, ToP and CMOEA-MS, and the binary and integer spaces of
  every algorithm but NSGA-II, sampled an absolute probability in [0.01, 0.5];
  NSGA-II's permutation space defaults to 2.0, the 2/n of
  `NSGAIIConfig.default()`. **Development after 1.6.0:** that space tunes
  `mutation_prob`, in [0.01, 0.5] and 0.1 by default, as the other permutation
  spaces do and as `NSGAIIConfig.default()` has it now. A seeded tuning draws
  other trials; a saved assignment with a factor builds the same mutation.
- **Development after 1.6.0:** `crossover_probability` defaults to 0.9 in
  `nsgaii_permutation`, `ibea_permutation` and `agemoea_permutation`, as the
  algorithms' `default()` does now; it defaulted to 1.0. The range is still
  [0.6, 1.0]. A tuning run of these three spaces that evaluates the default
  configuration, as `racing`, `irace` and `optuna` do, can end differently
  with the same seed.
- **Development after 1.6.0:** the integer spaces gain
  `polynomial_mutation_min_step`, 0 or 1 (the default), the `min_step` of the
  integer polynomial mutation, so their defaults still run as the algorithms'
  defaults. A seeded tuning of an integer space draws other trials. An
  assignment without it, such as one that VAMOS 1.x saved, builds the mutation
  without a minimum step.
- The segments of NSGA-II's mixed space sample their mutation probabilities in
  [0.01, 0.5], as the other mixed spaces do; they took the range of a factor,
  [0.25, 3.0], so above 1 every mutation applied.

The schema has no forbidden clauses: each space offers only what its algorithm
and encoding run, which a test checks by building and running seeded draws of
every space. Every seeded tuning run draws other trials, because every space
loses `pop_size` and gains or changes parameters. An assignment saved from the
spaces of VAMOS 1.3.0, with `pop_size`, `use_external_archive` or an absolute
`mutation_prob`, or with the names of VAMOS 1.2.1, builds the configuration it
built.

**VAMOS 1.5.0:** every AGE-MOEA space (`agemoea`, `agemoea_constrained`,
`agemoea_binary`, `agemoea_integer`, `agemoea_permutation` and `agemoea_mixed`)
offers `replacement`, Evolver's choice between AGE-MOEA's survival (`agemoea`,
the default) and AGE-MOEA-II's (`agemoea_ii`, Evolver's `agemoeaII`); see
[AGE-MOEA-II](../reference/algorithms.md#age-moea-ii). The default still builds
the configuration of VAMOS 1.4.0.

**VAMOS 1.5.3:** `paes`, `paes_binary`, `paes_integer`,
`paes_permutation` and `paes_mixed` are the spaces of PAES, the Pareto Archived
Evolution Strategy of Knowles and Corne ([PAES](../algorithms/paes.md)), one per encoding. PAES varies by
mutation alone, so they have no crossover and no selection: they tune
`bisections` (2 to 8), how many times the adaptive grid bisects each
objective's range, and the mutations of the encoding with their parameters, as
the other spaces of the encoding do: the real-coded space with
`mutation_probability_factor`, `initial_solutions` and `repair`, and the binary,
integer and mixed spaces as SMS-EMOA's. The permutation space samples
`mutation_prob` in [0.5, 1], where the other permutation spaces sample
[0.01, 0.5], because a mutant that the mutation leaves unchanged is an
evaluation spent on a copy of the current solution. `external_archive` is the
choice of the other spaces, and `pop_size`, the size of PAES's archive, is a run
setting. Every default is `PAESConfig.default()`'s for the encoding: 5
bisections, and polynomial mutation 1/n with index 20 for real variables,
bit-flip 1/n, polynomial mutation 1/n for integers, a swap of every mutant, and
the mixed mutation 1/n; an assignment without `bisections` gets 5.
`vamos tune --algorithm paes` tunes the real-coded space, and `paes_binary`,
`paes_integer` and `paes_permutation` the others; Studio offers PAES for every
encoding.

**VAMOS 1.5.3:** `gde3` is the space of GDE3, the third version of
Generalized Differential Evolution of Kukkonen and Lampinen ([GDE3](../algorithms/gde3.md)),
for real variables. GDE3's variation is DE/rand/1/bin alone, so the space has no
crossover, mutation or selection, and no `mutation_probability_factor`: it tunes
`de_crossover_rate` (CR, in [0, 1]) and `de_scale_factor` (F, in [0.1, 1]), the
`initial_solutions`, the `repair` of the bounds and the `external_archive`, as the
other real-coded spaces do. Every default is `GDE3Config.default()`'s, jMetal's GDE3
runner: CR = 0.5 and F = 0.5, and an assignment without them gets these values.
`pop_size`, the paper's NP, is a run setting. `vamos tune --algorithm gde3` tunes it,
and Studio offers GDE3 for real variables.

**VAMOS 1.5.3:** `pesa2`, `pesa2_binary`, `pesa2_integer`,
`pesa2_permutation` and `pesa2_mixed` are the spaces of PESA-II, region-based
selection in PESA ([PESA-II](../algorithms/pesa2.md)), one per encoding.
Region-based selection is PESA-II's own, so they have no selection: they tune
`bisections` (2 to 8), how many times the adaptive grid bisects each
objective's range, `internal_population_size` (2 to 50), the candidates of
each generation, and the crossovers and mutations of the encoding with their
parameters, as SMS-EMOA's spaces do, with the crossover probability, the
papers' crossover rate, in [0.5, 1]: the real-coded space with
`mutation_probability_factor`, `initial_solutions` and `repair`, and the binary,
integer, permutation and mixed spaces as SMS-EMOA's. `external_archive` is the
choice of the other spaces, and `pop_size`, the size of PESA-II's archive, is a
run setting. A tuned internal population is at most `pop_size`: the tuning
budgets cover twice the population, which the opposition-based initializer
evaluates. Every default is `PESA2Config.default()`'s for the encoding: 5
bisections, an internal population of 10 and crossover probability 0.7, SBX
with index 20 and polynomial mutation 1/n with index 20 for real variables and
integers, uniform crossover and bit-flip 1/n, order crossover and a swap of
probability 0.1, and the mixed crossover and mutation; an assignment without
them gets 5 bisections and an internal population of 10. `vamos tune
--algorithm pesa2` tunes the real-coded space, and `pesa2_binary`,
`pesa2_integer` and `pesa2_permutation` the others; Studio offers PESA-II for
every encoding.

### Spaces of the algorithms for one objective

**Development after 1.6.0.** Each algorithm for [one objective](../guide/single-objective.md)
has a space for every encoding that it takes:

| Space | What it tunes |
| --- | --- |
| `de` | The strategy (`de_strategy`), CR, F, the initial solutions and the repair of the bounds |
| `shade`, `lshade` | The sizes of the memory and the archive, what the archive stores, the initial solutions and the repair, and L-SHADE's p. They adapt CR and F by themselves |
| `pso` | The topology, the two weights, the largest speed and the initial solutions |
| `cmaes` | The initial step and the growth of the population in each restart |
| `ga`, `ga_binary`, `ga_integer`, `ga_permutation`, `ga_mixed` | The crossovers and mutations of NSGA-II's space for the encoding, the selection, the number of children and the replacement |
| `cro`, `cro_binary`, `cro_integer`, `cro_permutation`, `cro_mixed` | The same crossovers and mutations, and the parameters of the reef |
| `crosl` | Which substrates there are and their parameters, the parameters of the reef, the mutation, and whether there is a local search and a restart |
| `ils_permutation`, `ils_binary` | The moves, which improvement the descent takes, the perturbation and the acceptance |
| `vns_permutation`, `vns_binary` | The moves, the improvement, the shaking and its sizes |
| `sa_permutation`, `sa_binary` | The moves and the cooling |
| `tabu_permutation`, `tabu_binary` | The moves, the tenure and the aspiration by age |

The defaults of a space run as the algorithm's `default()` configuration. **A parameter is
in a configuration only when it does something**: `harmony_width`, for example, only when
`harmony_substrate` is `true`. The binary spaces of the last four have no moves to choose,
because there is only the change of one bit.

`config_from_values` reads them, as any other space:

```python
from vamos import optimize
from vamos.algorithms import config_from_values
from vamos.parameter_spaces import builtin_parameter_space

space = builtin_parameter_space("de")
values = {**space.default_values(), "de_crossover_rate": 0.3}
config = config_from_values(space, values, pop_size=50)
result = optimize("rastrigin", algorithm="de", algorithm_config=config, max_evaluations=20_000, seed=1)
print(config.strategy, config.cr, config.f)  # rand/1/bin 0.3 0.5
```

- **`vamos tune` takes the name of a space**, so ILS, VNS, SA and tabu search need their encoding, and a tour needs its number of cities: `--algorithm ils_permutation --problem tsp_kroa100 --n-var 100`.
- **The population is a run setting**, as in the other spaces, 100 by default. That is not
  the default of CMA-ES, `4 + floor(3 ln n)`, or L-SHADE, `18 n` for `n` variables: give
  `--pop-size` when you tune them. ILS, VNS, simulated annealing and tabu search have none.
- **A GA space needs a population of 10 or more**, the largest tournament, and `crosl` of 7
  or more, one square for each substrate.
- **In `crosl`, with every substrate off, the reef has the two-point crossover alone.** With
  `crossover_substrate` as the only one, and no local search and no restart, it is CRO.
- **`vamos tune` runs the registered problems**, and those with one objective have real
  variables or permutations. For the binary, integer and mixed spaces, compare the
  configurations in your own code.
- Studio does not offer these algorithms.

### Constrained spaces

**VAMOS 1.2.0:** `nsgaii_constrained`, `nsgaiii_constrained`,
`smsemoa_constrained` and `agemoea_constrained` are the real-coded spaces of
those algorithms with the parameter `constraint_handling`: the six techniques of
[choose a constraint-handling technique](../reference/constraints.md#choose-a-constraint-handling-technique)
and the parameters of three of them, with the ranges of Evolver's constrained
spaces, such as `NSGAIIDoubleConstrained`. The parameters are named after the
technique, such as `epsilon_initial_quantile` or `push_pull_window_fraction`;
`config_from_assignment("nsgaiii_constrained", assignment)` builds the
configuration, and `vamos tune --algorithm nsgaiii_constrained` tunes it.
`rvea_constrained` and `smpso_constrained` offer the four techniques that RVEA
and SMPSO take, with the parameters of `epsilon_constrained` and `push_pull`,
as Evolver's `RVEADoubleConstrained` and `MOPSOConstrained`.
`moead_constrained` adds MOEA/D's `subproblem_update_criterion` and the
parameters of `improved_epsilon` (`improved_epsilon_tao`,
`improved_epsilon_feasibility_ratio_threshold`,
`improved_epsilon_decay_fraction`), with the ranges of Evolver's
`MOEADDoubleConstrained` space.

**VAMOS 1.5.3:** `nsgaii_constrained`, `nsgaiii_constrained`,
`smsemoa_constrained` and `agemoea_constrained` also offer four techniques
that Evolver does not have: `static_penalty`, with
`static_penalty_coefficient` (logarithmic in [1e-2, 1e8], default 1e6,
pymoo's default penalty); `dynamic_penalty`, with `dynamic_penalty_constant`
(logarithmic in [0.01, 10], default 0.5), `dynamic_penalty_alpha` and
`dynamic_penalty_beta` (in [1, 3], default 2), Joines and Houck's P(2, 2)
with `C = 0.5`, the most pressing of the settings they tested;
`violation_objective`, with Dam and Truong's options `violation_objective_norm`
(`l1`, `l2_squared` or `linf`) and `violation_objective_ratio` (`none`, `equal`
or `cdf`, with `violation_objective_cdf_alpha` in [0.1, 2], default 0.5), and in
`nsgaii_constrained` also `violation_objective_feasible_first`; and
`shift_penalty`, with `shift_penalty_constant` (in
[1, 5], default 2: Ma and Wang's `c`, whose sensitivity study found 2 and 3
best and 0.5 and 1 worse). `nsgaii_constrained` also offers five techniques
that their papers define for NSGA-II: `two_rankings`, `adaptive_tradeoff` and
`multiple_constraint_ranking`, which have no parameters;
`infeasibility_driven`, with `infeasibility_driven_proportion` (in
[0.05, 0.5], default 0.2, Ray et al.'s "small percentage" of infeasible
solutions); and `ensemble`, with `ensemble_nds_weight`, `ensemble_cdp_weight`,
`ensemble_mcr_weight` and `ensemble_dpf_weight` (each in [0, 1], default 1/4,
normalized to sum 1). `cdp` stays the default. Seeded tuning runs of those
spaces draw different trials, and `to_evolver` refuses the nine techniques,
which Evolver cannot run.

**VAMOS 1.4.0:** the technique parameters have no default in VAMOS,
jMetal or Evolver, so the grammars default to the settings of the papers that
introduced the techniques: for `epsilon_constrained`, the quantile 0.2, the
exponent 5 and the decay fraction 0.8 (Takahama and Sakai: epsilon starts at
the individual at 0.2N and reaches 0 at 0.8 of the run); for `push_pull`, the
threshold 0.001, the window 0.02, the decay fraction 0.8, the exponent 2, the
feasibility threshold 0.95 and the reduction 0.1 (Fan et al.); 0.45 for
`stochastic_ranking` (Runarsson and Yao); and 0.1, 0.95 and 0.8 for
`improved_epsilon`.

**VAMOS 1.2.0:** `ccmo` is the real-coded space of
[CCMO](../algorithms/ccmo.md), which handles constraints itself: `pop_size`
(20 to 200, the size of each of its two populations) and the crossover, which
chooses the variation. SBX, BLX-alpha and arithmetic crossover select the GA
variation, with `crossover_prob` and their own parameters; `de` selects the DE
variation, with `de_cr` and `de_f` in [0, 1] and no `crossover_prob`. Mutation,
initializer and repair are those of the other real-coded spaces. An assignment
without `crossover_prob`, `de_cr` or `de_f` gets the published values: 1.0, and
CR = 1 and F = 0.5. `vamos tune --algorithm ccmo` tunes it.

**VAMOS 1.2.0:** `ctaea` is the real-coded space of
[C-TAEA](../algorithms/ctaea.md), which also handles constraints itself:
`pop_size` (20 to 200, the requested number of weight vectors, from which
C-TAEA generates its population: 91 for 100 and three objectives) and a
two-parent crossover, SBX, BLX-alpha or arithmetic, with `crossover_prob` and
its own parameters. Mutation, initializer and repair are those of the other
real-coded spaces. An assignment without `crossover_prob` gets 1.0, the
published value. `vamos tune --algorithm ctaea` tunes it.

**VAMOS 1.2.0:** `top` is the real-coded space of
[ToP](../algorithms/top.md), which also handles constraints itself:
`pop_size` (20 to 200), the crossover rate `de_cr` (0 to 1) and scale factor
`de_f` (0.1 to 1) of its differential evolution, which has no crossover
choice, and the thresholds of its switch between phases, `delta_threshold`
(0.05 to 0.5), `feasible_ratio_threshold` (0.1 to 0.9) and
`phase_one_evaluation_fraction` (0.5 to 1). Mutation, initializer and repair
are those of the other real-coded spaces. An assignment without `de_cr`,
`de_f` or a threshold gets the value of PlatEMO's implementation: CR = 1,
F = 0.5, and 0.2, 1/3 and 0.9. `vamos tune --algorithm top` tunes it.

**VAMOS 1.2.0:** `cmoeams` is the real-coded space of
[CMOEA-MS](../algorithms/cmoeams.md), which also handles constraints itself:
`pop_size` (20 to 200), `feasible_ratio_threshold` (0.1 to 0.9), the paper's
`lambda`, and the crossover, which chooses the variation. SBX, BLX-alpha and
arithmetic crossover select the GA variation, with `crossover_prob` and their
own parameters; `de` selects the DE variation, with `de_cr` (0 to 1), `de_f`
(0.1 to 1), `de_variant` (`rand_1_bin` or `rand_1_exp`) and no
`crossover_prob`. Mutation, initializer and repair are those of the other
real-coded spaces. An assignment without `crossover_prob`, `de_cr`, `de_f`,
`de_variant` or `feasible_ratio_threshold` gets the published values: 1.0,
CR = 1, F = 0.5, the binomial crossover and 0.5. `vamos tune --algorithm
cmoeams` tunes it.

**VAMOS 1.5.3:** `pps` is the real-coded space of
[PPS](../algorithms/pps.md), which also handles constraints itself: MOEA/D's
`neighborhood_size` (5 to 50), `neighborhood_selection_probability` (0 to 1)
and `maximum_number_of_replaced_solutions` (1 to 5); the crossover rate `de_cr`
(0 to 1) and scale factor `de_f` (0.1 to 1) of its differential evolution,
which has no crossover choice; the switch between its stages,
`switch_threshold` (1e-4 to 0.05, log-uniform) and `switch_window` (5 to 100
generations); and its epsilon level, `feasibility_ratio_threshold` (0.1 to 2, a
bound on the ratio of feasible to infeasible solutions), `tao` (0.01 to 0.5),
`cp` (1 to 10) and `decay_fraction` (0.5 to 1). Mutation, initializer and
repair are those of the other real-coded spaces. Every default is the paper's,
and so is the value of a parameter missing from an assignment: 30, 0.9 and 2,
CR = 1 and F = 0.5, 1e-3 and 20, and 0.95, 0.1, 2 and 0.8. As for MOEA/D, an
assignment with `n_obj` runs the largest population up to its `pop_size` that
has weight vectors: 190 for 200 and three objectives. `vamos tune --algorithm
pps` tunes it.

### Parameters that reach the algorithm

**VAMOS 1.3.0:** every parameter of a built-in space changes the
configuration that it builds, and the real-coded spaces no longer offer
`repair="round"` or `blx_repair="round"`: rounding continuous variables to
integers puts the whole population on the vertices of the bounding box, where
mutation has no further effect. The SMPSO spaces drop `repair`, which never
reached the configuration: SMPSO clips each new position to the bounds, and its
polynomial mutation keeps it inside. The SPEA2 spaces drop
`selection_pressure`, because SPEA2 always mates with its own binary
tournament. An assignment saved from an earlier space still builds:
`repair="round"` as before, while SMPSO and SPEA2 ignore the dropped
parameters, as they always did.

**Development after 1.6.0:** the `smpso_mixed` space drops `perm_mutation` and
`perm_mutation_prob`. SMPSO does not run mixed problems with a permutation
segment, because its particles move by adding a velocity, so these parameters
could not change a run. With the same seed, a campaign on this space samples
other configurations than in VAMOS 1.6.0. An assignment saved from the earlier
space still builds the same configuration.

### Populations that depend on the number of objectives

The parameter spaces do not know the problem, but two algorithms need its
number of objectives: RVEA derives its population from `n_partitions`, and
MOEA/D needs one weight vector per individual. `vamos tune` adds `n_obj` to the
assignment of both before building the configuration, and code that builds
configurations from assignments with `config_from_assignment` must do the same.

**VAMOS 1.2.0:** with `n_obj` of three or more, MOEA/D runs the
largest population, at most the sampled `pop_size`, that has weight vectors: a
complete Das-Dennis lattice or one of the packaged jMetal weight files. A
sampled `pop_size` of 60 thus runs 55 individuals with three objectives, the
lattice of nine divisions, and a lattice is never truncated. Before, `vamos
tune` did not pass `n_obj` to MOEA/D, and every other sampled population failed
and got the failure score: most MOEA/D candidates on a three-objective problem.

**VAMOS 1.3.0:** `vamos tune` records the population a trial ran
when it differs from the sampled one: `"details": {"effective": {"pop_size": 136}}`
for a sampled 150 with three objectives in `tuning_history.json`, and
`best_config_effective` in `tuning_summary.json` for the returned configuration
(`{}` when it runs as sampled). `assignment_adjustments(algorithm, assignment)`
in `vamos.engine.tuning.racing.bridge_assignments` gives the same values for code
that builds configurations with `config_from_assignment`, and the resolved spec of
a run records its population and where its weights come from (see the
[MOEADConfig reference](../reference/api/algorithms/moead.md)).

**VAMOS 1.3.0:** the RVEA spaces sample `pop_size` in [20, 200],
as the other algorithms do, instead of `n_partitions` in [4, 12]. RVEA runs the
largest complete Das-Dennis lattice with at most `pop_size` directions for the
assignment's `n_obj`: a sampled `pop_size` of 100 runs 100 individuals with two
objectives, 91 with three (12 partitions) and 55 with ten (2 partitions). The
fixed range of partitions gave 5 to 13 individuals with two objectives and up
to 293,930 with ten. An assignment with `n_partitions`, saved from an earlier
space, still builds that lattice, and `--smoke` caps RVEA's `pop_size` as it
does for the other algorithms.

**VAMOS 1.4.0:** the spaces do not sample `pop_size`, so these
derivations start from the fixed `pop_size` of the run, which the caller adds
to the assignment with `n_obj` and which `vamos tune` takes from `--pop-size`
for every algorithm, RVEA included: with three objectives and `--pop-size 100`,
NSGA-III and RVEA use the lattice of 91 directions (NSGA-III keeps a population
of 100) and MOEA/D the packaged jMetal weights of 100 individuals. The rules do
not change, so a saved assignment with its `pop_size` builds the population it
built. The `effective` record compares with that fixed population: with
`--pop-size 150` and three objectives, every MOEA/D trial records
`{"pop_size": 136}`.

**VAMOS 1.5.0:** with four objectives and a `pop_size` from 100
to 119, MOEA/D runs the 100 vectors of the packaged `W4D_100.dat`, which VAMOS
1.4.0 skipped because the file held them twice: it ran 84 individuals, the
lattice of six divisions. A saved assignment with such a population now builds
100 individuals; the other populations are unchanged.

**VAMOS 1.6.0:** MOEA/D and PPS run the sampled or fixed
`pop_size` as it is for any population from `n_obj` to 5000, with the Riesz
s-energy set of seed 0 as weights when no complete lattice has it, so trials
no longer record an `effective` population there: `--pop-size 150` with three
objectives runs 150 individuals, not 136, and `--pop-size 100` the Riesz
s-energy set instead of jMetal's `W3D_100.dat`. RVEA does the same, with
the lattice of exactly `pop_size` vectors when there is one and otherwise the
Riesz s-energy set of seed 0, as `RVEAConfig.default(pop_size=...)`:
`--pop-size 100` with three objectives runs 100 individuals instead of the
lattice of 91, and a sampled 150 runs 150 instead of 136. An assignment with
`n_partitions`, saved from a space of VAMOS 1.2.1, still builds that lattice.
Above 5000 without a lattice, MOEA/D, PPS and RVEA run the larger of 5000 and
the largest lattice that fits, and the trial records it as `effective`; the
`effective` record now covers RVEA too, whose largest lattice VAMOS 1.5.3 ran
without recording it. NSGA-III keeps `pop_size` with the largest lattice that
fits in it.

`optuna` and `bohb_optuna` suggest parents before the parameters that depend on
them, whatever their declaration order, and record only active suggestions in
`trial.params`. `smac3` and `bohb` receive the dependencies as ConfigSpace
conditions, so their models see them too. Several conditions on one parameter
are combined with AND, and descendants of an inactive parameter stay inactive.
The ConfigSpace translation supports comparisons of `cfg['parent']` with a
scalar literal (`==`, `!=`, `<`, `<=`, `>`, `>=`), boolean parents, and
`and`/`or`/`not`; any other condition, an unknown parent, or a dependency cycle
fails with an explicit error before sampling starts. `AlgorithmConfigSpace`
samples and encodes parameters in the same dependency order, so a parameter
may be declared before its parent. `irace` receives the same subset as
irace conditions; see [The irace backend](#the-irace-backend).

**VAMOS 1.4.0:** a built-in space reaches every backend as the
view of its grammar (see [Parameter spaces as grammars](#parameter-spaces-as-grammars)),
and the backends read the grammar instead of condition expressions. ConfigSpace
(`smac3`, `bohb`) gets hyperparameters with the grammar's defaults, an
`EqualsCondition` for every parameter of a production and an `InCondition` with
all the values of a node for its global sub-parameters below the root. `optuna`
and `bohb_optuna` walk the tree depth-first, suggesting each active parameter,
and the first trial of a new study is the space's default configuration, which
runs as the algorithm's `default()`. irace gets `parent == "value"` and
`node %in% c(...)` conditions and the default configuration as its first
initial configuration. `racing` samples by walking the tree, so only the
active parameters draw values, and races the default configuration with its
draws; `random` samples the same way. Seeded runs of every backend draw other
trials. A hand-written `ParamSpace` keeps the condition translation above.

HpBandSter's native BOHB accepts no seed, and its configuration generator draws
from NumPy's global random state. The `bohb` backend gives the generator of
each search a private random stream derived from the tuning seed instead.
NumPy's global state therefore remains entirely the caller's, including inside
the evaluation callback. With one worker (`--n-jobs 1`) a native BOHB search is
reproducible for a seed; with several workers, the order in which results
arrive can still change it.

Inactive parameters never changed how a candidate algorithm was built, so the
scores of studies persisted by earlier versions remain comparable and keep
their namespace. Their stored trials may record inactive values; when such a
study is resumed, the history and the best configuration leave them out. Seeded
`random` and `racing` searches propose the same candidates as VAMOS 1.0.2,
without an inactive `mutation_eta`, except for MOEA/D: its `mutation_eta` moved
into the polynomial-mutation block, so a seeded MOEA/D search proposes
different candidates.

### The irace backend

`vamos tune --backend irace` runs the R package irace. In the CLI,
`--tune-budget` is irace's `maxExperiments`, as for `racing`; `--n-jobs`
becomes irace's `parallel`; `--irace-rscript` selects `Rscript`;
`--irace-instance-seeds` chooses who provides the seeds (below);
`--irace-option KEY=VALUE` adds a scenario option and may be repeated; and
the scenario, `irace.log` and `irace.Rdata` are kept in `<output>/irace`
unless `--irace-work-dir` names another directory. The CLI rejects
`--timeout-seconds` and `--fidelity-levels` with this backend, and falls
back through `--backend-fallback` only when the configured `Rscript` is
missing. irace needs many experiments even for a short race: the built-in
real-valued NSGA-II space requires at least 728 with its default iterations,
so `--smoke` uses 64 experiments and one iteration (`nbIterations=1`) unless
that option is given.

In Python, `ModelBasedTuner(backend="irace")` belongs to the
implementation-level API described in
[Programmatic API status](#programmatic-api-status). It keeps the contract of
the other model-based backends: `tuner.run(eval_fn)` calls
`eval_fn(assignment, ctx)` in the calling process and returns the best
configuration and the history.

VAMOS writes an irace scenario in `irace_work_dir` (a temporary directory by
default) and runs irace with `irace_rscript` (`Rscript` by default). irace's
target runner is a small client, started with the current Python interpreter,
that forwards each experiment over a local socket to the running tuner and
returns the cost; scores are negated when the task maximizes, because irace
minimizes. An error raised by `eval_fn` stops irace and is re-raised as the
cause of a `RuntimeError`.

- **Space:** the `ParamSpace` becomes an irace parameter file. Conditions use
  the subset described in [Conditional parameters](#conditional-parameters);
  conditions with `or` or `not` also require every parent they read to be
  active, as VAMOS does. Categorical choices must have distinct tokens made of
  letters, digits, `_`, `.`, `+` or `-`. irace rounds real values to four
  decimal places by default. **VAMOS 1.4.0:** a built-in space
  gives one condition per edge of its grammar's tree, and its default
  configuration is the first of the initial configurations.
- **Instances and seeds:** by default each instance/seed pair of the task is an
  irace instance of a deterministic race, so `ctx.seed` always comes from
  `task.seeds`. With `irace_instance_seeds="irace"`, irace receives the
  instances and draws the seeds itself.
- **Budget:** `maxExperiments` is `max_trials` times the number of task pairs
  unless `irace_max_experiments` is given; each call uses
  `task.budget_per_run`. There is one fidelity level and no wall-clock limit.
- **Parallelism and options:** `n_jobs` becomes irace's `parallel`, so
  `eval_fn` must be thread-safe when it is greater than one. `seed` becomes
  irace's seed, `irace_initial_configs` its initial configurations, and
  `irace_options` adds other scenario options; the options the backend writes
  itself are rejected there.
- **Result:** the best configuration is irace's first final elite. The history
  has one entry per configuration, scored with `task.aggregator` over its
  evaluations; `details` records the number of evaluations and the final elite
  rank. `irace.Rdata` and `irace.log` stay in `irace_work_dir` when it is set.

### Persistent Optuna studies are scoring-contract versioned

In VAMOS 1.2.0, when `optuna` or `bohb_optuna` uses `--optuna-storage`, the maintained CLI treats
`--optuna-study-name` as a base name and appends
`__vamos_cli_final_population_hv_v1` to the effective persisted study name. The
same versioned namespace is used whether `--optuna-load-if-exists` is enabled or
disabled.

This isolation is intentional: trials persisted by an older VAMOS tuning CLI
may contain archive-derived scores and a different search space, so they must
not compete with trials scored under the current final-population HV contract.
Reusing the same base study name resumes only studies from this contract
version. A future incompatible scoring/search-space change must use a new
namespace rather than mixing historical trial values.

**VAMOS 1.2.0:** a resumed study runs only the trials that
`--tune-budget` still allows: its finished trials (complete, pruned or failed)
count, so running the same command again after an interruption completes the
budget instead of adding `--tune-budget` trials each time, as VAMOS 1.1.0 did.
Every study also has a name without `--optuna-storage` (the task, backend and
seed), because `bohb_optuna`'s Hyperband pruner assigns each trial to a bracket
from a hash of that name; with one worker, `bohb_optuna` is now reproducible
for a seed, as the other backends were. VAMOS 1.1.0 let Optuna draw a random
name, so the same seed gave different searches.

**VAMOS 1.2.1:** the CLI appends
`__vamos_cli_final_population_hv_v2`. VAMOS 1.2.0 changed the built-in search
spaces and the scores but kept `_v1`, so a `_v1` study can mix trials from two
contracts, and Optuna cannot resume a study in which a categorical parameter
offers other choices: it stops with `ValueError: CategoricalDistribution does
not support dynamic value space`. Since VAMOS 1.2.1 the CLI uses `_v2`, so a
study stored by an earlier version is not resumed: the same command starts a
new study, and the stored one stays in the storage under its `_v1` name.
Persistent SMPSO studies keep `__vamos_cli_leaders_hv_v1`, the namespace that
VAMOS 1.2.0 introduced with its leaders-archive score.

**VAMOS 1.3.0:** VAMOS 1.3.0 changes the built-in search spaces
again, with other categorical choices, so the CLI appends
`__vamos_cli_final_population_hv_v3`, and SMPSO studies, whose spaces also
change, take `__vamos_cli_leaders_hv_v2`. A study stored by VAMOS 1.2.1 or
earlier is not resumed under the new names.

**VAMOS 1.4.0:** the hash of the searched space replaces the
version suffix. The CLI appends the scoring contract and the first 16
hexadecimal digits of the SHA-256 of the space it searches (the built-in
grammar without the archive controls, `space.identity`):
`__vamos_cli_final_population_hv_<hash>`, or `__vamos_cli_leaders_hv_<hash>`
for SMPSO. A changed space is therefore a new study, without a hand-bumped
suffix, and a study stored by VAMOS 1.3.0 or earlier, whose names end in `_v1`
to `_v3`, is not resumed.

**Development after 1.6.0:** the name also ends in 16 hexadecimal digits of the
evaluation protocol, so a study holds only trials whose scores can be compared:

- **A new study starts** when you change the training instances or seeds,
  `--n-var`, `--n-obj`, `--budget`, `--pop-size`, `--ref-point`,
  `--aggregate-mode`, `--runtime-penalty`, `--failure-score` or a fidelity
  option, with or without `--optuna-study-name`.
- **The same study goes on** when you change only `--tune-budget`, `--n-jobs`,
  `--timeout-seconds`, or the validation, test and finisher options.
- **Studies stored by VAMOS 1.6.0 or earlier** are not resumed. They stay in the
  storage under their old names.
- **With one objective** the name has `__vamos_cli_best_objective` instead. If the storage
  has a study of hypervolumes with the same base name, the command stops and asks for
  another `--optuna-study-name` or `--optuna-storage`; it does not touch the stored study.

In VAMOS 1.6.0 and earlier none of those settings entered the name. A second
tuning in the same storage, for other `--instances` for example, could find its
`--tune-budget` spent, evaluate nothing and return the best configuration and
score of the first one, or mix the trials of both. If you tuned more than one
set of problems or budgets in one storage, look at `evaluations` in
`tuning_summary.json`: a 0 means that the result comes from stored trials only.
Without `--optuna-study-name`, the name now begins with the tuned instances. It
began with the default of `--problem`, `zdt1`, even when `--instances` was given,
and so did the `problem` of `tuning_summary.json`.

## Split-based tuning

For a larger campaign, use explicit instance splitting and post-tuning stages:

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

The key controls include:

- `--algorithm`: algorithm family to tune;
- `--instances`: comma-separated problem list; overrides `--problem`;
- `--backend`: `racing`, `random`, `optuna`, `bohb_optuna`, `smac3`, `bohb`,
  or `irace`;
- `--backend-fallback`: fallback when an optional model backend is unavailable;
- `--split-strategy`: `suite_stratified` or `random` instance splitting;
- `--split-seed`: random seed for the instance split;
- `--seed`: coupled global tuner seed and base for training algorithm seeds;
- `--n-seeds`: number of training algorithm seeds derived from `--seed`;
- `--validation-seeds`, `--test-seeds`: optional explicit post-selection seed
  schedules;
- `--ref-point`: global HV reference point used by the CLI scorer;
- `--budget`: ordinary candidate-run budget; not a cap on enabled racing
  multi-fidelity levels;
- `--tune-budget`: racing or irace experiments, or model trials;
- `--irace-rscript`, `--irace-instance-seeds`, `--irace-work-dir`,
  `--irace-option`: irace settings; see [The irace backend](#the-irace-backend);
- `--multi-fidelity` / `--no-multi-fidelity`: enable or disable racing
  multi-fidelity execution (off by default for racing since VAMOS 1.2.0);
- `--fidelity-levels`: explicit increasing candidate-run budgets for the
  multi-fidelity schedule;
- `--aggregate-mode`: aggregation across instance/seed scores;
- `--n-jobs`: parallel workers (`-1` means CPU cores minus one);
- `--optuna-storage`, `--optuna-study-name`: persistent Optuna storage and the
  base study name used by the contract-versioned namespace;
- `--run-validation`, `--run-test`: optional post-tuning evaluation stages;
- `--run-statistical-finisher`: optional paired-test selection on the training
  split top-k. With `--finisher-use-friedman`, a Friedman test over the blocks
  runs first and skips the paired tests when it finds no difference.
  **Development after 1.6.0:** when every block ties every candidate, the
  finisher reports `friedman_no_difference` with `friedman_pvalue` 1; VAMOS
  1.6.0 ran the paired tests, which kept every candidate, so the winner is the
  same. [Statistical methods](../reference/statistics.md) describes the tests.

Define the split and budget schedule before interpreting results. Tuning chooses
among candidate configurations; validation can support model-selection
decisions; the final test split should answer the pre-specified performance
question without being fed back into another tuning round.

## Artifacts and provenance

Tuning output includes:

- `best_config_raw.json` and `best_config_active.json`;
- `tuning_history.json` and `tuning_history.csv`;
- `tuning_summary.json`;
- `split_instances.csv` and `split_seeds.json`;
- optional finisher/validation/test artifacts when those stages are enabled.

**VAMOS 1.2.0:** `best_score` in `tuning_summary.json` is the
score of the returned configuration (`best_config_*.json`): racing's final
choice, the statistical finisher's winner or irace's first elite, which need
not be the highest score of the history; `best_history_score` is that highest
score. VAMOS 1.1.0 wrote the highest history score as `best_score`. In racing,
`start_instances` only sets how many instances the first stages use; the
schedule interleaves the other, already shuffled, instances, so it changes
little. Rank elimination breaks ties by position, so with identical scores
(identical failure scores, for example) the configurations sampled first
survive.

The champions of `selected_configs_validation.json` are chosen by their scores
on the validation instances and seeds, never by the tuning score:

- **`champion_global`** has the best aggregated score, `score_agg` in
  `validation_metrics.csv`, which `--aggregate-mode` defines;
- **`champion_robust`** has the best 25th percentile, `score_p25`;
- **`champion_fast`** has the best mean, `score_mean`; "fast" does not refer to
  runtime.

With the default `--aggregate-mode mean`, `champion_global` and `champion_fast`
are the same candidate. Ties keep the candidate with the better aggregated
score, and then the one that comes first in the top-k. Before this correction,
the guide said that `champion_global` had the best tuning score; no release
chose it that way.

**Development after 1.6.0:** validation and the statistical finisher take their
top-k in the order of the search, not by the raw scores of the history. Two
scores compare only when both trials ran on the same instances, seeds and
budget, and several backends stop trials early. The order is:

- **`racing`:** the survivors by their score on the instances and seeds they all
  ran, which is `shared_score` in the `details` of `tuning_history.json`, and
  then the eliminated configurations by the evaluations they completed. The
  race's choice is always the first candidate.
- **`irace`:** its elites in their order, then the rest by evaluations.
- **`optuna` and `bohb_optuna`:** the completed trials, then the pruned ones by
  the fidelity levels they reached.
- **`smac3` and `bohb`:** the trials with a larger budget first.

The score decides among equals, and alone with `random`. When a race leaves
fewer survivors than the top-k, eliminated configurations complete the list;
the stage evaluates every candidate again on all its instances and seeds. VAMOS
1.6.0 and earlier sorted the history by score, so a configuration that a race
had eliminated after a few easy instances could take the place of the
survivors, and the finisher could return it as `best_config`.

Keep these together with the command/configuration and environment used for the
campaign. A best configuration without its search space, seeds, HV reference
point, fixed final-population score source, aggregation rule, budget/fidelity
schedule, and split is not a reproducible tuning result.

## Archive studies are separate from ordinary CLI tuning

The 1.6.0 CLI intentionally excludes external-archive controls from its
ordinary algorithm-configuration search so every candidate is compared on the
same final-population basis. If archive capacity, pruning, or archive-enabled
result semantics are themselves the research question, define them explicitly
as experimental variants and compare them under a pre-specified, common metric
and result-source protocol. For publication-grade claims, run the selected
variants on held-out blocks through the stable Study lifecycle and retain the
canonical run provenance.

## Ablation planning

`vamos ablation` is also experimental. For a durable scientific comparison of
already chosen variants, the stable study lifecycle is preferable: represent
each scientifically distinct configuration explicitly, plan the matrix before
execution, and retain canonical run provenance.

What VAMOS calls an ablation is a comparison of predefined variants: every
variant runs on every problem and seed as its own study. It is not the
ablation analysis of Fawcett and Hoos (2016), which walks a path from a source
configuration (the default) to a target configuration (a tuned one), greedily
choosing at each step the parameter change that helps most, and uses racing to
make the steps cheaper. VAMOS neither builds that path nor connects it to the
output of `vamos tune`.

**VAMOS 1.2.0:** every key of `base_config` and of a variant's
`config_overrides` is either an ablation setting (`population_size`,
`offspring_population_size`, `eval_strategy` and `output_root`) or a field of
the algorithm configuration, such as `pop_size` or
`crossover: [sbx, {prob: 0.5}]`, which reaches the study's `algorithm_configs`.
Any other key fails with a `ConfigurationError` that suggests the closest
field. `pop_size` and `offspring_size` set the same sizes as
`population_size` and `offspring_population_size`: a variant's value wins over
`base_config` whichever name each one uses, and one mapping cannot give the
two names different values. Operators are accepted as `[name, {params}]` pairs or as mappings with
`method`, in `config_overrides` and in `variations`. Every variant is planned
before the first one runs, so an invalid variant stops the ablation before any
run. With `vamos ablation`, each variant writes its studies to
`<output_root>/<variant>/study-NNNN` unless `--flat-output` or
`per_variant_output_root: false` is given, and `output_root_by_variant` moves
one variant elsewhere. VAMOS 1.1.0 kept only `population_size`,
`offspring_population_size` and `eval_strategy`, so a variant that changed any
other key silently ran the base configuration; it wrote every study to
`<output_root>/study-NNNN`, and the mapping form of an operator in `variations`
failed after the earlier variants had already run.

**Development after 1.6.0:** a variant whose name is its folder must stay inside
`output_root`. A name such as `../a`, an absolute path, or on Windows a name with
a character that a folder cannot have, such as `?`, stops the ablation before any
run. VAMOS 1.6.0 and earlier wrote the first two outside `output_root`, and
stopped at the third after running the earlier variants. To send a variant
elsewhere, use `output_root_by_variant`.

```python
from pathlib import Path

from vamos import StudySpec, create_study, plan_study

output_root = Path("results/ablation_demo")
summaries = {}
for variant, population_size in {"baseline": 50, "tuned": 80}.items():
    spec = StudySpec(
        problems=["zdt1", "dtlz2"],
        algorithms=["nsgaii"],
        seeds=[1, 2, 3],
        max_evaluations=20_000,
        pop_size=population_size,
        algorithm_configs={"nsgaii": {"pop_size": population_size}},
        labels={"workflow": "ablation", "variant": variant},
    )
    planned = plan_study(spec)
    completed = create_study(spec, output=output_root / variant).run()
    assert completed.plan_id == planned.plan_id
    summaries[variant] = completed.summarize()
```

Build caller-specific analysis tables from `StudySummary.rows`, but retain the
canonical provenance fields (`study_id`, `plan_id`, `task_id`,
`selected_run_id`, `run_manifest_path`, and `run_manifest_sha256`). A derived
table is an analysis artifact, not resume authority.

For executable ablation material, see:

- [`examples/tuning/ablation_runner.py`](https://github.com/vamos-optimization/VAMOS/blob/main/examples/tuning/ablation_runner.py);
- [`notebooks/2_advanced/32_ablation_planning.ipynb`](https://github.com/vamos-optimization/VAMOS/blob/main/notebooks/2_advanced/32_ablation_planning.ipynb);
- [`examples/configs/study_nsgaii.json`](https://github.com/vamos-optimization/VAMOS/blob/main/examples/configs/study_nsgaii.json) for a configuration whose keys map to
  `StudySpec`.

When interpreting variant contributions, define the metric, replicate
aggregation, and statistical procedure before comparing deltas against the
baseline. Tuning, validation, final testing, and ablation answer different
questions; keep their data partitions and provenance explicit.

## A bounded worked experiment

Follow [the tuning tutorial](../tutorials/tuning-experiment.md) for a verified standalone CLI wrapper, two recorded search trials and separate validation/test seeds. For model parameters as decision variables, use [the mixed SVC example](../tutorials/model-hyperparameters.md). For a controlled component removal using stable studies, use [the ablation lesson](../tutorials/controlled-ablation.md).
