---
description: Every change of VAMOS 2.0 that can stop a program written for VAMOS 1.x or change its results, and what to write instead.
---

# Migrating to VAMOS 2.0

**Development after 1.6.0:** VAMOS 2.0 removes the names and fields that the 1.x releases announced for
removal, changes some defaults and corrects defects that changed results. This page lists every change since
VAMOS 1.6.0 that can stop a program or change its results, and what to write instead.

Check these first, because they reach most people or are easy to miss:

- **Do not compare new runs with runs of 1.6.0 before reading [which results change](#which-results-change).** The
  default MOEA/D, every run of C-TAEA, the default runs on integer variables and the runs on permutations give other results.
- **`vamos` saves the final population of a run**, and no longer only its non-dominated solutions
  ([The command line](#the-command-line)).
- **VAMOS 1.x cannot open a run with one objective that VAMOS 2.0 saved**, because it holds its best solution too.
  Whoever reads those runs needs VAMOS 2.0.
- **Finish your unfinished studies with the VAMOS version that made them** before you upgrade
  ([Saved runs and studies](#saved-runs-and-studies)).
- **An algorithm plugin whose builder rejects unknown keys stops working with `optimize`** when the caller gives no
  configuration: the builder receives two more, `offspring_size` and `encoding` ([Algorithm plugins](#algorithm-plugins)).

[Stability and versioning](stability-and-versioning.md) says which names VAMOS 2.x keeps, and which algorithms are still
experimental.

## Which results change

With the operators and their probabilities written in the configuration, the same seed gives the run of VAMOS 1.6.0, unless
one of these lines applies.

| If you use | What changes | What to do |
| --- | --- | --- |
| MOEA/D with its default configuration | Aggregation: Tchebycheff instead of PBI | [Name the aggregation](#default-operators) |
| C-TAEA | Every run | [Nothing repeats the earlier runs](#c-taea) |
| PPS without a configuration, with `optimize` or in a study | The result holds the output of its paper, not the final population | [Ask for the population](#pps) |
| Default operators on integer variables | The mutation moves a variable by at least 1 | [Name the mutation](#default-operators) |
| `vamos` on integer or binary variables, without operators | It takes the operators of `optimize` | [Name the operators](#default-operators) |
| Permutations with default operators, `ox`, `aex` or `displacement` | The operators are corrected | [Nothing repeats the earlier runs](#corrected-operators) |
| An operator without `prob` | One rule for every algorithm | [Write `prob`](#operators-without-a-probability) |
| `sbx` on integers with another `eta` than the mutation, in MOEA/D, NSGA-III, SMS-EMOA or SPEA2 | SBX uses its own `eta` | [Write the mutation's `eta`](#corrected-operators) |
| The `ranking` or `sus` selection of NSGA-II or IBEA, or `boltzmann` with a `temperature` | The selections are corrected | [Nothing repeats the earlier runs](#corrected-operators) |
| An external archive with nine of the algorithms | It receives every evaluated solution | [External archives](#external-archives) |
| A hypervolume stop, or a run resumed from a checkpoint | When the run stops, and what it continues from | [Termination and checkpoints](#termination-and-checkpoints) |
| `bin_feat`, `bin_knapsack`, `bin_qubo`, `int_alloc`, `int_jobs`, `wfg1`, or C1-DTLZ3 with 10 to 12 objectives | The value of a solution | [Problems and reference fronts](#problems-and-reference-fronts) |
| Indicators on ZCAT13, ZCAT16 or Osyczka2 | The reference front | [Problems and reference fronts](#problems-and-reference-fronts) |
| A configuration file | Which value wins | [Configuration files](#configuration-files) |
| `vamos tune` with one objective | The scores: the best objective value, not the hypervolume | [Tuning](#tuning) |
| `vamos tune` or the tuning classes | The candidates, the spaces and the stored studies | [Tuning](#tuning) |
| The tables of `vamos bench`, decision scores or `reduce_objectives` | Corrected results | [Benchmark tables and analysis](#benchmark-tables-and-analysis) |

**The engine does not change a result.** `engine="numba"` compiles more operators than in VAMOS 1.6.0, for permutations and integers,
and its runs are those of NumPy, bit by bit. On some machines, such as Linux servers with AVX-512, those operators keep running
in NumPy, so the runs are the same and not faster.

## Configuration fields without effect

These fields never changed a run, and VAMOS 1.3.0 to 1.6.0 warned about them. Delete them: the runs stay the
same. A configuration class rejects them, and so do `from_dict()` and the algorithm blocks of a configuration
file, whose message names the reason.

| Removed | Why it had no effect |
| --- | --- |
| `NSGAIIConfig.replacement_size` | Each generation keeps the best `pop_size` solutions, however many that replaces. In the steady state it was always 1: use `steady_state()`. |
| `NSGAIIIConfig.pop_size_auto`, `NSGAIIIConfig.enforce_ref_dirs` | NSGA-III runs the largest reference-direction lattice that fits in `pop_size` and keeps at least one individual per direction. |
| `AGEMOEAConfig.track_genealogy`, `RVEAConfig.track_genealogy` | Neither algorithm records a genealogy. |
| `SPEA2Config.selection` | SPEA2 always mates with its own binary tournament on strength and density. |

`SPEA2Config` took `selection` in its fifth position, and `builder().build()` required it. A configuration that
VAMOS 1.x saved with `to_dict()` or `to_json()` may hold some of these keys; drop them before `from_dict()`.

## Hypervolume

- The result of an algorithm class has `hv_reached`, and no longer its alias `hv_converged`, which NSGA-III,
  SMS-EMOA, IBEA, PAES and PESA-II kept.
- `allow_ref_expand` had no effect, because the points outside the reference point never count. The termination
  criterion `("hv", {...})` rejects the key, and the internal functions `hypervolume()` and
  `hypervolume_contributions()` lose the argument. Delete it.

## Selecting solutions

`best("knee")`, `top_k(method="knee")` and `top_k_report(method="knee")` are errors. The name was an alias of
`balanced_sum`, not a knee point: write `balanced_sum` for the same solutions, or use
`vamos.ux.api.knee_point_scores` for the geometric knee of a two-objective front.

## Exceptions

`vamos.exceptions` loses the classes that VAMOS never raised. An `except` clause that names one of them never
ran; catch what VAMOS raises instead.

| Removed | What VAMOS raises |
| --- | --- |
| `InvalidEngineError` | `ValueError` for an unknown engine |
| `BackendNotAvailableError` | `ImportError` for an engine that is not installed |
| `InvalidOperatorError`, `MissingConfigError` | `ValueError` for an unknown operator or a missing field; `ConfigurationError`, which some checks raise, is one too |
| `ConvergenceError`, `ConstraintViolationError` | Nothing: a run that finds no feasible solution returns the least violated ones |
| `ResultsNotFoundError` | `RunArtifactError` or `StudyError` for a saved run or study that cannot be read |

**Ctrl+C during a run of NSGA-II** raises `KeyboardInterrupt`, as with the other algorithms, and the exception has the partial
result in its `result` attribute. `optimize` used to return that result, with `result.data["interrupted"]` as the only sign, so a
loop of runs took it for a finished one and went on. A program that relied on it has to catch the exception; the
[cookbook](../guide/cookbook.md) shows how.

## Values that are now rejected

VAMOS 1.6.0 accepted these values and ran something else, usually the default, without a warning. They now stop the program
before the run, almost always with a `ConfigurationError` or another `ValueError`. Correct the value; to keep the earlier run,
write the one that it used.

- **Misspelt options and names** in MOEA/D's aggregation and DE crossover, SMPSO's mutation, SMS-EMOA's reference point, the
  initializers, and the operators for binary, integer, permutation and mixed variables.
- **Unknown operators and unknown options of an operator, when the configuration is built.** `.crossover("sbx", prob=0.9, eta_c=15)`
  is an error in a builder, a constructor, `from_dict()` and a configuration file, and the message lists what `sbx` takes.
  VAMOS 1.6.0 built that configuration and stopped when the run started. Two programs that ran need a change:
    - A mixed problem whose crossover has an option that it does not take, which VAMOS 1.6.0 ignored. Delete the option, also
      from a configuration that `to_dict()` or `to_json()` saved.
    - A program that registers an operator after it builds the configuration that names it. Register it first; see
      [Operators of your program](#operators-of-your-program).
- **Parameters that an operator cannot use**, such as a negative scale, a `nan` or a probability outside [0, 1].
- **Parent selections that the algorithm does not run:** SMS-EMOA takes only `random` and `tournament`. NSGA-II and
  IBEA reject unknown names and options.
- **An algorithm that cannot run the variables of a problem**, such as GDE3 on ZDT5. `optimize` stopped with another
  error, and `vamos study create` made a study whose tasks failed.
- **Fronts, weights and reference points that are not finite** in the decision scores of `vamos.ux.api`.
- **`confidence` in `stopping.hv_convergence` with a `window` below 5**, which never stopped a run.
- **On the command line:** a number that is out of range, a file that cannot be read or written, and an output name that leads
  outside the output folder, such as `vamos tune --name ../a`. These end with a message and exit code 2; some ended with
  a traceback and exit code 1, and `vamos quickstart` replaced the value with its default.

`tell()` follows its documentation in every algorithm: MOEA/D, NSGA-III and PAES reject results of another shape, and NSGA-II
and MOEA/D raise `RuntimeError` without a pending `ask()`.

## Default operators

These defaults apply when a program names no operators. A configuration that names them, with their parameters, keeps its
results. The command line and `optimize` now share
[one table](../reference/algorithms.md#the-command-line-and-optimize).

- **MOEA/D** is MOEA/D-DE as jMetal configures it: its aggregation is Tchebycheff, and no longer PBI with `theta=5`, for
  every encoding. For the earlier search, keep that aggregation:
  `dataclasses.replace(MOEADConfig.default(...), aggregation=("pbi", {"theta": 5.0}))`, `--moead-aggregation pbi`, or
  `aggregation: {method: pbi, theta: 5.0}` in the `moead` block of a config file. `variant=None` is an error: leave the
  argument out. The default of the MOEA/D tuning spaces is `tchebycheff` too.
- **Integer variables:** the polynomial mutation of the default configurations moves a variable by at least 1, with
  its new option `min_step`. With few values, rounding left most mutated variables as they were. For the search of
  `optimize` in VAMOS 1.x, name the mutation without the option: `.mutation("polynomial", prob="1/n", eta=20.0)` in a
  builder, or `dataclasses.replace(NSGAIIConfig.default(...), mutation=("polynomial", {"prob": "1/n", "eta": 20.0}))`.
- **Permutations:** the crossover probability is 0.9, and no longer 1, in NSGA-II, IBEA, AGE-MOEA, RVEA, CCMO, C-TAEA and
  CMOEA-MS. `optimize` with NSGA-II swaps two positions in 1 solution of 10, as the command line and the other algorithms do,
  and no longer with probability `2/n`, which `.mutation("swap")` still has. The [corrected `ox`](#corrected-operators)
  changes every default run on permutations in any case.
- **The command line on integer and binary variables** takes the operators of `optimize`: SBX and the polynomial
  mutation for integers, and uniform crossover for binary variables. For the earlier search, name the operators in the
  config file:

  ```yaml
  defaults:
    nsgaii:
      crossover: {method: uniform, prob: 0.9}  # integers
      mutation: {method: reset, prob: "1/n"}
  ```

  For binary variables, write `crossover: {method: hux, prob: 0.9}`. An operator of a config file that names the
  default one keeps the default parameters it leaves out, so `mutation: polynomial` on integers has `min_step` 1.
  PAES and PESA-II already ran these operators: for integers, they need only
  `mutation: {method: polynomial, min_step: 0}`, and for binary variables nothing.
- An algorithm class of AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, PAES or RVEA built from a mapping without operators, such as
  `{"pop_size": 100}`, takes them from the same table. It ran those of the command line.

## Operators without a probability

An operator that a program names without `prob` had a probability that depended on the algorithm. Every algorithm now
follows the same rule. Write the probability of VAMOS 1.6.0 to keep the earlier run.

| Operator without `prob` | Algorithms that change | VAMOS 1.6.0 | VAMOS 2.0 |
| --- | --- | --- | --- |
| Crossover, on binary, integer, permutation and mixed variables | NSGA-II, IBEA, AGE-MOEA, RVEA, PESA-II, CCMO, C-TAEA, CMOEA-MS | 1.0 | 0.9 |
| Mutation, on real variables | AGE-MOEA, RVEA, CCMO, C-TAEA, CMOEA-MS, PESA-II, PAES, PPS, ToP | 0.1 | `1/n` |
| Mutation, on binary, integer, permutation and mixed variables | AGE-MOEA, RVEA, CCMO, C-TAEA, CMOEA-MS, PESA-II, PAES | 0: it never mutated | `1/n`; for permutations `2/n`, and 1 in PAES |

`prob=None` counts as no probability in NSGA-II, IBEA and SMPSO too, where it meant 1. `prob_factor` inside a mutation sets
`factor / n_var` in every algorithm; outside those three it failed or was ignored. The default configurations state their
probabilities, except that of the crossover for permutations in VAMOS 1.6.0, so this section changes nothing else in them.

## Corrected operators

These corrections have no option that restores the defect, except the one of SBX.

- **`ox`**, the default crossover for permutations, is the order crossover with two cuts as Larrañaga et al. (1999)
  describe it. It read the items of the second parent from its first position, which shifted them, and its
  segment never reached the last position. On the closed tours measured, nine of the twelve algorithms that cross over
  permutations find better fronts with their default operators. MOEA/D and PESA-II find worse ones: choose the `inversion`
  mutation for them ([measurements](../reference/algorithms.md#capability-matrix)).
- **`aex`** builds its second child from the second parent. The children of a pair were often twins.
- **`displacement`** always moves the segment to another place, the end of the permutation included. With eight items,
  19 % of its mutations changed nothing.
- **`sbx` on integer variables** uses its own `eta` in MOEA/D, NSGA-III, SMS-EMOA and SPEA2, and not the one of the polynomial
  mutation. If yours differ, write the mutation's `eta` in the crossover too for the earlier search.
- **The parent selections of NSGA-II and IBEA:** `ranking` prefers better solutions, `sus` mates solutions of the
  whole population, and `temperature` and `sp` take effect. `boltzmann` without options gives the earlier runs.
- **MOEA/D's `use_numba_variation`** applies only to its own run. It stayed on for the later runs of the process.

## C-TAEA

Every run of C-TAEA gives other results, with any configuration. It takes the ideal point as its paper does, and corrections
in the truncation of the convergence archive and in the choice of the second parent let it cross the infeasible band of
C1-DTLZ3. On most of the problems measured with three objectives the results are better. On problems with two
objectives and no constraints it converges more slowly: ZDT1 loses about 1 % of the hypervolume at 10,000 evaluations
and 0.1 % at 25,000. See [C-TAEA](../algorithms/ctaea.md).

## PPS

`optimize(algorithm="pps")` and a study without a configuration of PPS return the output of its paper: the
non-dominated solutions of the feasible set that PPS keeps apart from its population. They returned the final population,
dominated and infeasible solutions included. The search is the same, and the final population stays in
`result.data["population"]`. To have it as the result, write `result_mode: population` in the `pps` block of a
configuration file, or pass a configuration with that mode:

```python
from dataclasses import replace

from vamos.algorithms import PPSConfig

config = replace(PPSConfig.default(pop_size=100, n_var=30), result_mode="population")
```

The new result is not always better. For the same runs, its hypervolume was a little higher than that of the feasible
solutions of the population on MW3, MW7, MW11, LIR-CMOP2 and LIR-CMOP9, and lower on C2-DTLZ2.

## External archives

The external archive of MOEA/D, SPEA2, IBEA, AGE-MOEA, RVEA, CCMO, C-TAEA, ToP and CMOEA-MS receives every evaluated solution,
as that of the other algorithms did. It received only the solutions that entered the population, so it missed
non-dominated solutions and kept dominated ones. The final population does not change.

## Termination and checkpoints

- **`termination=("hv", ...)` and `--hv-threshold`** count only feasible solutions. With constraints, a run could stop
  with `hv_reached` and no feasible solution, so these runs can now be longer.
- **`stopping.hv_convergence`** starts to decide at the first hypervolume above 0. A run that starts far from
  `ref_point` stopped before it got there.
- **A run that a callback or `stopping.hv_convergence` ends early** is recorded with that reason and as `manual`. It was
  recorded as `max_evaluations` and `exact`, and `vamos reproduce` ran the whole budget to end in a mismatch; it now refuses the
  run.
- **MOEA/D resumed from a checkpoint** no longer writes in the checkpoint: a second resume from it gave other results. Its
  external archive and that of NSGA-II continue exactly as in the uninterrupted run.

## Problems and reference fronts

- **`bin_feat`, `bin_knapsack`, `bin_qubo`, `int_alloc`, `int_jobs` and `wfg1`:** the objectives change in the last bit, because
  the value of a solution no longer depends on the others evaluated with it. A run can end with other solutions for the same
  seed; its quality does not change.
- **C1-DTLZ3 with 10, 11 and 12 objectives** uses the published radius, 15. With 12.5 it was easier than Jain and
  Deb's problem, so its results cannot be compared with those of earlier versions.
- **The reference fronts** of ZCAT13, of ZCAT16 with 3, 4 and 6 objectives, and of Osyczka2 are corrected: they had
  dominated points, gaps or approximate points. Compute the indicators on these problems again; do not
  mix them with earlier ones.

## Configuration files

Compare the configuration that a run records with the one you expected: these files gave other runs.

- **An option of the command line wins over `problems.<name>`**, as documented. The block of the problem won, for the
  algorithm, the engine, the seed, the budget, the size and the operators.
- **The operator parameters under `defaults.<algorithm>`** all reach the run. Those without a command-line option were lost
  with NSGA-II, MOEA/D, SMS-EMOA, NSGA-III, AGE-MOEA and RVEA.
- **`population_size` under `problems.<name>`** sets the offspring of NSGA-II too. It kept the offspring of the
  population of `defaults`; write `offspring_population_size` for that.
- **A mutation probability under `problems.<name>`** wins over a `mutation_prob_factor` of `defaults`.
- **Two `<<` keys in the same section** are an error, as any other repeated key is. PyYAML 6.0.4 merged both and 6.0.5 keeps
  only the last one, so a new installation could run the file with other values. Write one key with a list, `<<: [*one, *other]`,
  and do not repeat a key in two anchors: which one wins depends on the version of PyYAML.
- **The file of `vamos bench --config`** cannot repeat a key. VAMOS 1.6.0 took the last value.

## The command line

- **A run saves its final population**, as `optimize` returns it, and no longer the non-dominated solutions alone. It
  affects AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, GDE3, IBEA, MOEA/D, RVEA, SMS-EMOA, SPEA2 and ToP. NSGA-II and NSGA-III already
  did. SMPSO, PAES and PESA-II save their archive, and PPS the output of its paper, as before. Take the non-dominated feasible solutions with
  `load_run(...).front()`, or write `result_mode: non_dominated` in the algorithm's block to save the earlier result. A run of
  SPEA2 with `--external-archive-size` saves the archive apart and needs that line to have it as its result.
- **The printed hypervolume** counts only the non-dominated feasible solutions of each run. NSGA-II's counted its whole
  population, infeasible solutions included. With many objectives it is MooCore's approximation, marked as such, or is left
  out, so that the command does not wait for hours after its runs.
- **One objective:** AGE-MOEA, C-TAEA, NSGA-III, RVEA and SMS-EMOA stop with an error, as with `optimize`. Use an
  algorithm for one objective, such as `de`, `cmaes` or `ga`, or one that takes any number, such as `nsgaii`.
- **One objective, the best solution:** a run saves the best solution that it evaluated, its `incumbent`, as `optimize`
  does. VAMOS 1.x cannot load the results of such a run.
- **An external archive with `ref_dirs` pruning:** the artifact records the seed of its reference directions, which VAMOS
  derives from the seed of the run. The archive is the same.
- **Permutations:** an algorithm of an installed plugin runs permutation problems, as with `optimize`. The command line
  rejected it.
- **SMPSO on mixed variables** runs. The command line gave it a mutation that it does not have, and it failed.

This block repeats what `vamos` saved in 1.6.0 with MOEA/D on real variables:

```yaml
defaults:
  moead:
    aggregation: {method: pbi, theta: 5.0}
    result_mode: non_dominated
```

## Tuning

- **One objective:** `vamos tune --n-obj 1` scores each run by its best feasible objective value with the sign changed, so more is
  still better. VAMOS 1.6.0 scored the hypervolume up to the reference point, 10 by default, and gave 0 to every run whose
  best objective was above it. The scores with several objectives are still hypervolumes.
    - Do not compare the new scores with earlier ones. `tuning_summary.json` has a new field, `score`, which says
      `best_objective` or `hypervolume`.
    - `--ref-point` is an error: delete it.
    - A run without a feasible solution scores `--failure-score`, which is -1e30 by default with one objective, and still 0
      with several.
- **Spaces:** the integer spaces gain `polynomial_mutation_min_step`, 0 or 1 (the default). `nsgaii_permutation` tunes
  `mutation_prob`, as the other permutation spaces do, and no longer `mutation_probability_factor`. `smpso_mixed` loses
  `perm_mutation` and `perm_mutation_prob`, which SMPSO cannot use. The default crossover probability of
  `nsgaii_permutation`, `ibea_permutation` and `agemoea_permutation` is 0.9.
- **Saved configurations:** `configuration_from_document` rejects a document of one of these spaces, or of a MOEA/D space, that
  VAMOS 1.x saved, because the document names the exact content of its space. Give its values to the new space with
  `configuration(space, values)`; for an integer space add `"polynomial_mutation_min_step": 0`, which builds the earlier
  mutation, and for `nsgaii_permutation` write `mutation_prob`, which is the old factor divided by the number of variables, in
  place of `mutation_probability_factor`. An assignment that a tuning class of VAMOS 1.x returned builds
  the mutation it built without changes.
- **The best configuration:** the validation and the statistical finisher of `vamos tune` take their candidates in
  the order of the search. A configuration that a race had eliminated could replace the survivors and be returned
  as `best_config`.
- **Races:** the first stage of `TwoPhaseTuner` treats a score that is not finite as a failed evaluation. With
  `use_elitist_restarts=True`, which `vamos tune` does not use, the new configurations come from the survivors, and
  `convergence_window=w` stops after `w` stages without improvement, not `w - 1`.
- **`--optuna-storage`:** VAMOS 2.0 does not resume the Optuna studies that 1.6.0 or earlier stored. Those could answer with the
  result of another problem, seed or budget. It starts a new study beside the stored one, which stays as it is. With one
  objective, it stops instead when the stored study has the `--optuna-study-name` that you give, because its trials are
  hypervolumes: give another name, or another `--optuna-storage`.

A search that samples one of the [corrected operators](#corrected-operators), such as the `ranking` or `sus` selections
of NSGA-II, scores those configurations differently.

## Benchmark tables and analysis

- **The tables of `lab/wilcoxon/`** in `vamos bench` take the direction of a difference from the rank-sum test, not from the
  medians, and show `?` for a problem without results. A missing mark moved the following ones to other problems.
- **The Friedman test** gives statistic 0 and p-value 1 when all the results tie. It gave `nan`.
- **`a12_magnitude(0.71)`** is `large`: the threshold belongs to that class.
- **`reduce_objectives`** with the `correlation` and `hybrid` methods goes on when two objectives of
  `keep_mandatory` are the most correlated ones. It stopped there and kept redundant objectives.
- **The hypervolume and the epsilon indicators of a run with one objective** no longer depend on the version of MooCore,
  which gave `nan`, wrong values or never returned.

## Algorithm plugins

`optimize` and the command line run an algorithm along one path, so the builder of a plugin receives the same mapping
from both when the caller gives no configuration: `pop_size`, `offspring_size`, `n_var`, `n_obj` and `encoding`.
`optimize` left out `offspring_size` and `encoding`. A builder that rejects unknown keys must accept these two.

A problem whose `encoding` is `mixed` stops with a `ConfigurationError` when its `mixed_spec` is missing or incomplete,
before the run starts. `optimize` stopped with the `ValueError` or the `KeyError` of an operator.

`available_algorithms()` and `available_problem_names()` now include algorithms and problems with one objective. A program that
runs every algorithm on every problem has to skip the pairs that do not fit; `optimize` and `vamos study plan` reject
them before the run.

## Operators of your program

A crossover or a mutation that a program [registers](../topics/plugin_guide.md#a-crossover-or-a-mutation-of-your-own) now runs. VAMOS 1.6.0
accepted its name in the configuration and refused it in the run, except for an operator that replaced a real-coded one of VAMOS
with `override=True`. The new optional argument `encodings` of `register` says which variables the operator is for. SMPSO, PPS, ToP
and CRO-SL do not take a name of your own for some of their operators.

A run with your operator can be saved, and opened and verified in any program. **`reproduce()` and studies refuse it**, because they
build only the operators of VAMOS. To repeat the run, register the operator and call `optimize()` with the same problem,
configuration and seed.

If your program replaces an operator of VAMOS with `override=True`:

- **`reproduce()` and studies refuse that one too.** In VAMOS 1.6.0 they built the operator of VAMOS where the program had not
  replaced it, and the worker processes of a study did so without a warning.
- **The program cannot replay a run, or start or continue a study, that names the original operator.** Register yours with another name.
- **A constructor with a parameter `prob`** receives the probability of the configuration, or 0.9 for a crossover and `1/n` for a
  mutation. VAMOS 1.6.0 passed only `prob_crossover` and `prob_mutation`, so `prob` kept its own default.
- **Replacing a name of the binary, integer or permutation operators**, such as `one_point`, takes effect. VAMOS 1.6.0 went on with its own.

## Saved runs and studies

Runs and studies saved by any 1.x release keep loading. `load_run`, `verify_run`, `load_study`,
`vamos results inspect`, `vamos results verify` and `vamos study inspect` read them as before. Repeating a run
exactly still needs the VAMOS version that made it.

**Finish a study with the version that made it.** VAMOS 2.0 refuses to resume a study that VAMOS 1.x started, because all the
runs of a study use one environment. If you have upgraded already, install the earlier version in another environment and
resume the study there.

**A study that was created and never started** depends on its algorithms. A study keeps the complete configuration of each
task, and those of NSGA-II, NSGA-III, AGE-MOEA and RVEA hold [fields that VAMOS 2.0 removed](#configuration-fields-without-effect).
`run` refuses a study with one of them before anything starts, and leaves it as it was. Create it again at another path, from
its configuration file or with `create_study(load_study("old_study").spec, output="new_study")`; if the specification names
one of those fields, delete it first. The new study takes the defaults of VAMOS 2.0. `vamos study inspect` does not say that
`run` will refuse the study, because it does not check the tasks.

With other algorithms the study runs, without a warning, because a study that never ran does not record the version that
created it, and `inspect` does not say so either. Its tasks keep the configuration that VAMOS 1.x recorded, such as PBI for
MOEA/D, and run with the code of VAMOS 2.0, corrections included. To have the results of VAMOS 1.x, run it with the version that created it.

In the other direction, do not count on VAMOS 1.x to read what VAMOS 2.0 saves. It cannot open a run with one objective,
from `vamos`, `save_result` or a study.
