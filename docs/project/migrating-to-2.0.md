---
description: Every change of VAMOS 2.0 that can stop a program written for VAMOS 1.x or change its results, and what to write instead.
---

# Migrating to VAMOS 2.0

**Development after 1.6.0:** VAMOS 2.0 removes the names and fields that the 1.x releases announced for
removal and changes some defaults. This page lists every change that can stop a VAMOS 1.x program or change
its results, and what to write instead.

Runs and studies saved by any 1.x release keep loading. `load_run`, `verify_run`, `load_study`,
`vamos results inspect`, `vamos results verify` and `vamos study inspect` read them as before. Repeating a run
exactly, or resuming a study, still needs the VAMOS version that made it.

Check these two first, because they reach what other people run:

- **VAMOS 1.x cannot open a run with one objective that the command line of VAMOS 2.0 saved.** Such a run holds its best
  solution too ([The command line](#the-command-line)). Whoever reads those runs needs VAMOS 2.0.
- **An algorithm plugin whose builder rejects unknown keys stops working with `optimize`** when the caller gives no
  configuration: the builder receives two more, `offspring_size` and `encoding` ([Algorithm plugins](#algorithm-plugins)).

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

## Default operators

These defaults apply when a program names no operators. A configuration that names them keeps its results. The
command line and `optimize` now share [one table](../reference/algorithms.md#the-command-line-and-optimize).

- **Integer variables:** the polynomial mutation of the default configurations moves a variable by at least 1, with
  its new option `min_step`. With few values, rounding left most mutated variables as they were. For the search of
  `optimize` in VAMOS 1.x, write the operators without the option: `.crossover("sbx", prob=0.9, eta=20.0)` and
  `.mutation("polynomial", prob="1/n", eta=20.0)`. The integer tuning spaces gain `polynomial_mutation_min_step`, 0 or 1
  (the default); an assignment saved by VAMOS 1.x builds the mutation it built.
- **Permutations with NSGA-II:** `optimize` swaps two positions in 1 solution of 10, as the command line and the other
  algorithms do, and no longer with probability `2/n`. For the earlier search, write `.mutation("swap")`. The tuning space
  `nsgaii_permutation` tunes `mutation_prob`, as the other permutation spaces do, and no longer
  `mutation_probability_factor`, which a saved assignment may still have.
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
- **MOEA/D** is MOEA/D-DE as jMetal configures it: its aggregation is Tchebycheff, and no longer PBI with `theta=5`, for
  every encoding. For the earlier search, keep that aggregation:
  `dataclasses.replace(MOEADConfig.default(...), aggregation=("pbi", {"theta": 5.0}))`, `--moead-aggregation pbi`, or
  `aggregation: {method: pbi, theta: 5.0}` in the `moead` block of a config file. `variant=None` is an error: leave the
  argument out. The default of the MOEA/D tuning spaces is `tchebycheff` too.
- An algorithm class of AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, PAES or RVEA built from a mapping without operators, such as
  `{"pop_size": 100}`, takes them from the same table. It ran those of the command line.

## The command line

- **A run saves its final population**, as `optimize` returns it, and no longer the non-dominated solutions alone. It
  affects AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, GDE3, IBEA, MOEA/D, PAES, PESA-II, PPS, RVEA, SMS-EMOA, SPEA2 and ToP;
  NSGA-II and NSGA-III already did, and SMPSO still saves its archive. Take the non-dominated feasible solutions with
  `load_run(...).front()`, or write `result_mode: non_dominated` in the algorithm's block. A run of SPEA2 with
  `--external-archive-size` saves the archive apart and needs that line to have it as its result.
- **The printed hypervolume** counts only the non-dominated feasible solutions of each run. NSGA-II's counted its whole
  population, infeasible solutions included.
- **One objective:** AGE-MOEA, C-TAEA, NSGA-III, RVEA and SMS-EMOA stop with an error, as with `optimize`. Use an
  algorithm for one objective, such as `de`, `cmaes` or `ga`, or one that takes any number, such as `nsgaii`.
- **One objective, the best solution:** a run saves the best solution that it evaluated, its `incumbent`, as `optimize`
  does. VAMOS 1.x cannot load the results of such a run.
- **An external archive with `ref_dirs` pruning:** the artifact records the seed of its reference directions, which VAMOS
  derives from the seed of the run. The archive is the same.
- **Permutations:** an algorithm of an installed plugin runs permutation problems, as with `optimize`. The command line
  rejected it.

## Algorithm plugins

`optimize` and the command line run an algorithm along one path, so the builder of a plugin receives the same mapping
from both when the caller gives no configuration: `pop_size`, `offspring_size`, `n_var`, `n_obj` and `encoding`.
`optimize` left out `offspring_size` and `encoding`. A builder that rejects unknown keys must accept these two.

A problem whose `encoding` is `mixed` stops with a `ConfigurationError` when its `mixed_spec` is missing or incomplete,
before the run starts. `optimize` stopped with the `ValueError` or the `KeyError` of an operator.
