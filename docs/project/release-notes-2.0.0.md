# VAMOS 2.0.0 release notes

**Draft: not released yet.** <!-- PENDING 2.0.0: replace this line with "Released <date>." -->

VAMOS 2.0.0 is a major release, the first that breaks compatibility since 1.0.0. It removes the names that the 1.x releases
announced for removal, gives the command line and `optimize` the same operators and results, makes MOEA/D-DE the default
MOEA/D, and corrects defects that changed the results of some runs. It adds **twelve algorithms for one objective**, the
stable module `vamos.statistics`, and studies split into parts that run apart. Eight algorithms and three modules that were
experimental or outside the compatibility check are now stable.

If you use VAMOS 1.x, read [Migrating to VAMOS 2.0](migrating-to-2.0.md) before you upgrade. It lists every change, who is
affected and how to repeat the earlier runs. The next two sections are its summary.

## Before you upgrade

- **Finish your unfinished studies with the version that made them.** VAMOS 2.0 loads them and refuses to resume them.
  It also refuses to start one that was only created when it cannot rebuild a task: [create it again](migrating-to-2.0.md#saved-runs-and-studies).
- **Delete the configuration fields without effect:** `replacement_size` of NSGA-II, `pop_size_auto` and `enforce_ref_dirs`
  of NSGA-III, `track_genealogy` of AGE-MOEA and RVEA, and `selection` of SPEA2. The runs stay the same.
- **Replace three names:** `hv_converged` by `hv_reached`, the selection method `knee` by `balanced_sum`, and the seven
  exceptions that VAMOS never raised by [the ones it raises](migrating-to-2.0.md#exceptions). Delete `allow_ref_expand`.
- **Catch `KeyboardInterrupt`** if a program used the partial result of an NSGA-II run that Ctrl+C stopped. The exception
  has the result in its `result` attribute.
- **Correct misspelt options.** Many options and names that VAMOS 1.6.0 replaced with the default, without a warning, now
  stop the program before the run, with a message.
- **Command line:** a run saves its final population. Add `result_mode: non_dominated` to an algorithm's block to save the
  non-dominated solutions alone, or take them with `load_run(...).front()`. AGE-MOEA, C-TAEA, NSGA-III, RVEA and SMS-EMOA refuse a
  problem with one objective.
- **Plugins:** the builder of an algorithm receives `offspring_size` and `encoding` too when the caller gives no
  configuration. One that rejects unknown keys has to accept them.
- **VAMOS 1.x cannot open a run with one objective that VAMOS 2.0 saved.** Whoever reads those runs needs VAMOS 2.0.

## Which results change

A run whose configuration names its operators with their probabilities gives the results of VAMOS 1.6.0 for the same seed, except
where a correction below applies.

- **The default MOEA/D** uses Tchebycheff aggregation, as MOEA/D-DE, and no longer PBI. In 24 cases measured with 15
  seeds, its hypervolume is better in 14, worse in 4 and not different in 6. PBI can still be the better choice with three
  objectives and a long run; `--moead-aggregation pbi` keeps it.
- **C-TAEA:** every run. It takes the ideal point as its paper does and crosses the infeasible band of C1-DTLZ3. With
  two objectives and no constraints it converges more slowly: about 1 % less hypervolume on ZDT1 at 10,000 evaluations, 0.1 %
  at 25,000.
- **PPS without a configuration,** with `optimize` or in a study, returns the output of its paper, and no longer the final
  population. The search is the same; `result_mode="population"` gives the earlier result.
- **Integer variables with default operators:** the polynomial mutation moves a variable by at least 1. In 61
  cases measured, the results are better in 23 and worse in none.
- **Permutations:** `ox`, the default crossover, is now the order crossover with two cuts that Larrañaga et al. (1999) describe,
  and `aex` and `displacement` are corrected. On the closed tours measured, nine of twelve algorithms find better fronts with
  their default operators. MOEA/D and PESA-II find worse ones; choose the `inversion` mutation for them.
- **Operators without `prob`:** one rule for every algorithm, 0.9 for a crossover and `1/n` for a mutation. Write `prob` to
  keep the earlier value.
- **The `ranking`, `sus` and `boltzmann` selections** of NSGA-II and IBEA, **the integer SBX** of MOEA/D, NSGA-III, SMS-EMOA and
  SPEA2, and **the external archive** of nine algorithms are corrected.
- **The command line on integer and binary variables** takes the default operators of `optimize`.
- **Configuration files:** the options of the command line win over the blocks of a problem, the operator parameters of
  `defaults` all reach the run, and the population of a problem sets its offspring.
- **Problems:** C1-DTLZ3 with 10 to 12 objectives has the published radius. The reference fronts of ZCAT13, ZCAT16 and
  Osyczka2 are corrected, so their indicators change.
- **Hypervolume stops** count only feasible solutions, and `stopping.hv_convergence` starts at the first hypervolume above 0.

## What is stable now

The [stability policy](stability-and-versioning.md) describes the 2.x series, and the test suite compares every change with it.

- **Eight more algorithms**, with their configuration classes: CCMO, C-TAEA, ToP, CMOEA-MS, PPS, PAES, GDE3 and PESA-II. The
  17 multi-objective algorithms of VAMOS are now stable.
- **`vamos.exceptions`, `vamos.indicators` and `vamos.parameter_spaces`** are in the compatibility check, and so is
  the new `vamos.statistics`.
- **`vamos.exceptions.DataError` and `InvalidResultsError`**. They are base classes: catching them catches
  `ResultSelectionError`, and VAMOS does not raise them directly.
- **`vamos.algorithms.moead_populations`**, the population sizes that MOEA/D's weights admit.
- **The constrained problem classes** of CTP, DAS-CMOP, DC-DTLZ and LIR-CMOP.
- **Still experimental, at least until VAMOS 2.1:** the twelve algorithms for one objective, the parts of a study, and the
  surfaces that the policy lists, such as Studio, tuning and `vamos bench`.

## Algorithms for one objective

`optimize`, the command line and studies run twelve algorithms for problems with one objective, with the feasibility rule
for constraints. Each page compares its runs with published results. VAMOS does not repeat those of CRO, whose paper does not give all
its operators, and repeats those of CRO-SL only in part.

| Algorithm | Variables | Name |
| --- | --- | --- |
| [Differential evolution](../algorithms/de.md) | Real | `de` |
| [SHADE](../algorithms/shade.md) and [L-SHADE](../algorithms/lshade.md), which learn the parameters of differential evolution | Real | `shade`, `lshade` |
| [CMA-ES](../algorithms/cmaes.md) with restarts | Real | `cmaes` |
| [Particle swarm](../algorithms/pso.md), the standard of 2007 | Real | `pso` |
| [Genetic algorithm](../algorithms/ga.md) | Every encoding | `ga` |
| [Coral reefs optimization](../algorithms/cro.md) (CRO) | Every encoding | `cro` |
| [CRO-SL](../algorithms/crosl.md), a reef with several operators at once and a local search | Real | `crosl` |
| [Iterated local search](../algorithms/ils.md), [variable neighbourhood search](../algorithms/vns.md), [simulated annealing](../algorithms/sa.md) and [tabu search](../algorithms/tabu.md) | Permutations and binary | `ils`, `vns`, `sa`, `tabu` |

- **The best solution of the run:** `result.incumbent` is the best of every evaluation, and `result.optimum_gap` its distance
  to a known optimum, which a problem declares with `KnownOptimum`.
- **More ways to stop:** `termination=("any", {...})` combines criteria, with the new `target` and `stagnation`.
- **Convergence trace:** `optimize(..., trace=True)` keeps every improvement, and `save_result` writes it to `trace.json`.
- **Problems:** 12 functions of real variables and five tours of TSPLIB, `TourLengthProblem` and `QuadraticAssignmentProblem` with
  six of Taillard's instances. `vamos.algorithms.objective_range` says how many objectives an algorithm takes.

- **Tuning:** `vamos tune` searches the parameters of the twelve, with a [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective)
  for each encoding, and scores a run by its best objective value. Studio does not take these algorithms, because it compares fronts.

[Optimize one objective](../guide/single-objective.md) explains them.

## Statistics

[`vamos.statistics`](../reference/api/statistics.md) is a new stable module with the statistics that VAMOS uses in its own
comparisons: the rank-sum, signed-rank and Friedman tests, Holm's and Benjamini-Hochberg's corrections, average ranks, the
Nemenyi critical difference, the A12 effect size and attainment surfaces. Studio, `vamos bench` and `vamos tune` now share this
implementation ([statistical methods](../reference/statistics.md)).

## Studies

- **In parts, experimental:** `vamos study split` makes a study in parts that run apart, such as the jobs of a
  Slurm array, and `vamos study merge` joins them. `split_study` and `merge_study` do the same from Python.
- **Any operator** of VAMOS can be in a contender of a study, and its runs can be reproduced. Only the default ones could.
- **`resume` and `retry`** run the tasks that can run when others cannot, and an error about a changed environment names what
  changed.
- **On Windows,** saving a run waits when an antivirus holds a new file for a moment, a path that is too long is named
  as such, and studies with `workers` no longer lose about 20 seconds per task in a VAMOS checkout.
- **A program that a task starts** no longer inherits the pipe of the worker, which could make an external simulator wait for good.

## Operators, algorithms and analysis

- `CTAEAConfig(normalize=True)` is for objectives whose ranges differ a lot. It is off by default.
- `min_step` in the polynomial mutation of integer variables sets the smallest change.
- A mutation without `prob`, or with `prob_factor`, works in every algorithm and encoding. On discrete problems, seven algorithms
  never mutated with it.
- The `repair` of a configuration can be a plain name in every algorithm.
- A crossover or a mutation that your program [registers](../topics/plugin_guide.md#a-crossover-or-a-mutation-of-your-own) runs, and
  `encodings` says for which variables it is. SMPSO, PPS, ToP and CRO-SL do not take one for some of their operators. Its runs can be
  saved, opened and verified in any program, but `reproduce()` and studies refuse them, also when it replaces one of VAMOS with
  `override=True` ([migration guide](migrating-to-2.0.md#operators-of-your-program)).
- The names of operators can have capital letters in every algorithm and in studies: `"SBX"` is `"sbx"`.
- `tell()` follows its documentation in every algorithm, and infinite objectives no longer end the process.
- The indicators of one objective no longer depend on the version of MooCore.
- The decision scores reject values that are not finite.

## Clearer errors, and a guide for AI assistants

- **A wrong operator or option** stops the program when the configuration is built. The error lists what is valid and suggests the
  closest name, also for the names of pymoo and jMetal: `eta_c` suggests `eta`, and `simulated_binary`, `sbx`.
- **A wrong argument of `optimize`**, such as `n_gen`, gets the name to use, and a builder method that VAMOS 2.0 removed, the reason.
- **[Write VAMOS code with an AI assistant](../guide/ai-assistants.md)** has rules, examples that run and the equivalents in pymoo and
  jMetal. [`llms.txt`](https://vamos-optimization.org/llms.txt) lists the pages that an assistant should read.

## Command line, tuning and Studio

- **Wrong inputs** end with a message and exit code 2 in every command; `--traceback` shows the details.
- **The hypervolume that `vamos` prints** counts only feasible non-dominated solutions, and the command no longer waits for
  a costly one after its runs.
- **`vamos --plot` and `vamos quickstart`** work with Matplotlib 3.9 or later, and `--live-viz` saves its last frame.
- **SMPSO** runs mixed problems from the command line, and plugin algorithms run permutations.
- **`vamos tune`** returns a configuration that survived the race, stops before the search when a budget is too small for
  any run, and starts a new Optuna study when the problem, the seeds or the budget change. Studies stored by 1.6.0 are not resumed.
- **`vamos tune --n-obj 1`** scores the best objective value, and no longer the hypervolume, so its scores cannot be compared with
  earlier ones ([migration guide](migrating-to-2.0.md#tuning)).
- **`vamos bench`** checks its metrics and dependencies before the runs, its LaTeX tables compile, and the marks of
  `lab/wilcoxon/` follow the rank-sum test.
- **Studio** offers CCMO, C-TAEA and CMOEA-MS for every encoding that they run, and advises the commands that a study allows.
- **Dask:** `eval_strategy="dask"` uses every worker of the cluster with every supported version.

## Speed

- VAMOS starts in about half the time, and saving several runs in one process takes about a fifth of the time from the second on.
- `engine="numba"` compiles the operators for permutations and integers in NSGA-II, IBEA, AGE-MOEA, RVEA, PAES, PESA-II, GA and
  CRO, with the same results: GA on a tour of 100 cities takes 6 microseconds per evaluation, and 14 with NumPy. The first run
  compiles, once. On some machines, such as Linux servers with AVX-512, these operators stay in NumPy.
- C-TAEA updates its diversity archive faster: 10,000 evaluations on Osyczka2 take 1.5 s instead of 21 s, with the same results.

## Security

The `studio` and `all` extras require Panel 1.9.6, 1.10.2, 1.11.2 or later. Earlier versions let a crafted link run a script
in Studio's page and, with Panel 1.9.4, let a request without the access token stop the server. If you stay on VAMOS 1.6.0 or
earlier, run `python -m pip install --upgrade panel`.

## Compatibility

- Runs and studies saved by any 1.x release keep loading, with the same schemas. Repeating a run exactly needs the version that
  made it.
- `configuration_from_document` rejects the documents that 1.x saved for the tuning spaces that changed; the
  [migration guide](migrating-to-2.0.md#tuning) says how to use their values.
- `environment.json` records the processor model as `cpu_model`.
- `available_algorithms()` and `available_problem_names()` include the algorithms and problems with one objective.

## Dependencies

The core dependencies do not change. The `studio` extra needs the Panel versions above.

## Known limitations

See [known limitations](known-limitations.md).
