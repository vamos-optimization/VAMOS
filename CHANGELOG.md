# Changelog

All notable public changes to VAMOS are documented here.

## [Unreleased]

## [2.0.0] - 2026-12-29

VAMOS 2.0.0 is a major release. It removes the names that 1.x announced for
removal, gives the command line and `optimize` the same operators and results,
makes MOEA/D-DE the default MOEA/D, corrects defects that changed the results
of some runs, and adds twelve algorithms for one objective, `vamos.statistics` and
studies split into parts. See the
[2.0.0 release notes](docs/project/release-notes-2.0.0.md) and
[Migrating to VAMOS 2.0](docs/project/migrating-to-2.0.md), which says how to
repeat the runs of 1.6.0.

### Removed

- `NSGAIIConfig.replacement_size`; `NSGAIIIConfig.pop_size_auto` and
  `enforce_ref_dirs`; `track_genealogy` of `AGEMOEAConfig` and `RVEAConfig`;
  `SPEA2Config.selection`. None had an effect. The result key `hv_converged`
  (use `hv_reached`), `allow_ref_expand`, and the selection method `knee` (use
  `balanced_sum`) (#464, #549).
- The exceptions that VAMOS never raised: `InvalidEngineError`,
  `BackendNotAvailableError`, `InvalidOperatorError`, `MissingConfigError`,
  `ConvergenceError`, `ConstraintViolationError` and `ResultsNotFoundError`
  (#549).

### Changed: programs that need a change

- A run that `vamos` saves holds its final population, as `optimize` returns
  it, and no longer the non-dominated solutions alone. `result_mode:
  non_dominated` in the algorithm's block saves those (#551).
- `vamos` refuses a problem with one objective for AGE-MOEA, C-TAEA, NSGA-III,
  RVEA and SMS-EMOA, as `optimize` does (#551).
- VAMOS 1.x cannot load a run with one objective, which saves its best solution
  (#538, #553).
- An algorithm plugin receives `offspring_size` and `encoding` from `optimize`
  too when the caller gives no configuration (#553).
- Ctrl+C during an NSGA-II run stops the study, benchmark, ablation, tuning,
  profile or series of runs that it belongs to. `optimize` raises
  `KeyboardInterrupt` with the partial result in its `result` attribute, and a
  second Ctrl+C stops at once (#511).
- `MOEADConfig.default(variant=None)` is an error (#552).
- Misspelt options and names are rejected, which ran the default without a
  warning: MOEA/D's aggregations and DE crossover, SMPSO's mutation,
  SMS-EMOA's reference point and parent selection, the initializers and the
  discrete and mixed operators. So are values that an operator cannot use, such
  as a negative scale or a `nan` (#452, #453).
- An unknown operator, or an unknown option of an operator, is an error when the
  configuration is built, not when the run starts. A program that registers its
  own operators does it before it builds the configuration that names them.
  Mixed crossovers no longer ignore an option that they do not take (#560).
- `optimize`, `vamos` and study planning reject an algorithm that cannot run
  the encoding or the number of objectives of a problem, and a mixed problem
  without a complete `mixed_spec`, before any run (#522, #540, #553).
- An operator of a program that replaces one of VAMOS (`override=True`) is
  recorded as the program's own: `reproduce()` and studies refuse it, and the workers of a study
  no longer use the original one in its place. It receives the probability of the
  configuration in `prob` too, and a replaced binary, integer or permutation
  operator takes effect (#576).
- Two merge keys `<<` in the same mapping of a YAML configuration file are an
  error. PyYAML 6.0.5 loses the values of the first one. `vamos bench --config`
  rejects a repeated key too, in YAML and in JSON (#574).
- The tuning space `nsgaii_permutation` tunes `mutation_prob`, and no longer
  `mutation_probability_factor` (#551); the integer spaces gain
  `polynomial_mutation_min_step` (#550); `smpso_mixed` loses `perm_mutation`
  and `perm_mutation_prob` (#508). `configuration_from_document` rejects the
  documents that 1.x saved for the spaces that changed.
- `vamos tune --optuna-storage` does not resume the studies that 1.6.0 or
  earlier stored (#501). With one objective it stops when it finds one with the
  same name, which it does not change (#573).
- `vamos tune` rejects `--ref-point` with one objective, and a number of
  objectives that the algorithm does not take (#573).

### Changed: runs that give other results

- The default MOEA/D is MOEA/D-DE with Tchebycheff aggregation instead of PBI
  (#552).
- C-TAEA takes the ideal point as its paper does and crosses the infeasible
  band of C1-DTLZ3. Every run changes. On problems with two objectives and no
  constraints it converges more slowly (#514, #548).
- On integer variables, the default polynomial mutation moves a variable by at
  least 1, with its new option `min_step` (#550).
- `ox`, the default crossover for permutations, is the order crossover with
  two cuts. It shifted the items of the second parent, and its segment never
  reached the last position. On the closed tours measured, nine of twelve
  algorithms with their default operators find better fronts than in 1.6.0, and
  MOEA/D and PESA-II worse ones: choose the `inversion` mutation for them
  (#485, #515, #536).
- `aex` builds its second child from the second parent (#434), and
  `displacement` always moves the segment, also to the end (#492).
- A crossover without `prob` has probability 0.9 in every algorithm and
  encoding (#457), and a mutation without `prob`, `1/n` (`2/n` for
  permutations). On real problems nine algorithms used 0.1 (#484), and on the
  others seven never mutated (#471).
- `optimize` and studies without a configuration of PPS return the output of its
  paper, as `vamos` did, and no longer the final population, which stays in
  `result.data["population"]`. `result_mode="population"` gives it as the result
  (#559).
- With integer variables, MOEA/D, NSGA-III, SMS-EMOA and SPEA2 run SBX with its
  own `eta`, not the mutation's (#453).
- The parent selections `ranking`, `boltzmann` and `sus` of NSGA-II and IBEA:
  `ranking` has selection pressure, `temperature` and `sp` take effect, and
  `sus` mates solutions of the whole population (#452).
- The external archive of MOEA/D, SPEA2, IBEA, AGE-MOEA, RVEA, CCMO, C-TAEA, ToP
  and CMOEA-MS receives every evaluated solution (#494).
- The command line and `optimize` share one table of default operators. The
  command line takes SBX and the polynomial mutation for integers and uniform
  crossover for binary variables; `optimize` with NSGA-II swaps with probability
  0.1 on permutations (#551).
- Configuration files: the options of the command line win over
  `problems.<name>` (#461), the operator parameters of `defaults` reach the run
  (#454), the population of a problem sets its offspring (#474), and a mutation
  probability of a problem wins over a factor of `defaults` (#483).
- With constraints, `termination=("hv", ...)` and `--hv-threshold` count
  feasible solutions only (#498). `stopping.hv_convergence` starts to decide at
  the first positive hypervolume (#458).
- C1-DTLZ3 uses the published radius, 15, with 10 to 12 objectives (#479). The
  reference fronts of ZCAT13 and ZCAT16 (#481) and of Osyczka2 (#482) are on
  the Pareto front, so indicators on these problems change.
- With one objective, `vamos tune` scores the best feasible objective value, and
  no longer the hypervolume, which was 0 above the reference point. A run without
  a feasible solution scores `--failure-score`, -1e30 by default with one
  objective. `tuning_summary.json` names the score in `score` (#573).
- The value of a solution of `bin_feat`, `bin_knapsack`, `bin_qubo`,
  `int_alloc`, `int_jobs` and `wfg1` no longer depends on the solutions
  evaluated with it. It changes in the last bit (#520).

### Changed: stability

- Stable: the algorithms CCMO, C-TAEA, ToP, CMOEA-MS, PPS, PAES, GDE3 and
  PESA-II with their configuration classes; `vamos.exceptions.DataError` and
  `InvalidResultsError`, base classes that catch `ResultSelectionError` and that
  VAMOS does not raise directly; `vamos.algorithms.moead_populations`; and the
  problem classes of CTP, DAS-CMOP, DC-DTLZ and LIR-CMOP. The compatibility
  check of 2.x includes `vamos.exceptions`, `vamos.indicators`,
  `vamos.parameter_spaces` and `vamos.statistics`.
- Experimental at least until 2.1: the twelve algorithms for one objective.

### Added

- Twelve algorithms for one objective, with their configuration classes: `de` and
  `ils` (#540), `shade` and `lshade` (#541), `sa` (#542), `vns` (#543), `tabu`
  (#544), `cmaes` (#545), `pso` (#546), `ga` (#547), `cro` (#557) and
  `crosl` (#570).
- Parameter spaces for the twelve algorithms for one objective, 24 in all, which
  `vamos tune` and `config_from_values` take (#573).
- Problems with one objective and a known optimum: 12 functions, five tours of
  TSPLIB and `TourLengthProblem` (#540); `QuadraticAssignmentProblem` and
  `qap_tai12a` to `qap_tai30a` (#544).
- Runs with one objective record their best solution, `result.incumbent`, and
  its distance to a known optimum, `result.optimum_gap`.
  `termination=("any", {...})` combines criteria, with the new `target` and
  `stagnation`. `trace=True` keeps the convergence trace, which `save_result`
  writes to `trace.json`. `KnownOptimum` and `objective_range` (#538).
- `vamos.statistics`, a stable module with the rank tests, the corrections for
  several tests, the average ranks, the Nemenyi critical difference, A12 and
  the attainment surfaces (#435, #554).
- Experimental: `vamos study split` and `vamos study merge`, with `split_study`
  and `merge_study`, make a study in parts that run apart and join them (#555).
- `normalize` in `CTAEAConfig`, off by default, for objectives whose ranges
  differ a lot (#548).
- `TwoPhaseScenario.phase2_first_test` sets the blocks before the first
  statistical test of the race (#488).
- `environment.json` records the processor model as `cpu_model` (#537).
- A guide to write VAMOS code with an AI assistant, and `llms.txt`, the list of
  pages that an assistant should read (#569).

### Fixed

#### Algorithms, operators and indicators

- A MOEA/D run resumed from a checkpoint no longer overwrites the checkpoint
  (#455), and the external archives of MOEA/D and NSGA-II continue exactly
  (#456).
- MOEA/D's `use_numba_variation` applies only to its own run (#434).
- `tell` follows the documented protocol in every algorithm (#469). Infinite
  objectives given through it no longer end the process (#480).
- `prob_factor` inside a mutation works in every algorithm (#471), and the
  `repair` of a configuration can be a plain name (#463).
- MOEA/D and SPEA2 evaluate their initial population in the evaluation backend
  of the run (#538). `eval_strategy="dask"` sends a chunk to every worker (#473).
- The indicators of runs with one objective do not depend on the version of
  MooCore (#537).
- The decision scores of `vamos.ux.api` reject values that are not finite
  (#493), and `reduce_objectives` goes on when two objectives of
  `keep_mandatory` are the most correlated ones (#489).
- A crossover or a mutation that a program registers runs, except for some
  operators of SMPSO, PPS, ToP and CRO-SL. The configuration accepted its name and
  the run refused it. The new argument `encodings` of `register` says which
  encodings it is for. Its runs can be saved, opened and verified in any program,
  but `reproduce()` and studies refuse them (#576).
- The names of the crossover, the mutation and the repair can be written in
  capitals in every algorithm and in studies. Nine algorithms failed in the run,
  and no study accepted them (#577).
- The error for an unknown operator or option lists what is valid and suggests the
  closest name, also for the names of pymoo and jMetal. `optimize` suggests the
  right name for an unknown argument, and the builders explain the methods that
  2.0 removed. Errors that point to the documentation give a web address (#560).
- The Friedman test gives statistic 0 and p-value 1 when every result ties,
  instead of NaN (#435).

#### Runs and studies

- Runs with any operator of VAMOS can be reproduced and be contenders of a
  study (#475).
- A run that a callback or `stopping.hv_convergence` ends early is recorded
  with that reason and as `manual` (#459). Whole-float budgets such as `1e4`
  are recorded as integers (#509).
- `Study.run()` and `vamos study run` refuse a study that another version of
  VAMOS created when one of its tasks cannot be rebuilt, before anything runs,
  and say what to do. The task failed when its turn came, and no retry could
  finish it (#558).
- `resume()` and `retry()` run the tasks that can run when others cannot
  (#503), and name what changed when the environment did (#516).
- On Windows: studies with `workers` do not lose about 20 seconds per task in a
  checkout, and the programs that a task starts do not inherit the pipe of the
  worker (#450); saving waits when another process holds a new file (#436,
  #500); a path that is too long is named as such (#535); and study coordination
  refuses a junction under `coordination/` (#436).
- A study worker that loses its lease says that its outcome is not committed
  (#436).

#### Command line

- Wrong inputs end with a message and exit code 2 in every command (#524).
  `vamos tune`, `quickstart`, `profile` and `create-problem` stop before a run
  that cannot work (#496, #521, #525), and output names cannot lead outside the
  output folder (#532).
- `--nsgaii-repair` no longer offers `none`, whose run always failed, and the
  error for `repair: none` says that the repair cannot be turned off. Only SMPSO
  runs without one (#575).
- The printed hypervolume counts only feasible non-dominated solutions (#551),
  and `vamos` does not wait for a costly one after the runs (#512).
- `--plot` and `vamos quickstart` work with Matplotlib 3.9 or later (#462).
  `--live-viz` saves the last frame of each run (#477).
- SMPSO runs mixed problems (#478), and plugin algorithms run permutations
  (#553). NSGA-III's record names its reference lattice (#434).
- `vamos` warns when a run does not use the external archive that was asked for
  (#476, #506). `stopping.hv_convergence` rejects `confidence` with a `window`
  below 5 (#465).
- `vamos summarize` shows the speed of study runs (#490) and prints `[]` as JSON
  without runs. `vamos study run` and `inspect` advise the right command (#523,
  #528).

#### Tuning

- The validation and the finisher of `vamos tune` take their candidates in the
  order of the search. An eliminated configuration could be returned as
  `best_config` (#460).
- The screening of `TwoPhaseTuner` treats a score that is not finite as a
  failed evaluation (#470). Races with elitist restarts sample from the
  survivors and vary the Boolean parameters, and `convergence_window=w` stops
  after `w` stages (#487, #491, #517).
- A parallel race whose runs all fail reports the cause, not a `NameError` (#573).
- Multi-fidelity racing says which levels ran (#519), and `ModelBasedTuner`
  names the package that an Optuna sampler needs (#527).

#### Benchmark and Studio

- The tables of `lab/wilcoxon/` take the direction from the rank-sum test
  (#486) and mark the problems without results (#497). The LaTeX tables compile
  (#467).
- `vamos bench` checks its metrics and dependencies before the runs (#513), and
  `--smoke` works with every algorithm (#526).
- Studio offers CCMO, C-TAEA and CMOEA-MS for every encoding that they run
  (#505), advises the commands that a study allows (#504), and corrects its
  warning about significance (#502).

### Performance

- VAMOS starts in about half the time, and saving several runs in one process
  takes about a fifth of the time from the second on (#451).
- C-TAEA updates its diversity archive faster, with the same results (#518).
- `engine="numba"` compiles DE, SHADE, L-SHADE, PSO and the permutation and
  integer operators of NSGA-II, IBEA, AGE-MOEA, RVEA, PAES, PESA-II, GA and CRO.
  Mixed crossover, edge recombination and alternating edges are faster with
  every engine. The results do not change (#572).

### Documentation

- The problem reference says that VAMOS's RWA1, RWA5, RWA6, RWA9 and RWA10
  differ from the code of the suite's authors, so their fronts cannot be
  compared with VAMOS's results (#499).
- The tuning guide says how the validation champions are chosen (#507) and that
  the largest of `--fidelity-levels` is the full budget (#533).
- Every notebook runs again, and CI executes all of them (#531).

### Security

- The `studio` and `all` extras require Panel 1.9.6, 1.10.2, 1.11.2 or later.
  Earlier versions let a crafted link run a script in Studio's page and, with
  Panel 1.9.4, let a request without the access token stop the server. With
  VAMOS 1.6.0 or earlier, run `python -m pip install --upgrade panel` (#529).

## [1.6.0] - 2026-12-01

VAMOS 1.6.0 is a minor release. It makes stable the quality indicators,
reference fronts, archive subset selection, vector files, live callbacks and
parameter-space grammars that tools built on VAMOS use; gives durable studies
settings per problem, named contenders, quality indicators of each run and,
as experimental features, worker processes and cancellation from another
process; and runs the Riesz s-energy vectors for every MOEA/D, PPS and RVEA
population that no lattice has. This changes the results of those runs and
MOEA/D's default population from four objectives. See the
[1.6.0 release notes](docs/project/release-notes-1.6.0.md).

### Added

- Stable surfaces for tools built on VAMOS, such as VAMOS-Studio (see
  "Indicators, vectors, live callbacks and parameter spaces" in the stability
  policy) (#417):
  - `vamos.indicators`, a new stable facade for the quality indicators:
    `get_indicator`, `available_indicators()` (new),
    `canonical_indicator_name`, `REFERENCE_POINT_INDICATORS`,
    `REFERENCE_FRONT_INDICATORS`, `HV_APPROX_METHODS`, `has_moocore`,
    `QualityIndicator`, `IndicatorResult` and the classes `HVIndicator`,
    `HVContributionsIndicator`, `HVApproxIndicator`, `WHVRectIndicator`,
    `IGDIndicator`, `IGDPlusIndicator`, `EpsilonAdditiveIndicator`,
    `EpsilonMultiplicativeIndicator` and `AvgHausdorffIndicator`.
    `vamos.ux.api` keeps exporting the same objects.
  - `vamos.problems.reference_front(name, n_obj=None, *, source="vamos")`,
    which returns a problem's reference front as a `ReferenceFront`
    (`points`, `source`, `file`) or `None`, and `REFERENCE_FRONT_SOURCES`.
  - `vamos.algorithms.select_subset(F, k, method, *, rng_seed=None, seed=None)`
    and `SUBSET_SELECTION_METHODS`, which select exactly the subset that an
    external archive's `final_selection` reports.
  - `vamos.algorithms.read_vector_file(path, n_obj)` and
    `packaged_vector_files(n_obj)`, which read and check a weight or reference
    vector file, and list the packaged ones by size.
  - `vamos.algorithms.config_from_values(space, values, *, n_obj=None, pop_size=None)`,
    which builds the algorithm configuration of a parameter space's values,
    given with the space's own parameter names and validated against it.
  - `vamos.LiveVisualization`, the interface of `optimize(..., live_viz=...)`,
    and `vamos.StoppableLiveVisualization`, which adds the optional
    `should_stop()`; the stable payload is `stats["evals"]` and, with
    `live_callback_mode="population_archive"`, `stats["archive"]`.
  - `vamos.parameter_spaces`, a new stable facade for the parameter-space
    grammars: `ParameterSpace`, `Parameter`, `ParameterConfiguration`,
    `SpaceIdentity`, `ParameterSpaceError`, `builtin_parameter_space`,
    `builtin_parameter_space_names`, `configuration`,
    `default_configuration`, `configuration_from_command_line`,
    `configuration_from_document` and `load_parameter_space`. The model and
    the schemas `vamos.parameter-space` 1.0.0 and
    `vamos.parameter-configuration` 1.0.0 are stable; the contents of the
    built-in spaces are not.
  - API reference pages: Live callbacks, Quality indicators, Reference fronts,
    Archive subsets and vector files, and Parameter-space grammars.
- Studies: settings per problem (#416). An entry of `StudySpec.problems` can
  be an object with the problem's own `n_var`, `n_obj`, `problem_kwargs` and
  a `label`, such as `{"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5obj"}`,
  so one study holds ZDT1 and a three-objective DTLZ2, or DTLZ2 with three
  and five objectives. The study-wide values apply to entries that do not set
  their own. Summary rows name each entry with `problem_label`; labels are
  unique and never change a task or plan ID. A study of problem names plans
  to the same plan and task IDs as in 1.5.3.
- Studies: named contenders (#418, #424). `StudySpec.algorithms` can be a
  mapping from a contender's name to `{"algorithm": ..., "config": {...}}`
  (the fields `algorithm_configs` takes) or
  `{"algorithm": ..., "space": ..., "values": {...}}` (a configuration of a
  built-in parameter space, turned into the algorithm's configuration when
  the study is planned), so one study compares several configurations of one
  algorithm, such as NSGA-II with SBX and with differential evolution, or a
  tuned configuration with the default. Each task's resolved spec records the
  configuration it runs, so replay does not depend on the parameter space.
  Summary rows name each task's `contender`, and Studio, its comparison and
  its SAES export show each contender's name as given. `"auto"`, which names
  automatic selection in the list form, is not a contender name
  (`CONTENDER_NAME_COLLISION`).
- Studies: quality indicators of each successful run (#420).
  `StudySpec(indicators=["hv", "igd_plus"], reference_front="vamos")`
  computes `hv`, `igd`, `igd_plus`, `epsilon_additive`,
  `epsilon_multiplicative` or `avg_hausdorff` when each run succeeds, against
  the packaged `"vamos"` or `"jmetal"` reference front, and records them with
  the study; `summarize()` reports them in each row's `metrics` and
  `indicators`. The plan records the policy: the run's non-dominated feasible
  solutions, the reference front's file and SHA-256, and a hypervolume
  reference point at the reference front's nadir plus 10% of its range,
  without normalization. A problem without a packaged front gets a stated
  reason instead of a value, and a run without solutions a hypervolume of 0.
- `vamos study plan` and `vamos study create` read problem entries,
  contenders, `indicators` and `reference_front` from the JSON config
  (#416, #418, #420).
- Studies: experimental worker processes (#421).
  `Study.run/resume/retry(workers=N)` and
  `vamos study run/resume/retry --workers N` run up to N tasks at a time, with
  the results, indicators and summary rows of a sequential run.
- Studies: experimental cancellation from another process (#421).
  `Study.cancel()` on a study that another process runs records a durable
  request that it honors, and `vamos study cancel STUDY_DIR` does the same
  from the command line.

### Changed

- Weight and reference vectors: the Riesz s-energy set of seed 0
  (`method="riesz_energy"`) is the vectors of every population from the
  number of objectives to 5000 that no Das-Dennis lattice has, for MOEA/D and
  PPS without weight options and for RVEA's default configuration (#419).
  MOEA/D and PPS ran jMetal's packaged file of that size where VAMOS shipped
  one (`W3D_100.dat`, `W8D_156.dat`, ...) and failed otherwise; RVEA raised
  `ReferenceDirectionPopulationError`. The packaged files run only when
  `path=` names them, and the command line builds MOEA/D's weights as
  `optimize` does instead of reading their directory. The resolved
  configuration records `method="riesz_energy"` and `seed=0`, and
  `algorithm.resolution` the set's digest, so replay never chooses the
  vectors again; a run or study task of VAMOS 1.5.3 that recorded a
  `packaged_file` is refused with `ResolvedSpecMismatchError` instead of
  being replayed with other vectors. Two objectives, lattice sizes, NSGA-III,
  C-TAEA and explicit `path`, `divisions`, `inner_divisions` and `method` are
  unchanged.
- MOEA/D: without `pop_size`, 100 individuals with the Riesz s-energy set
  from four objectives up, instead of the lattice of 6 divisions (84 to 5005
  individuals with 4 to 10 objectives), so
  `optimize("dtlz2", algorithm="moead", n_obj=10, max_evaluations=1000)` runs
  (#419). PPS's default keeps the paper's 300 subproblems with any number of
  objectives. `moead_populations` lists every population from `n_obj` to
  5000, `vamos tune` runs a sampled MOEA/D, PPS or RVEA population as it is
  (RVEA with the lattice of that size or else the Riesz s-energy set, and its
  `effective` population is now recorded), and Studio lets MOEA/D, PPS and
  RVEA take its population.
- An explicit vector choice always takes the place of the Riesz s-energy set:
  a study's RVEA `n_partitions` that does not fit the population fails
  planning with `REFERENCE_DIRECTION_POPULATION_MISMATCH`, and a weight source
  with a `seed` but no `method` raises `ConfigurationError` (#419).
- Studies: a study refuses a second owner (#421). `run`, `resume` or `retry`
  while another process runs the study raise `StudyLockedError` (CLI exit
  code 5) before any change, instead of possibly running a task twice and
  stopping with `EVENT_APPEND_COLLISION`. A killed or stalled process's
  running task is recovered by lease, and the journal records each takeover
  as a `lease_reclaimed` event. Loading a study while another process
  commits to it retries a read that overlapped a write.
- `vamos.ux.visualization.live_viz` re-exports the engine's
  `LiveVisualization` and `NoOpLiveVisualization` instead of defining its own
  copies (#417).
- Rule G7 (`check_default_configuration`) builds the configuration of a
  space's defaults with `config_from_values`; the configuration it builds is
  unchanged (#417).

### Fixed

- Studio Panel: the Compare page's SAES export is the single CSV that SAES 2
  reads (`algorithm, instance, metric, run_id, value, maximize`), replacing
  SAES 1's results and metrics files, whose `Problem` column SAES 1 did not
  read (#414). `run_id` is the run's seed, so runs pair up by seed even when
  one failed. Runs without a feasible solution keep their HV row and have no
  IGD+ row (+inf), since SAES requires finite values.
- Weight and reference vectors: reading a vector file that repeats vectors
  gives a `RuntimeWarning` with the counts, such as "repeats 8 of its 156
  vectors, 148 distinct"; a row repeats an earlier one when every component
  is within `1e-5` of it, the reader's rounding tolerance (#415). jMetal's
  `W8D_156.dat` and `W10D_275.dat`, which VAMOS ships, are the union of the
  boundary lattices of 3 and 2 divisions and repeat their axes; MOEA/D, PPS,
  NSGA-III, RVEA and C-TAEA ran them silently. The file is still read as it
  is. The algorithms reference lists which packaged files are lattices and
  which are not.
- Reference fronts: on Windows and macOS, the path of a packaged reference
  front named the file in the casing it was asked for (`zdt1.csv`) rather
  than its packaged name (`ZDT1.csv`), so the file recorded for the same front
  differed from Linux. `vamos.problems.reference_front(...).file`, a study
  plan's indicator policy and the front path of the hypervolume termination
  now name the packaged file on every platform (#420).

## [1.5.3] - 2026-11-30

VAMOS 1.5.3 is a patch release. It adds four algorithms (PPS, PAES, GDE3 and
PESA-II), nine constraint-handling techniques, C-TAEA's explicit weight
vectors, Riesz s-energy reference and weight vectors, the 102 HPA problems,
and the Foundations lessons on tuning, benchmarks and operators. MODAct
problems evaluate 3–4 times faster, with the same values bit for bit. No default
changes; seeded tuning runs of the constrained spaces of NSGA-II, NSGA-III,
SMS-EMOA and AGE-MOEA draw different trials, as those spaces now offer the new
techniques. See the [1.5.3 release notes](docs/project/release-notes-1.5.3.md).

### Added

- Algorithms: PPS, the push and pull search in MOEA/D for constrained problems
  (Fan et al., Swarm and Evolutionary Computation 44:665–679, 2019), ported
  from the paper (#397).
  - `algorithm="pps"` and `PPSConfig`, whose default is the paper's
    configuration. The result is the non-dominated part of the paper's
    feasible output set, and `result.data` holds the set, the stage, the
    switch generation and the epsilon level.
  - The `pps` tuning space, with the paper's settings as defaults.
  - Its IGD on LIR-CMOP1–14 is compared with the paper's Table 1 in the
    algorithm's page.
- Algorithms: PAES, the Pareto Archived Evolution Strategy (Knowles and Corne,
  CEC'99 and *Evolutionary Computation* 2000), for every encoding (#407).
  - `algorithm="paes"` and `PAESConfig`.
  - Its tuning spaces `paes`, `paes_binary`, `paes_integer`,
    `paes_permutation` and `paes_mixed`, offered in `vamos tune` and Studio.
  - Compared with jMetal's and Platypus's PAES on ZDT1–4, ZDT6, DTLZ1 and
    DTLZ2 in the algorithm's page.
- Algorithms: GDE3, the third version of Generalized Differential Evolution
  (Kukkonen and Lampinen, CEC 2005), for real variables (#408).
  - `algorithm="gde3"` and `GDE3Config`: DE/rand/1/bin, constraint-domination
    and a crowding-distance pruning.
  - Its tuning space `gde3`, offered in `vamos tune` and Studio.
  - Compared with jMetal's and Platypus's GDE3 on ZDT1–4, ZDT6, DTLZ1, DTLZ2,
    CF2 and CF6 in the algorithm's page.
- Algorithms: PESA-II, region-based selection in PESA (Corne, Jerram, Knowles
  and Oates, GECCO 2001; Corne, Knowles and Oates, PPSN VI 2000), for every
  encoding (#409).
  - `algorithm="pesa2"` and `PESA2Config`, with the papers' archive of 100,
    internal population of 10, 32 × 32 grid and crossover rate 0.7.
  - Its tuning spaces `pesa2`, `pesa2_binary`, `pesa2_integer`,
    `pesa2_permutation` and `pesa2_mixed`, offered in `vamos tune` and Studio.
  - Compared with jMetal's and Platypus's PESA-II on ZDT1–4, ZDT6, DTLZ1 and
    DTLZ2 in the algorithm's page.
- Variation: `VariationPipeline(cross_method=None)` builds a pipeline that only
  mutates (#407).
- Kernel backends: `KernelBackend.paes_kernels()` and
  `KernelBackend.pesa2_kernels()`, optional hooks that the Numba backend
  implements. With `engine="numba"`, PAES compiles its default mutation, its
  comparisons and its grid, about three times faster, and PESA-II its archive
  comparisons and its grid, with the same runs (#407, #409).
- Reference and weight vectors: `method="riesz_energy"` with `seed` generates
  the Riesz s-energy set of Blank et al. (2021), one vector per individual,
  for any number of objectives from 2 and any population from the number of
  objectives to 5000 individuals (`vamos.engine.reference_directions.riesz_energy`);
  study planning rejects another problem or population. It is accepted in
  MOEA/D's and PPS's `weight_vectors`, NSGA-III's `reference_directions` and
  RVEA's `reference_vectors`. Runs record
  `{"source": "riesz_energy", "seed", "vectors", "sha256"}` in
  `algorithm.resolution`. No default changes (#403).
- Algorithms: C-TAEA's `weight_vectors` (`CTAEAConfig.weight_vectors`, builder
  `weight_vectors(path=, divisions=, inner_divisions=)`) gives its weight
  vectors from a file, a directory of jMetal's `W{n_obj}D_{pop_size}.dat`
  files or a lattice, one per individual, so C-TAEA runs exactly `pop_size`
  individuals (100 with `W3D_100.dat` and three objectives instead of 91).
  Components are raised to C-TAEA's floor of 1e-6. Runs, studies and the
  command line bind a file to its digest and record it in
  `algorithm.resolution.weight_vectors`, and their budget checks count
  `pop_size` initial evaluations. Without the option the vectors, results,
  resolved specs and study task ids are unchanged (#404).
- Constraint handling: `static_penalty` (`coefficient`), `dynamic_penalty`
  (`constant`, `alpha`, `beta`; Joines and Houck's non-stationary penalty,
  whose generation, from 1, counts the evaluations in populations; defaults of
  the paper's P(2, 2)) and `violation_objective` (the overall violation as one
  more objective), three techniques that jMetal and Evolver do not have (#376).
  - NSGA-II, NSGA-III, SMS-EMOA and AGE-MOEA take them through
    `constraint_handling`.
  - RVEA, SMPSO and MOEA/D do not take them.
  - `to_evolver` refuses them.
- Constraint handling: two more techniques that jMetal and Evolver do not have
  (#377).
  - `two_rankings`, Ma, Wang and Song's ToR (2021), for NSGA-II. It ranks the
    population into one solution per front by `alpha R^c + (1 - alpha) R^p`,
    so NSGA-II keeps the best by that fitness. NSGA-III, SMS-EMOA and AGE-MOEA
    reject it, since its order would replace their own diversity mechanisms.
  - `shift_penalty` (`constant`), Ma and Wang's ShiP (2023), for NSGA-II,
    NSGA-III, SMS-EMOA and AGE-MOEA. It shifts infeasible objectives towards
    their local feasible nadir and adds their violation.
  - RVEA, SMPSO and MOEA/D take neither, and `to_evolver` refuses both.
- Constraint handling: `infeasibility_driven` (`proportion`), Ray, Singh,
  Isaacs and Smith's IDEA (2009), and `adaptive_tradeoff`, Wang, Cai, Zhou and
  Zeng's ATM (2008) in Li, Wang, Yang and Cai's version for several objectives
  (2016), two more techniques that jMetal and Evolver do not have, for NSGA-II
  only (#379).
  - IDEA ranks the best `proportion` of infeasible solutions above the
    feasible ones.
  - ATM's ranking depends on the feasible proportion of the population.
  - NSGA-III, SMS-EMOA and AGE-MOEA reject them, as do RVEA and SMPSO, and
    `to_evolver` refuses them.
- Constraint handling: a technique may order the population totally
  (`total_order`), in which case NSGA-II skips the crowding distance with
  bit-identical results. NSGA-II also gives a technique the survivors of each
  replacement (`survived`), which its checkpoints keep (#379).
- Constraint handling: `violation_objective` takes Dam and Truong's options
  (2024). Without them, the technique ranks as before (#385).
  - `violation_norm`: `l1`, `l2_squared` or `linf`;
  - `ratio_objective`: the ratio of violated constraints as one more
    objective, with equal weights or, with `cdf_alpha`, the CDF's;
  - `feasible_first`: Algorithm A's feasible-first survival, NSGA-II only.
- Constraint handling, for NSGA-II only (#386):
  - `multiple_constraint_ranking`, Garcia et al.'s MCR (2017).
  - `ensemble`, Vodopija, Oyama and Filipič's weighted ensemble of NDS, CDP,
    MCR and a dynamic penalty (2019), with optional weights `nds_weight`,
    `cdp_weight`, `mcr_weight` and `dpf_weight` (1/4 each, normalized to sum
    1).
  - Both follow Fukumoto and Oyama's framework, and order the population
    totally.
  - NSGA-III, SMS-EMOA, AGE-MOEA, RVEA and SMPSO reject them, and
    `to_evolver` refuses them.
- Problems: the multi-objective problems of Namura's human-powered aircraft
  (HPA) benchmark (EMO 2025), ported from the authors' reference code
  (BSD-3-Clause-Clear) (#392).
  - 102 keys, `hpa201_0` to `hpa941_2`: the 17 problem types of the paper's
    Table 2, constrained (`hpaMNL`) and penalized (`hpaM0L`), at difficulty
    levels 0, 1 and 2, with four wing segments.
  - The authors' approximated fronts of the 51 penalized problems are
    packaged, under `LICENSE-hpa.txt`. The constrained problems have none.
  - With Numba installed (the `compute` extra), the analysis runs in compiled
    kernels with bit-identical values, and what the plies do not change is
    computed once per wing: an evaluation takes about 1.2 ms at levels 0 and 1
    and 0.6 ms at level 2 (#393, #406).
- Foundations: a Basic lesson on genetic algorithms and the evolutionary loop,
  with a step-by-step generational/steady-state figure and a section on the
  NumPy, Numba and MooCore engines. "Families of multi-objective algorithms" is
  rewritten as a beginner's map of the four families, with a figure of the
  survivors each family keeps (#380).
- Foundations: the Operators lessons become a group of the Intermediate level
  and gain an overview of variation operators and lessons on the other
  real-coded operators and on binary, integer, permutation and mixed
  operators, with interactive figures and runnable examples (#383).
- Foundations: a Benchmarks group in the Intermediate level with six lessons
  on what benchmark problems test (front shapes, multimodality, bias,
  separability, scalability, constraints, real-world and discrete problems),
  how reference fronts enter indicators, and how to choose problems for a
  study, with three interactive figures checked against VAMOS' reference
  fronts (#384).
- Foundations: three Advanced lessons, *Reference directions and weight
  vectors*, *Visualizing many objectives* and *Constraint-handling
  techniques*, each with an interactive figure and runnable examples (#382).
- Foundations: a Tuning group in the Advanced level, with lessons on automatic
  algorithm configuration, racing and irace, model-based tuning (SMAC3, BOHB,
  Optuna) and Evolver-style meta-optimization, and interactive F-race and
  fidelity-budget figures (#381).
- Foundations: every algorithm lesson has an interactive figure that steps
  through one generation (one iteration for SMPSO, one step for SMS-EMOA),
  with the decision and objective spaces side by side, the actual ids and
  numbers, and a table of every solution; a test compares each figure with
  VAMOS (#398).

### Changed

- Tuning: the constrained tuning spaces offer the new constraint-handling
  techniques and their parameters, with `cdp` still the default, so seeded
  tuning runs of those spaces draw different trials, and persistent Optuna
  studies of those spaces start anew (#376, #377, #379, #385, #386).
  - The spaces of NSGA-II, NSGA-III, SMS-EMOA and AGE-MOEA offer
    `static_penalty`, `dynamic_penalty` and `violation_objective` (#376), and
    `shift_penalty`, with `shift_penalty_constant` in [1, 5], default 2 (#377).
  - They offer `violation_objective_norm` and `violation_objective_ratio`,
    with `violation_objective_cdf_alpha` in [0.1, 2], default 0.5 (#385).
  - NSGA-II's space also offers `two_rankings` (#377), `infeasibility_driven`,
    with `infeasibility_driven_proportion` in [0.05, 0.5] and default 0.2, and
    `adaptive_tradeoff` (#379), `violation_objective_feasible_first` (#385),
    and `multiple_constraint_ranking` and `ensemble`, with
    `ensemble_nds_weight`, `ensemble_cdp_weight`, `ensemble_mcr_weight` and
    `ensemble_dpf_weight` in [0, 1] (default 1/4) (#386).
- Problems: MODAct problems evaluate 3–4x faster with modact 1.0.1 and trimesh
  5.2.2: VAMOS gives modact exact stand-ins for trimesh's cylinders, union and
  hull (bit-identical F and G) and writes Qhull's messages to `os.devnull`
  instead of a temporary file per design.
  `MODActProblem(name, geometry="modact")` keeps trimesh's objects (#405).
- Documentation: the Foundations path groups its Intermediate level by
  algorithm family (dominance-based, decomposition-based, indicator-based and
  swarm-based), moves the overview of the families to the Basic level, gives
  variation operators their own section, groups the many-objective and
  constrained lessons of the Advanced level, and drops the lesson codes. The
  lessons on the families and on SBX and polynomial mutation move to
  `foundations/basic/algorithm-families/` and
  `foundations/operators/real-coded/` (#378).
- Documentation: the Foundations lessons show how to use VAMOS through its
  public interface instead of quoting excerpts of its implementation, and a
  test keeps lesson code to the public interface (#387).

## [1.5.2] - 2026-11-20

VAMOS 1.5.2 is a patch release. It adds reformulations of 23 RCM problems,
whose variables decode into designs that meet the originals' equality and
ordering constraints, and evaluates RCM30–RCM35 faster, with the same values
bit for bit. No existing problem, algorithm, default or result changes. See
the [1.5.2 release notes](docs/project/release-notes-1.5.2.md).

### Added

- Problems: reformulations of 23 CEC 2021 RCM problems, registered as
  `rcm22_reformulated`, `rcm24_reformulated`, `rcm28_reformulated` and
  `rcm30_reformulated`–`rcm49_reformulated` (#373).
  - Their variables decode into complete designs of the original problem
    (`problem.original`, `problem.decode(X)`) that meet its equalities or
    ordering constraints by construction. `F` and the inequality constraints
    are the original's at the decoded design, and a last constraint flags a
    failed decoding.
  - The decoders are closed form (RCM22, RCM24, RCM28), increasing angles
    (RCM30–RCM35, with the option `variant`: Wang et al.'s `"cumulative"` by
    default, `"sorted"` or `"level"`), or Newton power flows from a flat start
    (RCM36–RCM49).
  - `evaluate_decoded(U, out)` evaluates as `evaluate` does and returns the
    decoded designs of the same decoding.

### Changed

- Problems: RCM30–RCM35 evaluate about 30 times faster per call with one row,
  and faster with many. The values are the same, bit for bit: the evaluation
  is vectorized over harmonics and angles, with running sums in jMetal's order
  (#373).

## [1.5.1] - 2026-11-20

VAMOS 1.5.1 is a patch release. It adds the 20 MODAct problems, evaluated by
the separately installed `modact` package, with the authors' packaged fronts
of CS1–CS4 and CT1–CT4 and `vamos zoo fetch-fronts` for the others, and the
Foundations learning path in the documentation. No existing problem,
algorithm, default or result changes. See the
[1.5.1 release notes](docs/project/release-notes-1.5.1.md).

### Added

- Problems: the 20 MODAct problems of Picard and Schiffmann (2021),
  `modact_cs1` to `modact_ctsei4` (20 variables, 2 to 5 objectives, 7 to 10
  constraints), evaluated by the authors' `modact` package, which VAMOS
  imports when a problem is created and does not include (#370).
  - `modact` is GPL-3.0; the new `modact` extra installs it and `all` leaves
    it out.
  - Objectives that MODAct maximizes change sign, and `G = c_weights * g`.
  - The authors' best-known fronts of CS1–CS4 and CT1–CT4 are packaged under
    CC BY 4.0 (`modact_cs1.csv` to `modact_ct4.csv`,
    `LICENSE-modact-fronts.txt`).
- `vamos zoo fetch-fronts` downloads the MODAct fronts that VAMOS does not
  package (CTS1–CTS4 by default; CTSE1–CTSE4 and CTSEI1–CTSEI4 on request)
  from Zenodo, checks their MD5 checksums, converts them as the packaged
  fronts, and writes them with their CC BY 4.0 notice in a per-user directory
  (`vamos.resources.user_reference_fronts_dir()`; `VAMOS_DATA_DIR` moves it),
  which the reference-front lookup now searches after the packaged fronts
  (#370).
- Exact replay of a run (`verify_run`, `reproduce`) compares the recorded
  versions of the distributions outside VAMOS that evaluate its problem, which
  the problem's `ProblemSpec` lists in `evaluator_packages`: `modact`,
  `trimesh` and `python-fcl` for the MODAct problems. No other registered
  problem lists any, so their replay is unchanged (#370).
- Documentation: the Foundations learning path, a new tab with Basic,
  Intermediate and Advanced lessons on multi-objective optimization: problems,
  Pareto dominance, quality aspects and indicators; NSGA-II step by step;
  SPEA2, MOEA/D, SMS-EMOA, IBEA, SMPSO, NSGA-III, RVEA, AGE-MOEA, CCMO, C-TAEA,
  ToP and CMOEA-MS; many objectives, constraints and rigorous comparison. Each
  lesson has interactive figures, runnable VAMOS examples with their output,
  verbatim source excerpts and references (#369).

### Changed

- Documentation: the measurement section of tutorial T07 is headed "Fix the
  measurement rule: hypervolume and IGD+", which changes its anchor (#369).

## [1.5.0] - 2026-11-19

VAMOS 1.5.0 is a minor release. It adds AGE-MOEA-II as a variant of AGE-MOEA,
the authors' reading of RVEA's survival as a variant, one source of reference
vectors for MOEA/D, NSGA-III and RVEA (files, directories and two-layer
lattices), the CTP1–CTP7, IDTLZ1 and IDTLZ2 problems, DTLZ reference fronts with
4, 6 and 8 objectives, and the approximate hypervolume in the experimental
`vamos.ux.api`. It corrects NSGA-III's parent selection, which changes the
results of every NSGA-III run, and the packaged MOEA/D weight files, which
changes MOEA/D's results with four objectives and 100 to 119 individuals. The
unbounded external archive merges its rows when it is read, with the same
results. Seeded tuning runs of the NSGA-III and AGE-MOEA spaces draw different
trials. See the [1.5.0 release notes](docs/project/release-notes-1.5.0.md).

### Added

- Problems: CTP1–CTP7 (Deb, Pratap and Meyarivan, 2001), registered as
  `ctp1`–`ctp7`, with the paper's definition and parameters.
  - CTP1's J = 2 constraint coefficients come from the paper's procedure, and
    CTP2–CTP7 from its constraint generator.
  - g is ZDT4's Rastrigin function, with five variables by default.
  - `vamos.problems.CTP(variant, n_var=..., n_constraints=..., theta=..., a=...,
    b=..., c=..., d=..., e=...)` builds other instances.
  - Two-objective reference fronts `ctp1.csv`–`ctp7.csv` are generated from the
    definition.
  - The constraint of CTP2–CTP7 is the paper's difference, not the NSGA-II
    code's ratio that pymoo uses (#357).
- AGE-MOEA-II (Panichella, GECCO 2022) as a variant of AGE-MOEA:
  - `AGEMOEAConfig.builder().variant("agemoea_ii")`, and `replacement:
    agemoea_ii` in every AGE-MOEA tuning space (Evolver's `replacement:
    agemoeaII`);
  - its survival estimates the front's exponent by Newton-Raphson from the
    point nearest to the ideal point, and measures diversity with geodesic
    distances on the estimated manifold;
  - its exponents, distances and survival scores are checked against jMetal's
    `AGEMOEA2EnvironmentalSelection`;
  - the default, `"agemoea"`, is unchanged; seeded tuning runs of the AGE-MOEA
    spaces draw different trials (#359).
- Reference fronts: DTLZ1–DTLZ4 and DTLZ7 with 4, 6 and 8 objectives
  (`dtlz1.<m>d.csv`, `dtlz2.<m>d.csv` and `dtlz7.<m>d.csv`), which
  `resolve_reference_front_path` finds by `n_obj`; DTLZ3 and DTLZ4 resolve to
  DTLZ2's file. DTLZ1–DTLZ4 use the Das-Dennis lattice of PlatEMO's reference
  fronts, the points of jMetal's DTLZ2–DTLZ4 files with those numbers of
  objectives (#362).
- Indicators: the experimental `vamos.ux.api` exports `HVIndicator`,
  `HVApproxIndicator`, `HV_APPROX_METHODS` and `IndicatorResult`, documented in
  Analysis and Visualization with a note on the exact hypervolume's cost from
  about six objectives. `HVApproxIndicator.compute` passes `seed` and `method`
  to `moocore.hv_approx` (an unknown method raises `ValueError`; `None` keeps
  MooCore's default) and records `samples`, `seed` and the method used in
  `details` (#363).
- MOEA/D, NSGA-III and RVEA take their vectors from one kind of option, as
  jMetal and Evolver configure them: MOEA/D's `weight_vectors`, NSGA-III's
  `reference_directions` and RVEA's new `reference_vectors` accept a file
  (whitespace- or comma-separated) or a directory with jMetal's `W<m>D_<n>.dat`
  names, the lattice of `divisions`, or, with the new `inner_divisions`, Deb and
  Jain's two-layer lattice (156 vectors with eight objectives, 3 and 2
  divisions). The vectors are the population, so RVEA can run 100 individuals
  with three objectives from `W3D_100.dat`, and the three algorithms can start
  from the same vectors. A path that does not exist raises
  `ConfigurationError`. The resolved spec records a file for NSGA-III and RVEA
  and the two-layer lattice for MOEA/D.
  `vamos.algorithms.moead_populations(n_obj)` lists the populations MOEA/D runs
  without weight options (#365).
- Problems: IDTLZ1 and IDTLZ2, the inverted DTLZ1 and DTLZ2 of Jain and Deb
  (2014) as PlatEMO defines them, registered as `idtlz1` and `idtlz2` with a
  configurable number of objectives (`n_var = n_obj + 4` and `n_obj + 9` by
  default), with reference fronts for two and three objectives
  (`idtlz1.2d.csv` to `idtlz2.3d.csv`) (#366).
- RVEA's `variant`: `"platemo"` runs the authors' reading of the survival, that
  of PlatEMO's `RVEA/EnvironmentalSelection.m` and of jMetal (M equal to the
  number of objectives in the angle penalty also with two objectives,
  translation by each generation's minimum, vector adaptation to the
  population's range); the default `"pymoo"` keeps VAMOS's results (#367).

### Changed

- An unbounded external archive keeps the rows each generation offers and
  merges them (with moocore's non-dominated filter when moocore is installed)
  only when the archive is read or the kept rows outnumber twice the archive,
  instead of refiltering itself every generation.
  - The rows, their order and every result are the same.
  - A run that reads its archive only at the end filters it once: over 200 000
    evaluations, 0.28 s instead of 85 s on a 112 000-row archive.
  - `UnboundedArchive(buffered=False)` keeps the eager updates (#360).
- Two-layer lattices whose layers repeat a direction raise
  `ConfigurationError`. A MOEA/D `weight_vectors` path that does not exist
  raises `ConfigurationError` instead of being created as a directory for the
  generated lattice, and an unknown key in `weight_vectors` or
  `reference_directions` raises instead of being ignored (#365).

### Fixed

- MOEA/D with four objectives and 100 to 119 individuals runs the 100 weight
  vectors of the packaged `W4D_100.dat`, which held them twice (as the jMetalPy
  file it comes from) and was skipped, so VAMOS ran 84 individuals. The
  packaged `W4D_165.dat` is space-separated, and weight files may separate
  their components with whitespace or commas and depart from the simplex by
  jMetal's rounding (`1e-5`), so all 31 packaged files load, also from the
  command line, where 14 of them failed. NSGA-III reads
  `reference_directions(path=...)` with the same reader, so jMetal's
  whitespace-separated files such as `W3D_100.dat` work, and a path that does
  not exist raises `ConfigurationError` instead of generating a lattice and
  saving it there. Results change for MOEA/D with four objectives and 100 to
  119 individuals; NSGA-III runs whose path was missing now fail (#361).
- NSGA-III selects its parents as configured, and never by crowding distance,
  which is not part of NSGA-III. It ran a binary tournament on rank and
  crowding distance, as NSGA-II, whatever its selection, so it was not the
  published algorithm. `selection("random")`, now the default of
  `NSGAIIIConfig.default()`, the command line and the tuning spaces, draws
  parents at random, as Deb and Jain (2014); with constraints and feasibility
  first, each parent wins a binary tournament on the constraint violation,
  decided at random between feasible solutions, as Jain and Deb's constrained
  NSGA-III and pymoo. `selection("tournament", size=k)` is jMetal's NSGA-III
  tournament on rank, with ties drawn at random. Other selection methods and
  options raise `ConfigurationError`. The NSGA-III tuning spaces choose
  `selection`, `random` or `tournament` with `tournament_size`, as Evolver's,
  and assignments of earlier spaces still build their tournament; seeded tuning
  runs of these spaces draw different trials. `--selection-pressure` no longer
  applies to NSGA-III. NSGA-III's results change, by default and with a
  tournament, so experiments run with NSGA-III should be rerun (#364).
- A run whose MOEA/D `weight_vectors`, NSGA-III `reference_directions` or RVEA
  `reference_vectors` names a file records the file it read and the `sha256` of
  its vectors in its resolved configuration. Replay refuses the file if its
  vectors have changed, where VAMOS 1.4.0 replayed whatever the file then held.
  The run's record of the file is rebuilt from the stored configuration, so the
  run verifies without the file (#365).

## [1.4.0] - 2026-11-17

VAMOS 1.4.0 is a minor release. The built-in tuning spaces become YAML grammars
with a default for every parameter (schema `vamos.parameter-space` 1.0.0), which
the tuning backends and Studio's algorithm forms read; seeded tuning runs draw
different trials, and persistent Optuna studies of 1.3.0 are not resumed. MOEA/D
and SMS-EMOA come closer to Evolver: MOEA/D gains Evolver's order of the
subproblems, DE schemes and base vector, and aggregation functions with the
normalization of the objectives, which its tuning spaces offer too, and the
spaces offer Evolver's operators and opposition-based and Halton initialization.
As announced with 1.3.0, VAMOS Assist, Studio's Problem Builder and the LLM
extras are removed. PyYAML becomes a dependency, and the Numba engine keeps its
compiled variation with NumPy 2.4. The default configurations of the algorithms
give the results of 1.3.0. See the [1.4.0 release
notes](docs/project/release-notes-1.4.0.md).

### Added

- MOEA/D: `subproblem_order="cyclic"` visits the subproblems in index order, as
  Evolver's `cyclicIntegerSequence`; the default, `"random_permutation"`, is the
  order of earlier versions (#337).
- MOEA/D: the DE crossover takes `scheme="rand_1_exp"`, `"rand_2_bin"` or
  `"rand_2_exp"`, jMetal's `DifferentialEvolutionCrossover` variants; the
  default is `"rand_1_bin"`. rand/2 needs `neighbor_size >= 4` (#337).
- MOEA/D: the `augmented_tchebycheff` (`rho`, default `1e-4`) and `inverted_pbi`
  (`theta`, default `0.1`; Sato, 2014) aggregations, and `normalize=True` with
  `epsilon` (default `1e-6`) in any aggregation, which normalizes the objectives
  with the ideal point and jMetal's estimate of the nadir point. Off by default
  (#337).
- `vamos.engine.tuning.grammar` (Experimental) reads tuning parameter spaces
  written as strict grammars with defaults, under the schema
  `vamos.parameter-space` 1.0.0, from YAML or JSON, and rejects a space that
  breaks one of the rules G1–G6 with an error that names the rule and the place:
  unique snake_case names, one parent per parameter and no condition
  expressions, a default inside every domain, ordered ranges, non-empty values
  without duplicates or values written alike, and string values where one has a
  production, and a known schema, algorithm and encoding. The schema has no
  forbidden clauses and one range per parameter.
  `check_default_configuration(space, problem)` checks rule G7 by running the
  space's defaults and the algorithm's `default()` configuration with the same
  seed. A configuration of a space has three forms that read back into it: the
  document `vamos.parameter-configuration` 1.0.0, with the space's name, version
  and SHA-256; the flat mapping that `config_from_assignment` reads; and the
  command line of Evolver's `VAR_CONF.txt`, with VAMOS's names or Evolver's
  (#333).
- MOEA/D: the `inverse_weight_tchebycheff` aggregation, jMetal's
  `ModifiedTschebyscheff` (Evolver's `modifiedTschebyscheff`), `max_i |f_i -
  z*_i| / w_i`: the Tchebycheff function with Qi et al.'s WS-transformed weights
  (#349).
- MOEA/D: the DE crossover takes `base="random"`, which takes the mutant's base
  vector from one more random parent, as Evolver's MOEA/D; the default,
  `"current"`, keeps the current solution (#349).
- The built-in tuning spaces are YAML grammars (`vamos.parameter-space` 1.0.0)
  packaged in `vamos/resources/parameter_spaces`, one per space and maintained
  as YAML, which VAMOS reads at run time.
  `vamos.engine.tuning.grammar.builtin_parameter_space(name)` reads one and
  `to_algorithm_config_space` gives the flat view that
  `build_<space>_config_space()` returns. `python
  tools/update_parameter_spaces.py` checks the files and writes the test
  snapshot of what the bridges build from them (#334).

### Changed

- PyYAML is a dependency of VAMOS (`pyyaml>=6.0`), which reads its YAML tuning
  spaces at run time; it was in the `dev` extra (#333).
- The CLI's `--moead-aggregation` help lists every aggregation it accepts
  (#349).
- The built-in tuning spaces no longer tune `pop_size`: it is a run setting that
  the caller adds to an assignment, as `n_obj` (100 without it), and `vamos
  tune` runs every algorithm, RVEA included, with `--pop-size`; MOEA/D, NSGA-III
  and RVEA derive their populations from it as from the sampled one. Every
  parameter has a default, and a space's defaults run as its algorithm's
  `default()` configuration. `initial_solutions` and `repair` offer `auto`,
  their default. The external archive is one choice, `external_archive` (`none`,
  `unbounded` or `bounded`); polynomial and linked polynomial mutation have an
  index each; rates hang from their operators; CCMO and CMOEA-MS choose a
  `variation`; the integer spaces name polynomial mutation `polynomial`; and the
  mutation probability is `mutation_probability_factor` in every space but the
  permutation spaces of the algorithms other than NSGA-II. Every seeded tuning
  run draws different trials. The `effective` record of `tuning_history.json`
  and `best_config_effective` of `tuning_summary.json` give the population
  MOEA/D runs instead of `--pop-size` (136 for 150 with three objectives).
  Assignments saved from earlier spaces build the configurations they built
  (#334).
- The segments of NSGA-II's mixed tuning space sample their mutation
  probabilities in [0.01, 0.5], as the other mixed spaces; they sampled [0.25,
  3.0], so above 1 every mutation applied (#334).
- The tuning backends read a built-in space's grammar instead of condition
  expressions. ConfigSpace (SMAC3, BOHB) gets hyperparameters with the grammar's
  defaults and its tree as conditions. Optuna walks the tree and starts a new
  study from the default configuration, and irace and racing also race the
  default configuration first. Racing and random search draw only active
  parameters. Every seeded tuning run draws different trials (#335).
- `vamos tune` names persistent Optuna studies after the space it searches:
  `__vamos_cli_final_population_hv_<hash>` (SMPSO:
  `__vamos_cli_leaders_hv_<hash>`), with 16 hexadecimal digits of the space's
  SHA-256, instead of a version suffix. A changed space is a new study; studies
  of VAMOS 1.3.0 and earlier are not resumed (#335).
- Studio's algorithm forms are the grammar of the tuning space. The controls
  follow its tree, start from its defaults (the VAMOS default configuration),
  and edit each parameter within the range that tuning uses. `initial_solutions`
  and `repair` start at `auto`. The forms no longer offer a "VAMOS default"
  choice or widen a range, and Studio no longer warns about default operators
  that a space did not offer (#336).
- The real-coded MOEA/D and SMS-EMOA tuning spaces offer what Evolver gives
  these algorithms and VAMOS runs:
  - Sobol initialization;
  - the Lévy flight and power-law mutations;
  - the Laplace and fuzzy crossovers, plus BLX-αβ and whole arithmetic in
    SMS-EMOA;
  - in MOEA/D, a `variation` choice between differential evolution, the default,
    and crossover and mutation with SBX, BLX-α, BLX-αβ, whole arithmetic,
    arithmetic, Laplace or fuzzy recombination;
  - SBX and polynomial distribution indices in [5, 400].
  Assignments saved with `crossover: de` or `sbx` build what they built (#350).
- The mixed tuning spaces choose between the default mixed operators (`mixed`,
  the default, with a crossover probability and a mutation factor) and an
  operator per segment (`per_segment`). Their defaults now run as the
  algorithm's default configuration (#350).
- Seeded tuning runs of the real-coded MOEA/D and SMS-EMOA spaces and of the
  mixed spaces draw different trials (#350).
- The MOEA/D tuning spaces offer Evolver's MOEA/D options:
  - the order of the subproblems (`subproblem_order`, random permutation or
    cyclic);
  - the augmented Tchebycheff (`atch_rho`), the inverted PBI (`ipbi_theta`) and
    the inverse-weight Tchebycheff aggregations;
  - the normalization of the objectives (`normalize_objectives`, with
    `normalization_epsilon`);
  - in the real-coded spaces, the DE scheme (`de_scheme`: rand/1 or rand/2,
    binomial or exponential) and the base of the mutant (`de_base`).
  All are off by default, so the defaults build the configuration of VAMOS
  1.3.0. Seeded MOEA/D tuning runs draw different trials (#355).
- The real-coded MOEA/D and SMS-EMOA tuning spaces, constrained ones included,
  also offer opposition-based (`obl`, Evolver's `oppositionBased`) and Halton
  initialization. Seeded SMS-EMOA tuning runs draw different trials (#355).
- The Evolver name table reads Evolver's inverted PBI as `inverted_pbi` with
  normalization, and its DE as `de_base: random`, as Evolver runs them.
  `to_evolver` refuses the combinations that Evolver cannot express (#355).

### Removed

- `vamos.assist` and the Experimental `vamos assist` command, which planned and
  ran experiments from templates or with an OpenAI planner. VAMOS calls no LLM
  provider. `vamos assist ...` now fails as unrecognized arguments (exit status
  2) (#332).
- Studio's Experimental Problem Builder page, which ran Python objective code
  typed into Studio or drafted by Gemini, OpenAI or Anthropic, and exported
  scripts. Studio runs registered problems only; define a problem with
  `make_problem` or `vamos create-problem` (#332).
- The `openai`, `anthropic` and `gemini` extras, also from `all`. No extra
  installs an LLM client (#332).

### Fixed

- The tuning name table read Evolver's `modifiedTschebyscheff` as VAMOS's
  `modified_tchebycheff`, a different function, so a configuration from Evolver
  ran another aggregation. It now reads it as `inverse_weight_tchebycheff`, and
  `augmentedTschebyscheff` as `augmented_tchebycheff`; `to_evolver` raises
  `ValueError` for `modified_tchebycheff`, which Evolver does not have, instead
  of writing `modifiedTschebyscheff` (#349).
- The mixed variation of MOEA/D, NSGA-III, SMS-EMOA and SPEA2 runs the segment
  settings of its configuration (`perm_crossover`, `real_mutation_prob`,
  `int_mutation_step`, ...). It ran the default mixed operators whatever they
  said, so every point of these algorithms' mixed tuning spaces ran as the
  default. Default configurations, which set no segment, do not change (#334).
- The default `epsilon_decay_fraction` of the constrained tuning spaces is 0.8,
  Takahama and Sakai's Tc = 0.8 Tmax; it was 0.2 (#350).
- `engine="numba"` keeps its compiled SBX, polynomial mutation and steady-state
  steps with NumPy 2.4. NumPy 2.4 computes `np.power(x, 0.5)` as `sqrt(x)` and
  `np.power(x, -1)` as `1 / x`, so the check that compiled `pow` matches
  `np.power` failed, and the Numba engine fell back to the NumPy operators (same
  results, slower). The compiled power now takes the same shortcuts (#353).
- Studio's MOEA/D form applies the parameters of the modified Tchebycheff
  aggregation (`mtch_rho`), which it ignored (#355).

## [1.3.0] - 2026-11-16

VAMOS 1.3.0 is a minor release. It requires Python 3.11 or newer, as announced
with 1.2.0. It corrects operators and settings that departed from their
published definitions, which changes results: the non-uniform, Gaussian and
Cauchy mutations, three crossovers, `mutation_prob_factor` in six algorithms and
command-line NSGA-III's SBX index. It rebuilds the built-in tuning spaces and
racing's statistics, gives every algorithm one live-callback contract, makes
studies robust to interruptions, and adds a wall-clock time limit, problem
options by name, jMetal's reference fronts and MOEA/D configurations as options,
a final archive subset, and an access token for VAMOS Studio. See the [1.3.0
release notes](docs/project/release-notes-1.3.0.md).

### Added

- Two-objective reference fronts for DTLZ1–DTLZ7 (`dtlz1.2d.csv` to
  `dtlz7.2d.csv`, 1000 points of each closed-form front), so a two-objective
  DTLZ run has an automatic reference (#285).
- `SMSEMOAConfig.builder().reference_point(rule="jmetal")`: SMS-EMOA measures
  the hypervolume contributions from jMetal's and Evolver's reference point,
  each coordinate the worst value of the population and the new child times 1.1
  (divided by 1.1 when negative), so that results can be compared with theirs.
  The default rule, `nadir + offset * (nadir - ideal)`, does not change (#290).
- `optimize(name, problem_kwargs=...)` and a study's `problem_kwargs` accept the
  options a registered problem's factory declares besides `n_var` and `n_obj`:
  `capacity_ratio` for `bin_knapsack`, and `complicated_pareto_set`, `level`,
  `bias` and `imbalance` for `zcat1`–`zcat20`. They are recorded in
  `resolved_spec.problem.config`, and `verify_run` and `reproduce` rebuild the
  same problem. `make_problem_selection(name).with_options({...})` builds such
  an instance, and `ProblemSpec.option_defaults()` lists the options. An
  undeclared option still raises `ConfigurationError`, which now lists the
  accepted ones, and so does a number that the run artifact cannot record
  exactly (#286).
- `optimize(termination=("max_time", seconds))` stops a run of any built-in
  algorithm once `seconds` of wall-clock time have passed, checked after each
  generation; `("max_time", {"seconds": s, "max_evaluations": n})` also caps the
  evaluations, and `result.meta["time_limit_reached"]` says which stopped it.
  Runs limited by time are not reproducible across machines or even on the same
  one: their resolved spec records `vamos.termination:max_time@1` and
  `determinism.declared: false`, the manifest gives the replayability reason
  `wall_clock_termination`, and `verify_run` and `reproduce` refuse an exact
  replay (#289).
- `live_callback_mode` (`"population"`, `"nd_only"`, `"population_archive"`) in
  the configurations of AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, IBEA, MOEA/D,
  NSGA-III, RVEA, SMPSO, SMS-EMOA, SPEA2 and ToP, as in NSGA-II. Their default,
  `"population"`, keeps today's payload; `"population_archive"` adds the
  external archive in `stats["archive"]`, so a live view of a run with an
  archive ends with what the run returns (#288).
- `load_study(path, verify="metadata")` loads a study whose runs are damaged or
  missing, so that `inspect()` and `summarize()` report them as issues instead
  of raising; `run()`, `resume()` and `retry()` still verify every run (#303).
- `load_study` and `create_study` accept `run_limits=`, a `LoadLimits` for the
  study's runs, and the returned `Study` keeps it and its `StudyLoadLimits` as
  `Study.run_limits` and `Study.limits` (#303).
- Stable functions may gain optional keyword-only arguments during 1.x; the
  compatibility check accepts them and still rejects removed, renamed, reordered
  or required parameters (#303).
- `select_top_k_farthest(..., normalize=True)` scales each objective to [0, 1]
  by its range before measuring distances, so the farthest-point subset no
  longer depends on the objectives' units or offsets. The default keeps raw
  distances (#320).
- jMetal's reference fronts of ZDT1–ZDT4, ZDT6 and DTLZ1–DTLZ7 with two and
  three objectives (commit `1e4b83cae6`, MIT), packaged as an optional source
  next to VAMOS's samples, which stay the default:
  `resolve_reference_front_path(..., source="jmetal")`, and `vamos
  --hv-reference-front jmetal`, which records `reference_front_source` in the
  run. They make IGD-like indicators comparable with jMetal's and Evolver's
  (#322).
- `MOEADConfig.default(variant=...)`: `"de"` gives jMetal's MOEA/D-DE (DE
  rand/1/bin with CR = 1.0 and F = 0.5, Tchebycheff aggregation; Evolver's
  `MOEADDEDefault`), and `"sbx"` jMetal's MOEA/D with SBX (p = 0.9, eta = 20,
  PBI with theta = 5; Evolver's `MOEADDoubleDefault`). Without `variant`, the
  default is unchanged (DE with PBI); VAMOS 2.0 will make `"de"` the default
  (#326).
- `ExternalArchiveConfig.final_selection` (`"farthest"`, `"crowding"`,
  `"hv_greedy"` or `"kmeans"`) and `final_size` (the population size by
  default), also through `external_archive(...)`: the result reports that subset
  of the external archive when the run ends, as jMetal's and Evolver's results
  do, while `result.data["archive"]` and the saved run keep the whole archive
  and `result.data["archive_subset"]` records the selection. The default,
  `"none"`, reports the whole archive as before (#323).
- The resolved spec of a MOEA/D run records where its weight vectors come from,
  in `algorithm.resolution.weight_vectors`: a Das-Dennis lattice with its
  divisions, a packaged jMetal file such as `W3D_100.dat`, a user's file, or
  uniform weights with two objectives, and their number. `vamos tune` records
  the population a MOEA/D trial ran when the bridge lowered the sampled one
  (`details.effective` in `tuning_history.json`, `best_config_effective` in
  `tuning_summary.json`), and `assignment_adjustments` returns it for code that
  calls `config_from_assignment`. MOEA/D runs stored by earlier versions are not
  verified as exact (#321).

### Changed

- The built-in tuning spaces tune only what reaches the algorithm. The
  real-coded spaces no longer offer `repair="round"` or `blx_repair="round"`,
  which put the whole population on the vertices of the bounding box. The SMPSO
  spaces drop `repair`, which never reached SMPSO, and the SPEA2 spaces drop
  `selection_pressure`, since SPEA2 always mates with its own binary tournament.
  The RVEA spaces sample `pop_size` in [20, 200] instead of `n_partitions` in
  [4, 12], and run the largest Das-Dennis lattice with at most `pop_size`
  directions for the problem's number of objectives. The fixed range of
  partitions gave 5 to 13 individuals with two objectives and up to 293,930 with
  ten. Assignments saved from earlier spaces still build. Seeded tuning runs
  draw different trials. Persistent Optuna studies move to
  `__vamos_cli_final_population_hv_v3` and, for SMPSO,
  `__vamos_cli_leaders_hv_v2`, so studies stored by VAMOS 1.2.1 or earlier are
  not resumed (#291).
- Stable configuration fields that have no effect emit a `FutureWarning` when
  they are set and are planned for removal in VAMOS 2.0. They are
  `NSGAIIIConfig.pop_size_auto` and `enforce_ref_dirs` (NSGA-III runs the
  largest lattice that fits in `pop_size`, with at least one individual per
  direction), `track_genealogy` of `AGEMOEAConfig` and `RVEAConfig`, and a
  `SPEA2Config.selection` other than a binary tournament.
  `NSGAIIIConfig.default()` does not warn (#292).
- The SMS-EMOA tuning spaces choose the mating selection, `random` or
  `tournament` (with `selection_pressure` only for a tournament), and
  `reference_point_offset` in [0.1, 2.0], so they include `SMSEMOAConfig`'s
  defaults. They always used a tournament and an offset of 0.1, which an
  assignment without the new parameters still builds. Seeded SMS-EMOA tuning
  runs draw different trials (#293).
- VAMOS Studio admits only browsers that open it with the access token of its
  launch: `vamos studio` prints a link with the token and opens it through a
  private file, the browser keeps a cookie, and session websockets without it
  are refused. Before, any user of the same computer could open a session and
  run code with the owner's account and LLM keys. No option turns the token off
  (#302).
- With a non-loopback address, Studio no longer offers Problem Builder or Batch
  Comparison, which run code with the account that serves it, unless
  `--allow-remote-code-execution` is given. `python -m vamos.ux.panel.app` now
  refuses a non-loopback address without `--allow-remote-binding`, like `vamos
  studio`, and `vamos studio` rejects unknown options instead of passing them to
  the server (#302).
- Live callbacks (`live_viz`) receive one documented payload from every built-in
  algorithm: `on_generation` gets the objective and decision vectors of the
  whole current population, row by row, and `stats["evals"]`, starting at
  generation 0. MOEA/D reports one generation per `pop_size` evaluations instead
  of one per evaluation, and a run resumed from a checkpoint continues the
  numbering. NSGA-II keeps sending its first front with its default
  `live_callback_mode="nd_only"`. Only NSGA-II passed `X`; MOEA/D and SMPSO sent
  the first front; and some `ask`/`tell` paths left out `stats`. With MOEA/D,
  the CLI's convergence hooks sample once per `pop_size` evaluations (#287).
- The MOEA/D tuning spaces take Evolver's ranges, `neighbor_size` in [5, 50],
  `delta` in [0, 1] and `pbi_theta` up to 200, and offer the
  `modified_tchebycheff` aggregation; the real-coded ones add
  `linked_polynomial` mutation, `initializer` and `repair`. The real-coded
  MOEA/D and SMS-EMOA spaces tune `mutation_prob_factor` (probability = factor /
  n, as in NSGA-II's space) instead of an absolute `mutation_prob`. Assignments
  from earlier spaces build the same configurations; seeded tuning runs draw
  different trials (#294).
- When a run ends inside a generation (the budget, the HV target or a stop),
  MOEA/D and SMS-EMOA send the evaluations after their last notification as a
  final, shorter generation, as the generational algorithms do, so a live view
  ends with the run's result. SMS-EMOA stopped notifying at the last multiple of
  `pop_size`: with 67 evaluations and `pop_size=12`, a callback got generations
  up to 4 (60 evaluations) and now also 5 (67) (#288).
- The random streams of an external archive's `ref_dirs` pruning and of the
  hypervolume convergence monitor's bootstrap follow the run seed.
  `ExternalArchiveConfig.rng_seed` and `HVConvergenceConfig.rng_seed` default to
  `None`, which derives each stream from the run seed as a child of its
  `SeedSequence`, so the algorithm's own stream does not change. An integer
  still fixes the stream, and `optimize` records the effective archive seed in
  the run's resolved configuration while its requested specification keeps
  `None`. The monitor bootstraps with a `numpy.random.Generator` instead of
  Python's `random.Random`. Both fields defaulted to 0, so every seed of an
  experiment shared those streams. Runs that use `ref_dirs` pruning without
  `rng_seed`, or a convergence monitor with `confidence`, give different results
  (#304).
- Racing's statistical race eliminates configurations with F-race, as irace
  does. A Friedman test on the ranks of each instance/seed block is followed by
  Conover's post-hoc test on the rank sums, and a paired Wilcoxon signed-rank
  test decides when two configurations are alive. The first test waits for
  `Scenario.first_test` blocks (5, irace's `firstTest`) or
  `min_blocks_before_elimination`, whichever is larger. Before, paired t-tests
  on the raw scores against the configuration of best mean eliminated nothing
  when instances had scores on different scales: 0 configurations of 8 on 10
  blocks with half the instances 100 times larger, against about 3 for F-race.
  Seeded racing runs eliminate different configurations (#305).
- The tuning spaces name their parameters after Evolver's, in snake_case
  (`sbx_distribution_index`, `neighborhood_size`, `de_crossover_rate`,
  `tournament_size`, …), and `undx` becomes `undc`; the real-coded spaces say
  `polynomial` instead of `pm`. `config_from_assignment` accepts both the new
  and the earlier names, so saved assignments build the same configurations.
  `vamos.engine.tuning.racing.parameter_names` holds the table and converts
  assignments to and from Evolver's camelCase names (`to_evolver`,
  `from_evolver`). Seeded tuning runs draw different trials. Configuration
  fields do not change (#295).
- `gaussian` and `cauchy` read `sigma` and `gamma` as fractions of each
  variable's range, as pymoo does, and `gaussian` defaults to `sigma = 0.1`.
  They were in the variables' units, so the same value was negligible or huge
  depending on the range, and `gaussian` needed an explicit `sigma`. Runs on
  variables with a range of 1 do not change (#307).
- The tutorials and the recorded output of the algorithm guides are regenerated
  with VAMOS 1.2.1. Their requirement files install `vamos-optimization==1.2.1`
  instead of 1.0.1, and the outputs that the 1.1.0 and 1.2.0 corrections changed
  are updated (T01, T03, SMS-EMOA, SPEA2, IBEA, SMPSO, RVEA, the
  model-hyperparameter and tuning lessons, and the recorded study report). The
  NSGA-III guide no longer says that its survival ignores constraints, and the
  SMPSO guide explains that `c1` and `c2` are the lower bounds of the
  coefficients drawn at every step (#318).
- VAMOS requires Python 3.11 or newer, as announced with 1.2.0: Python 3.10
  reached its end of life in October 2026, and pip no longer installs VAMOS
  1.3.0 on it. CI and the release checks test Python 3.11 to 3.14 on Linux and
  3.12 to 3.14 on Windows and macOS (#329).
- The declared minimum of NumPy is 1.23.2, the first NumPy release for Python
  3.11 (#329).
- MOEA/D with an external archive offers the archive only the rows that each
  step changes, skips the updates that would repeat the last one, and the
  archive inserts a few rows instead of sorting itself; results are
  bit-identical. A 25,000-evaluation MOEA/D run on WFG with an external archive
  is 1.6 to 14 times faster (1.1 times with `ref_dirs` pruning, whose
  truncations draw random numbers) (#284).

### Deprecated

- VAMOS 1.4.0 removes three Experimental features that depend on LLM providers:
  VAMOS Assist with the `vamos assist` command, Studio's Problem Builder, and
  the `openai`, `anthropic` and `gemini` extras. Define a problem with
  `make_problem` or `vamos create-problem` instead.

### Removed

- Support for Python 3.10 (#329).
- The typing-extensions dependency, which only Python 3.10 needed (#329).

### Fixed

- `mutation_prob_factor` now sets the mutation probability to `factor / n_var`
  (at most 1) in MOEA/D, NSGA-III, SMS-EMOA, SPEA2, AGE-MOEA and RVEA, as it did
  in NSGA-II and IBEA. Those six ignored it, so a run that sets it now changes
  (#292).
- A Ctrl+C in `vamos study run`, `resume` or `retry`, or a Stop in VAMOS Studio,
  that arrived just after a study wrote a journal event and before it recorded
  that event in its checkpoints left a study that `load_study` rejected with
  `CHECKPOINT_JOURNAL_INCONSISTENCY`; the CLI then failed with
  `CANCELLATION_PUBLICATION_FAILED`. The study layer now holds those
  interruptions until the event and its checkpoints are written (#301).
- A study whose process was killed after its first journal event
  (`execution_started`, or the `study_cancelled`/`study_completed` of an idle or
  empty study) and before its root checkpoint recorded it could not be loaded
  (`CHECKPOINT_JOURNAL_INCONSISTENCY`), although a checkpoint behind any later
  event loaded. It now loads with the journal's view, without writing, and
  resumes (#301).
- A `Study` handle loaded or created with larger `StudyLoadLimits` reloaded with
  the defaults in `run()`, `resume()`, `retry()`, `cancel()`, `inspect()` and
  `summarize()`, so a study that needed them could be created but not run or
  inspected; the study's runs were always read with the default `LoadLimits`
  (#303).
- `vamos summarize`, `vamos open-results` and `discover_runs` no longer count a
  replay written by `vamos reproduce` (by default under
  `<source-parent>/replays/`) as one more run of its seed;
  `discover_runs(include_replays=True)` lists replays, marked by
  `RunInfo.replay`. The run-artifacts guide explains how to tell a mismatching
  replay, stored as a completed run, from an exact one (#308).
- `non_uniform` is Michalewicz's non-uniform mutation, as in jMetal: each
  mutated variable moves towards a bound chosen at random, by a fraction of its
  distance to it, and never leaves its bounds. The step was the whole range with
  a random sign, so 25% to 41% of the mutated genes left their bounds. Without
  the run's progress, `perturbation` has no effect, and the tuning spaces no
  longer offer `nonuniform_perturbation` (#307).
- MOEA/D, SPEA2 and SMPSO notify a live callback that subclasses
  `NoOpLiveVisualization` every generation, as the other algorithms do. They
  skipped every instance of the no-op class, so such a callback received
  generation 0 only (#310).
- `vamos` warns before a run that Numba or MooCore is not installed when the
  config spells the engine in another case, such as `engine: NUMBA`; the config
  check and the run already accepted any case, but the run started without the
  warning (#317).
- Command-line NSGA-III (`vamos --algorithm nsgaiii`, experiment configuration
  files, `vamos zoo`) uses SBX with distribution index 30, as Deb and Jain
  (2014), pymoo, the MOEA Framework, `NSGAIIIConfig.default()` and
  `vamos.optimize` do; it used VAMOS's general index 20. Command-line NSGA-III
  runs on real-coded problems follow a different trajectory;
  `--nsga3-crossover-eta 20` reproduces the earlier setting (#312).
- Three crossovers no longer bias the search or collapse its diversity:
  - The integer SBX rounds each child to the nearest integer instead of
    truncating it towards zero, as jMetal and jMetalPy do: parents 3 and 4 gave
    children with mean 3.25 instead of 3.5.
  - The integer arithmetic crossover (`arithmetic`, `blend`) and the real part
    of the mixed crossover, which is the default for mixed problems, give
    complementary children with a random weight per pair, where both children
    were the parents' mean. `real_crossover="mean"` keeps the mean.
  - `blx_alpha_beta` defaults to `alpha = beta = 0.5`, jMetal's values. With
    0.75 and 0.25, crossover alone drove a population from a mean of 0.5 to
    0.006 in 30 generations (#324).
  Runs on mixed problems with the default crossover, integer runs with
  SBX or the arithmetic crossover, and `blx_alpha_beta` without explicit
  parameters give different results (#324).
- After Ctrl+C, `vamos study run`, `resume` and `retry` no longer tell you to
  run `vamos study resume`: the interruption cancels the study, which cannot be
  resumed, and `inspect()` no longer suggests `resume_to_reconcile` for a
  cancelled or failed study. The studies guide now says so, and documents that a
  second process running the same study is not detected and that Windows writes
  skip the directory fsync (#325).
- A saved SPEA2 run keeps its external archive in `result.npz`
  (`external_archive/F`, `X`, `G` and `CV`) when the result's `X`/`F` do not
  hold it, as with `result_mode="population"`: it was lost before. A VAMOS 1.2.1
  reader rejects these bundles; every other bundle is unchanged (#323).

## [1.2.1] - 2026-11-15

VAMOS 1.2.1 is a patch release. It corrects C2-DTLZ2's default radius with two
objectives, which changes results of affected experiments, and the constraint
count of eight ZXH-CF problems, keeps persistent Optuna studies of the tuning
CLI from mixing with those of earlier versions, and corrects two install
instructions in the documentation. See the [1.2.1 release
notes](docs/project/release-notes-1.2.1.md).

### Fixed

- C2-DTLZ2's default radius with two objectives is 0.5, as in Jain and Deb
  (2014) and jMetal, instead of 0.2: the whole quarter circle of its front is
  feasible, and its packaged two-objective front is regenerated. This changes
  the results of two-objective C2-DTLZ2 runs; `r=0.2` gives the former problem
  (#280).
- ZXH-CF5–8 and ZXH-CF13–16 have one constraint per constrained angle, the
  k_theta constraints of Zhou, Xiang and He (2021), as ZXH-CF9–12 do: `k + 1`
  or `k + 2` constraints instead of `2k + 1` or `2k + 2`. Feasibility and the
  overall constraint violation do not change; techniques that use the
  individual constraints, such as `violated_constraints`, can rank differently
  (#281).
- `vamos tune` stores persistent Optuna studies under
  `__vamos_cli_final_population_hv_v2`. VAMOS 1.2.0 changed the built-in search
  spaces and scores but kept `_v1`, so resuming an earlier study mixed trials of
  two contracts or stopped with Optuna's `ValueError` ("CategoricalDistribution
  does not support dynamic value space"); such a study now starts afresh
  (#282).
- Documentation: the troubleshooting guide no longer lists the removed
  `research` extra and gives notebooks' `[analysis,examples]` install, and the
  algorithms reference describes the removed baselines with the 1.1.0 install
  command.

## [1.2.0] - 2026-11-14

VAMOS 1.2.0 corrects built-in algorithms, operators, problems, reference
fronts, indicators and statistics that departed from their published
definitions. Under the [scientific-corrections
policy](docs/project/stability-and-versioning.md#scientific-corrections), these
corrections ship in a minor release even when they change numerical results:
rerun experiments that use anything under "New defaults that change results" or
"Corrections that change results" before comparing them with earlier versions.
Each entry names its pull request, whose description gives the measured effect;
the [release notes](docs/project/release-notes-1.2.0.md) summarize what to
rerun. Run and study artifacts keep the 1.0.0 schemas.

### Added

- Problems: 115 constrained problems, most with reference fronts: LIR-CMOP1–14,
  DAS-CMOP1–9, CEC 2009 CF2–CF10, ZXH-CF1–16, the CRE and RCM real-world
  suites, C3-DTLZ4 and eight classic jMetal problems (`binh2`, `constrex`,
  `srinivas`, `tanaka`, `osyczka2`, `golinski`, `water`, `car_side_impact`);
  fronts for C-DTLZ, DC-DTLZ and MW; `DCDTLZ` and `DASCMOP` parameters
  (#216–#221, #224).
- Results: `OptimizationResult.feasibility()`; `feasible_only` on `front()`,
  `best()`, `top_k()` and `top_k_report()` (`False` restores 1.1.0's
  selection); `hv_reached` in every algorithm's results (`hv_converged` stays
  an alias until 2.0); `StudyResult.std(name, ddof=0)`; Holm-adjusted
  `p_adjusted` and `significant` in `pairwise_wilcoxon`
  (#148, #175, #211, #216, #253).
- Algorithms: `initialize`, `should_terminate` and `result` on `NSGAII` and
  `MOEAD`, completing the ask/tell protocol; `optimize(..., termination=...)`
  without an `algorithm_config`; `VAMOS_DISABLE_PLUGINS=1` (#235, #253, #254).
- Tuning: an `irace` backend (R irace >= 4.4.4 through `Rscript`) for
  `ModelBasedTuner` and `vamos tune --backend irace` (#108).
- `vamos create-problem --force`, and a `gemini` extra for the Studio Problem
  Builder's default provider (#172, #231).

- NSGA-II's `constraint_handling`: jMetal's techniques `cdp` (the default),
  `violated_constraints`, `epsilon_constrained`, `push_pull`,
  `stochastic_ranking` and `self_adaptive_penalty`, which rank fixed
  populations as jMetal does, and the tuning space `nsgaii_constrained` with
  the ranges of Evolver's `NSGAIIDoubleConstrained` (#242).
- `constraint_handling` in NSGA-III, SMS-EMOA and AGE-MOEA, with the same six
  techniques, as in Evolver's bases of these algorithms, and the tuning spaces
  `nsgaiii_constrained`, `smsemoa_constrained` and `agemoea_constrained`
  (#256).
- `constraint_handling` in RVEA and SMPSO, with the four of these techniques
  that judge a single solution, as in Evolver, and the tuning spaces
  `rvea_constrained` and `smpso_constrained` (#257).
- MOEA/D's `subproblem_update_criterion`, with jMetal's criteria
  `feasibility_rules` (the default), `improved_epsilon` and
  `violation_threshold`, which decide as jMetal's do, and the tuning space
  `moead_constrained` (#258).
- CCMO (`ccmo`), the coevolutionary framework for constrained problems of Tian
  et al. (2021), following jMetal's port: its fitness and selection match
  jMetal's on fixed populations, and its IGD on MW1, MW3 and C1-DTLZ1 matches
  the published values. `CCMOConfig` and the `ccmo` tuning space configure it,
  and its budget is exact. It stays outside the stable API, which the 1.0
  compatibility check now lets grow; `VariationPipeline` gains `recombine`
  and `mutate` (#272).
- C-TAEA (`ctaea`), the two-archive algorithm for constrained problems of Li et
  al. (2019), following jMetal's port: its weight vectors, archive updates and
  mating selection match jMetal's on fixed inputs, and its IGD+ and IGD on
  C1-DTLZ1, C3-DTLZ4, MW1, MW3 and LIR-CMOP7 agree with jMetal's runs and the
  published values. `CTAEAConfig` and the `ctaea` tuning space configure it.
  Its population is the number of weight vectors that `pop_size` gives, its
  budget is exact, and it stays outside the stable API (#275).
- ToP (`top`), the two-phase framework for constrained problems of Liu and
  Wang (2019) with NSGA-II in its second phase, following jMetal's port and
  PlatEMO's defaults: its sorting, crowding distance, differential evolution,
  mutation and phase-1 rules match jMetal's on fixed inputs, and its IGD on
  MW1, MW3, MW11, LIR-CMOP2, LIR-CMOP7, LIR-CMOP10 and C1-DTLZ1 matches
  jMetal's runs. `ToPConfig` and the `top` tuning space configure it, its
  budget is exact, and it stays outside the stable API (#277).
- CMOEA-MS (`cmoeams`), the multi-stage algorithm for constrained problems of
  Tian et al. (2022), following jMetal's port: SPEA2's fitness on density and
  normalized violation in stage A, violation first in stage B, with the
  paper's defaults and a DE variation with jMetal's binomial and exponential
  crossovers. Its violation, density, fitness, selections, stage rule and
  operators match jMetal's on fixed inputs, and its IGD on MW1, MW3, MW7,
  LIR-CMOP2, LIR-CMOP7, LIR-CMOP8, LIR-CMOP10 and C1-DTLZ1 matches jMetal's
  runs. `CMOEAMSConfig` and the `cmoeams` tuning space configure it, its
  budget is exact, and it stays outside the stable API (#278).

- `vamos --version` prints the installed version (#273).

### Changed

#### New defaults that change results

- SBX probability 0.9 instead of 1.0 in NSGA-II, NSGA-III, SMS-EMOA, SPEA2,
  IBEA and RVEA, as in Deb et al. (2002), jMetal and pymoo; `.crossover("sbx",
  prob=1.0, eta=...)` restores 1.1.0 (#184).
- IBEA's default `kappa` is 0.05, the value of Zitzler and Künzli (2004),
  instead of 1.0 (#115).
- SMS-EMOA's reference point is `nadir + offset * (nadir - ideal)`, and HV
  archive pruning without `hv_ref_point` uses `nadir + (nadir - ideal)`, so
  neither depends on objective units (#193).
- NSGA-III accepts N >= H; with `pop_size`, NSGA-III defaults to the largest
  complete lattice that fits and RVEA to the lattice of exactly `pop_size`
  vectors; integer IBEA, AGE-MOEA and RVEA runs use the encoding table's
  SBX(0.9, 20) (#130, #162).
- `cec2009_cf1` defaults to the CEC2009 dimension, 10 variables instead of 30
  (#186).
- The `simplex` crossover's `epsilon` defaults to `sqrt(m + 1)` instead of 0.5
  (#156).
- Archives deduplicate objectives exactly (`objective_tolerance=0.0` instead of
  `1e-10`), which matters only below a scale of about 1e-9 (#143).
- Without fidelity levels, model-based tuning evaluates each trial once at the
  full budget, and `vamos tune --backend racing` races statistically unless
  `--multi-fidelity` is given (#128, #155).

#### Stricter validation

VAMOS 1.1.0 ignored or misapplied these inputs; adjust code that relied on
that.

- Algorithm configurations validate their values when built, `from_dict()`
  rejects unknown keys, and IBEA rejects unknown `indicator` names (`"hv"` ran
  the epsilon indicator) (#167).
- `optimize` rejects arguments it ignored (dimensions with a problem instance,
  `max_evaluations` contradicting `termination`, another algorithm's
  configuration, `GenericAlgorithmConfig` for a built-in algorithm, empty seed
  lists) and checks the problem and each algorithm's minimum population and
  objective count; study plans reject unknown `algorithm_configs` keys,
  parallel evaluation and negative seeds (#146, #203, #213, #253).
- Mismatched operators and initializers, unreadable probabilities, impossible
  or ignored dimensions, flat objective arrays and undeclared constraint output
  fail early instead of running something else (#150, #152, #177, #186, #203).
- Budgets must be positive integers, all algorithms accept `max_evaluations`,
  `n_gen` and `hv`, and unusable checkpoints raise instead of restarting
  silently; stochastic components used directly need a `numpy.random.Generator`
  (#198, #211, #265).
- The CLI rejects invalid values, duplicate keys, dropped algorithm-block
  fields and unbuildable `stopping` or `archive` blocks before any run, and
  `--validate-config` runs every check (#159, #169, #181, #202).
- HV indicator classes require a `reference_point`, and `hypervolume()` ignores
  points outside it instead of raising (#187).
- Every stable-API error derives from `VAMOSError`; an unknown problem raises
  `InvalidProblemError`, still a `KeyError` (#234).
- When every tuning evaluation fails, the tuners raise `TuningFailedError` and
  `vamos tune` exits with 1 (#208).
- An algorithm built without a kernel uses NumPy, with the same trajectory
  (#237).

#### Performance and tooling

- With `engine="numba"`, steady-state NSGA-II, SMS-EMOA and MOEA/D run compiled
  one-offspring steps, three to six times faster and bit-identical to NumPy;
  NumPy sorts two-objective fronts in O(N log N); `import vamos` is lazy;
  studies capture the environment once (#120–#122, #238, #250, #262).
- Packaging and documentation: no loose tests in the sdist; documentation trees
  are kept as release assets and GitHub Pages redirects to
  `vamos-optimization.org`; the Studio guide documents its LLM providers
  (#119, #231, #260).
- Typing uses mypy 2.4.1 with a baseline tied to type-affecting pins, and
  constraints, CI actions and release tooling include the updates merged since
  1.1.0 (#118).

- Python 3.13 and 3.14 are tested and declared, and the status is
  "Production/Stable". VAMOS 1.2 is the last minor release for Python 3.10;
  1.3.0 will require 3.11 or newer (#266).

- `analysis` installs only pandas, matplotlib, plotly and scikit-learn;
  notebook packages move to `examples`, so notebooks need
  `[analysis,examples]`. `all` installs the user extras without the `dev` and
  `docs` tooling (#268).

- `plot_critical_distance` no longer accepts `higher_is_better`, which had no
  effect (#276).

- Documentation: the README works as the PyPI description, the CLI guide says
  printed hypervolumes compare only within one command, the study guides' retry
  recipe checks for failed work first, and the navigation gains Reference →
  Support & Versions (#267).

### Deprecated

- `best("knee")` and `top_k(method="knee")` warn: `knee` always meant
  `balanced_sum`; the alias goes in 2.0 (#148).
- `allow_ref_expand` is ignored with a `FutureWarning` in HV termination and
  `hypervolume()`; it goes in 2.0 (#129, #187).

### Removed

- Unused internal modules, none public: `vamos.engine.hyperheuristics`,
  `vamos.engine.adaptation`, `vamos.engine.algorithm.components.base`,
  `vamos.experiment.study.nsga2_diagnostics`, `vamos.experiment.studio`,
  `vamos.foundation.core.api`, the `vamos.foundation.constraints` strategies,
  `vamos.ux.mcdm` and `vamos.ux.stats` (#160).
- Unused experimental tuning helpers: `vamos.engine.tuning.convergence`, racing
  `save_checkpoint`/`load_checkpoint`,
  `AlgorithmConfigSpace.to_unit_vector`/`from_unit_vector` (#236).
- `VAMOS_MOOCORE_HV_CONTRIB`, `MooCoreKernel(use_hv_contrib=...)` and
  `ProfileResult.memory_mb` (#180, #183).

- The `research` extra and the Experimental third-party baselines
  (`--include-external`, `--external-problem-source`, `pymoo_nsga2`,
  `jmetalpy_nsga2`, `pygmo_nsga2`, `vamos.experiment.external`), and the unused
  `vamos_contrib` package (#268).

### Fixed

#### Corrections that change results

Unless stated otherwise, every run that uses the corrected component changes.

- AGE-MOEA uses PlatEMO's tournament and truncation and now matches jMetal 7.9
  (#142).
- IBEA normalizes objectives for the epsilon indicator, as adaptive IBEA does
  (#115).
- MOEA/D replaces neighbours in random order, and resumes from checkpoints
  exactly (#176, #198).
- NSGA-III, the `ref_dirs` archive and `top_k(method="reference_directions")`
  use the complete Das-Dennis lattice; the truncated one lost an extreme
  direction. Two-objective NSGA-III and RVEA defaults use `pop_size - 1`
  divisions (#130).
- RVEA keeps one survivor per occupied vector and draws parents by permutation,
  so populations can be smaller than `pop_size` (#178).
- SMPSO uses jMetal's coefficients, personal-best rule and leader insertion,
  and returns its leaders archive by default from `optimize`, studies and
  `vamos tune` (#163, #195).
- SMS-EMOA keeps a user reference `vector` fixed and counts a generation as
  `pop_size` children (#193, #228).
- SPEA2 uses the truncation, filling and mating of Zitzler et al. (2001), and
  returns only non-dominated members (#151).
- NSGA-III and SMS-EMOA offer every evaluated offspring to the external archive
  (#228).
- Crowding distance skips constant objectives; larger tournaments keep the best
  rank with NaN crowding; MooCore survival no longer overwrites earlier results
  (#180, #264).
- Every algorithm notifies generation 0, which `hv_convergence` and callbacks
  now see (#196).
- NSGA-II immigration and the `obl` initializer count their evaluations, and
  `obl` prefers feasible candidates (#170, #205).
- `pcx`, `undx`, `simplex`, `linked_polynomial` and `power_law` follow their
  published definitions (#136, #156).
- The `insert` and `scramble` mutations, `GradientRepair`, `ReflectRepair` and
  `WrappingRepair` at infinity, and the `scatter` initializer follow their
  definitions (#263).
- Operator overrides keep the default operator's other parameters, such as
  MOEA/D's `cr` (#184).
- CEC2009 UF3 searches `[0, 1]^n`, and UF9 uses the CEC2009 squared distance
  (#104, #131).
- LSMOP1–4 use the linear linkage and LSMOP9 the normalization of Cheng et al.
  (2017) (#133).
- RWA7 and RWA8 use the normalized domain, and RE24 and RE25 the reference
  domains (#132, #140).
- Regenerated fronts (ZDT, DTLZ, WFG1–2, LSMOP9, C1-DTLZ3, UF6, UF9, DC2-DTLZ,
  RE, RWA3, RWA9, RWA10) change IGD, IGD+, epsilon and normalized HV
  (#140, #157).
- Automatic reference fronts match the number of objectives, and ZDT6 and ZDT3
  fronts are exact (#168, #216).
- `front()`, `best()` and `top_k()` rank feasible solutions first, and archive
  results keep their constraints; `top_k()` defaults to `source="auto"`
  (#148, #216).
- Without MooCore, HV pruning and greedy HV selection use exact contributions;
  HV pruning with three or more objectives needs MooCore (#134, #187).
- `knn` pruning uses SPEA2's truncation, and the archive hook no longer
  re-offers pruned rows (#151, #243).
- `knee_point_scores` picks the knee on the ideal side of the chord (#137), and
  `top_k(method="kmeans")` is deterministic (#265).
- HV termination uses the user's fixed reference point, and `--hv-threshold`
  and `hv_convergence` a fixed near-nadir one (#129, #164).
- `--nsga3-*` options, algorithm-block fields and partial `stopping` or
  `archive` overrides reach the run (#159, #169, #202).
- `vamos bench` and `vamos ablation` use per-problem, feasible-only references,
  rank-sum tests and one orientation per indicator, and ablation variants apply
  their overrides (#125, #126, #147, #149).
- The Nemenyi critical difference uses the right critical value; Studio counts
  infeasible runs as the worst IGD+ and merges only feasible non-dominated
  fronts (#123, #124, #165).
- `vamos profile` warms up, repeats timings and uses a problem-scaled HV
  reference (#183).
- Tuning: racing returns a survivor; elitist restarts work; SMAC3 and BOHB
  budgets, `max_trials` and incumbents are right; Optuna prunes early; failures
  get the failure score; `best_score` is the returned configuration's
  (#127, #128, #138, #155, #208, #236).
- Provenance: wheels inside Git projects, editable installs, packaged data,
  user problems (`custom_python`), re-saved results and CLI requests are
  recorded correctly, which changes their task IDs and verification
  (#145, #166, #188).

#### Other fixes

- Algorithms: encoding-aware defaults (22 of 33 combinations failed),
  `default(pop_size=None)`, `spx`, `oxd` and `"1/n"` everywhere, `tell()`
  validation and HV result, user-callback errors, genealogy, JSON round-trips,
  plugin collisions (#152, #158, #162, #167, #196, #212, #235, #248, #254).
- Problems and evaluation: problems without `n_constraints` in the CLI,
  `make_problem` errors, model-training errors, the multiprocessing pool and
  `timeout`, Dask addresses and errors (#135, #153, #179, #210, #234).
- Studies and artifacts: crash-safe study writes, sanitized failure causes
  without retrying deterministic failures, typed resource limits and column
  checks, stale locks and Windows path lengths (#161, #171, #182, #194, #261).
- Command line: RVEA partitions, failed runs in a series, output collisions,
  `create-problem`, `study summarize`, `bench` inputs and `--only-report`,
  ablation folders, warnings, hints and logs
  (#144, #147, #153, #172, #173, #197, #199, #249).
- Analysis, Studio and Assist: plot axes and labels, `explore_result_front`
  hover data, integer Batch Comparison and replay, one runner per study,
  Problem Builder scripts and LLM drafts, assist folder safety
  (#165, #174, #185, #206, #209).
- Tuning and documentation: MOEA/D with three or more objectives, `bohb_optuna`
  seeds, resumed Optuna budgets, `--smoke`, and corrected archive, DC-DTLZ and
  RE22 notes (#140, #193, #214, #216, #230, #236).

- The C-DTLZ problems accept as many variables as objectives, as jMetal and
  the STEP suite do (#269).

- `vamos --config` rejects an `algorithm`, `engine`, `eval_strategy`,
  `external_archive_pruning`, `problem_set` or `experiment` that the
  command-line option does not accept, also with `--validate-config`, with
  exit code 2; an unknown `algorithm` ran nothing and exited with 0 (#270).
- Built-in problems create `out["F"]` when the caller has not allocated it
  (#271).
- `vamos zoo` and `vamos check` report unknown problems and failures, and
  derived tables warn about indicators skipped without moocore (#273).
- `mixed_design` clips categories instead of wrapping them (#274).
- Studio opens runs with 64-bit seeds, uses the chosen significance level for
  the Nemenyi difference, searches studies in the background, and keeps
  Matplotlib's backend; `reduce_objectives` no longer depends on units (#276).

## [1.1.0] - 2026-10-23

### Added

- A Studio **Statistical Comparison** page: per-problem Mann-Whitney tests
  against a pivot algorithm with Holm or Benjamini-Hochberg correction and
  Vargha-Delaney A12 effect sizes, Friedman average ranks with a Nemenyi
  critical-difference diagram and Holm post-hoc tests, distributions, median
  fronts, empirical attainment surfaces, runtimes, and LaTeX, CSV, and SAES
  exports, for hypervolume and, where a reference front exists, IGD+.
- A Studio **Problems & Algorithms** page lists the registered problems with
  their encoding, dimensions and shipped reference fronts, and the configurable
  parameters of each algorithm with their VAMOS defaults, and opens either in
  Run Experiment.
- Studio's sidebar shows the VAMOS and Python versions, the installed kernel
  backends, and which optional extras are installed.
- Explore Results filters fronts to feasible solutions and to objective ranges,
  and opens a stored run's settings in Run Experiment to run it again.
- Run Experiment lets you choose the number of variables and, where the
  problem allows it, the number of objectives.

### Changed

- Explicit `engine="auto"` now prefers loadable, JIT-enabled Numba for all nine
  built-in algorithms. Missing or incompatible optional installations fall back
  to NumPy before execution. The stable omitted-engine default remains NumPy;
  explicit backend requests and stored replay/study backends never substitute.
- Canonical requested configurations retain an explicit `engine="auto"` while
  resolved configurations continue to store the effective backend. Schemas and
  optional compute requirements are unchanged.
- Studio's Batch Comparison creates a durable study for each batch and runs it
  in a background process that survives closing the browser or restarting
  Studio. The page checks the plan before creating the study, follows its
  progress with an estimate of the time left, stops, resumes and retries it,
  lists the batches and studies of the Studio folder, and opens a finished
  batch in Explore Results.
- Studio's Run Experiment and Problem Builder no longer block the Studio server
  while they run. Run Experiment shows its progress, generation, and front as
  the run advances. Both pages have a **Stop** button, and leaving a page stops
  its run.

### Fixed

- Studio stop requests address a unique worker token; workers exit themselves,
  so a reused process ID cannot target an unrelated process. Wildcard remote
  binds accept the computer's host names and addresses, and live runs record
  the final generation once.
- Preview timeouts retain their timeout diagnosis when the worker exits at the
  deadline or receives the operating system's CPU-limit signal; unrelated
  crashes before the deadline remain distinct worker errors.
- Stopping a Studio batch unwinds active file writes before acknowledging the
  stop, so temporary attempt files do not prevent loading and resuming it.
- The registered `cec2009_cf1` and `welded_beam` problems declare their
  constraints, so algorithms enforce them; they used to run as unconstrained
  problems. CF1 also stores its CEC2009 constraint with the VAMOS sign
  (`G <= 0` is feasible; it was inverted) and uses the CEC2009 domain
  `[0, 1]^n` instead of `[-1, 1]` for variables 2 to n.
- IBEA's constraint penalty raised the fitness of infeasible solutions, so its
  environmental selection removed feasible solutions first. Infeasible
  solutions are now removed first, in decreasing order of violation.
- IBEA with `indicator="hypervolume"` used the hypervolume-difference indicator
  with the opposite orientation, so it removed the solutions with the largest
  exclusive hypervolume first and kept dominated ones; on ZDT1 and DTLZ2 its
  final populations never reached the reference box. It now follows Zitzler and
  Künzli's `I_HD` with adaptive scaling, as jMetal does, and matches jMetal's
  IBEA on ZDT1, DTLZ2 and DTLZ1. Rerun hypervolume-based IBEA experiments from
  earlier versions.
- IBEA counted an exponential indicator contribution beyond the float64 range
  as zero, which made a solution dominated by a wide margin look best (with
  `kappa=0.05`, once another solution was better by more than about 35.5 in
  every objective). Selection then works in the log domain, recomputing each
  fitness after every removal and keeping feasible solutions ahead of
  infeasible ones, so overflow no longer changes which solutions survive; runs
  without overflow are unchanged.
- NSGA-III enforces constraints: its survival keeps feasible solutions before
  infeasible ones and its parent tournament ranks them first, instead of
  ranking objective values only.
- With `result_mode="non_dominated"`, NSGA-II, NSGA-III, MOEA/D, SMS-EMOA,
  IBEA and SPEA2 return the non-dominated feasible solutions whenever the final
  population has any, as AGE-MOEA, RVEA and SMPSO already did, instead of
  returning infeasible solutions that dominate feasible ones.
- `constraint_mode` rejects values other than `"feasibility"` and `"none"`.
  `"penalty"`, `"epsilon"` and any other value were accepted and behaved exactly
  like `"feasibility"` in every algorithm.
- SPEA2 runs with `constraint_mode="none"` on constrained problems instead of
  failing with an `IndexError` after the first generation.
- The model-based tuning backends `optuna`, `bohb_optuna`, `smac3` and `bohb`
  honor conditional parameters, as `random` and `racing` already did for a
  parameter's own conditions. They
  suggested every parameter, so trials recorded values that had no effect and
  SMAC3 and BOHB modelled inactive dimensions. They now sample a parameter
  only when its conditions hold, resolve parents first, and give SMAC3 and BOHB
  native ConfigSpace conditions; unsupported conditions, unknown parents and
  dependency cycles fail before sampling. In real-valued operator spaces
  `mutation_eta` is active only for polynomial mutations, so a seeded MOEA/D
  `random` or `racing` search proposes different candidates than 1.0.2.
- Native BOHB tuning starts without an unsupported `random_state` argument and
  sends plain Python values to its workers. Its configuration generator draws
  from a private stream derived from the tuning seed instead of NumPy's global
  state, so a single-worker search is reproducible and the caller's global
  random stream is left untouched.
- `random` and `racing` no longer return a parameter whose parent is inactive.
  They still draw every value in declaration order, so their seeded values do
  not change.
- Refresh the reviewed dependency set, the canonical mypy 2.4.0 environment,
  and its exact diagnostic baseline. Pair PyMdown 12.3 with mkdocstrings 1.0.8
  on Python 3.11+, retaining the compatible documentation pair on Python 3.10.
- NumPy's optional single-pair SBX and MOEA/D neighbourhood shortcuts tolerate
  unloadable Numba installations, so they do not defeat automatic fallback.
- `vamos studio` serves the Studio application again instead of an empty page,
  and honours `--study-dir`.
- Studio algorithm settings now apply to runs: the controls come from each
  algorithm's tuning configuration space for the problem encoding, only the
  fields you change are applied on top of the VAMOS default configuration, and
  every difference is listed before the run.
- Studio runs NSGA-III, RVEA, and MOEA/D with three or more objectives with the
  population size their reference directions require.
- The Problem Builder's full experiment runs the problem you defined, templates
  bring their bounds and constraints, and generated scripts include constraints
  and any customized configuration.
- Batch Comparison reports a normalized hypervolume instead of the largest
  first-objective value, lists every failed run, and exports CSV and LaTeX
  through the browser.
- Explore Results reports studies it cannot load instead of showing demo data,
  overlays fronts per problem for any number of objectives, and exports the
  ranking it displays.
- The Problem Builder API-key field is used for the OpenAI and Anthropic
  providers.
- Studio's **Run Experiment** page is reachable from the navigation.

## [1.0.2] - 2026-10-18

### Added

- With `engine="numba"`, the built-in SBX crossover and polynomial mutation
  operators use compiled arithmetic in every algorithm that builds them
  (NSGA-II, NSGA-III, MOEA/D, SMS-EMOA, SPEA2, IBEA, SMPSO turbulence,
  AGE-MOEA and RVEA). Results are bitwise identical to the NumPy operators.
- With `engine="numba"`, the iterative survival loops of AGE-MOEA (greedy
  diversity scores), SPEA2 (k-th-distance truncation), IBEA (indicator-based
  removal) and the crowding-distance archive (SMPSO leaders and crowding
  external archives) run as compiled kernels that reproduce the NumPy loops
  exactly, including first-index tie-breaking. Non-finite inputs keep the
  NumPy path.

### Changed

- The Numba kernel ranks populations with three or more objectives by
  sequential-search non-dominated sorting over a lexicographic presort, and
  NSGA-II survival computes crowding only for the front it truncates. Ranks,
  crowding and survivor order are unchanged.
- NSGA-II reuses the generation-end ranking of an unchanged population for the
  next parent selection, and constrained selection no longer computes an
  unconstrained ranking it then discards. Trajectories are unchanged.
- MOEA/D samples the parents of a single offspring without vectorized
  bookkeeping, builds genealogy parent indices only when genealogy is tracked,
  and, with `engine="numba"`, computes its differential-evolution children with
  a compiled kernel fed by the same random draws. Trajectories are unchanged.
- The documentation is reorganized into learning paths, adds fundamental,
  study-to-report and per-algorithm tutorials with recorded outputs, and
  lists what the Numba engine compiles for each algorithm.

### Fixed

- Single-mating-pair SBX, which uses compiled arithmetic whenever Numba is
  installed, now consumes random draws exactly like the NumPy implementation.
  Steady-state runs (MOEA/D, SMS-EMOA, steady-state NSGA-II) no longer depend
  on whether Numba is installed when parents are identical.
- `NumbaKernel.nsga2_survival` returns arrays owned by the caller. It used to
  return views of reusable buffers, so a later call with the same kernel (for
  example a second run of the same algorithm object) overwrote previously
  returned populations and results.
- `NumbaKernel.polynomial_mutation` reproduces NumPy for `eta == 1`, and
  `NumbaKernel.sbx_crossover` now uses compiled arithmetic instead of
  delegating to NumPy.
- The Numba binary tournament now draws tie-break coins exactly like the
  NumPy reference, one coin per fully tied tournament. Algorithms that use
  tournament selection (NSGA-II, NSGA-III, IBEA, AGE-MOEA, and SMS-EMOA with
  tournament selection) follow the same trajectory with `engine="numba"` and
  `engine="numpy"` for the same seed; Numba-engine runs therefore differ from
  VAMOS 1.0.1 runs.

## [1.0.1] - 2026-10-01

### Fixed

- NSGA-II now applies its configured steady-state mode, including the Numba
  path, instead of silently retaining generational behavior.
- SMPSO honors `result_mode` and the external result archive independently
  from its internal leader archive and swarm dynamics.
- AGE-MOEA and RVEA honor constraint handling during selection and survival.
- CLI tuning compares hypervolume from a consistent final-population source,
  checks constrained-algorithm support before starting, and separates persisted
  Optuna studies using the corrected scoring contract.
- The experimental Dask evaluation backend discovers an active client and
  preserves explicit failure and serial-fallback behavior.

### Changed

- Installation, troubleshooting, cookbook recipes, algorithm capabilities,
  problem descriptions, and MOEA/D and NSGA-III tutorials were checked and
  expanded; the documentation homepage includes real optimization results.
- Release preparation supports subsequent patch versions while preserving
  published annotated tags and validating one frozen set of distribution bytes
  through TestPyPI and PyPI.
- Canonical typing gates use the reviewed mypy 2.3.1 environment; CI actions
  and release tooling include the updates merged since 1.0.0.

### Removed

- The retired legacy multilingual documentation site under `/website/`, and
  the `mkdocs-static-i18n` dependency that only it used, from the `docs`,
  `dev`, and `all` extras.
- Internal audit pages from the published documentation, including the
  carried-forward 1.0.0 documentation archive.
- The architecture decision records (`docs/dev/adr/`) and their published
  Architecture Decisions section, including from the 1.0.0 documentation
  archive, whose links to them are removed. Their canonical rules are
  maintained in Architecture Health and the linked contracts.

## [1.0.0] - 2026-09-06

VAMOS 1.0.0 is the first official public release and the first compatibility
baseline. Earlier version strings and Git tags were internal pre-public
development markers; they are not prior public releases.

### Added

- A stable top-level Python API for optimization, built-in problems, and typed
  algorithm configuration objects.
- Nine built-in multi-objective algorithms: AGE-MOEA, IBEA, MOEA/D, NSGA-II,
  NSGA-III, RVEA, SMPSO, SMS-EMOA, and SPEA2.
- NumPy as the deterministic reference backend, with optional Numba kernel
  acceleration and MooCore indicator acceleration.
- A canonical `RunManifest` lifecycle through `save_result`, `load_run`,
  `load_result`, `verify_run`, and exact same-environment built-in `reproduce`.
- A canonical `StudyManifest` lifecycle through `StudySpec`, `plan_study`,
  `create_study`, `load_study`, and the `Study.run`, `inspect`, `summarize`,
  `cancel`, `resume`, and `retry` operations.
- Persisted failure policies, cooperative cancellation, interrupted-state
  reconciliation, bounded retry, `StudyReport`, and `StudySummary` projections.
- Stable CLI contracts for top-level optimization, run inspection,
  verification and replay, and durable study planning and execution.
- Guides for installation, first optimization, the run lifecycle, replay,
  durable studies, Studio's trust boundary, stability, and known limitations.
- Human contributor guidance and scoped `AGENTS.md` instructions for automated
  coding agents working within the repository architecture.

### Changed

- Package metadata, runtime version, citation data, documentation, built
  artifacts, and examples now derive from the single `1.0.0` release version.
- The public compatibility policy now distinguishes stable, experimental, and
  internal surfaces and defines the 1.x deprecation and security policies.
- Studio is explicitly experimental. It binds to loopback by default, requires
  an explicit remote-binding opt-in, and requires per-code-revision consent
  before reviewed Python is executed as trusted local code.

### Fixed

- Evaluation-budget, seed ownership, backend selection, and artifact integrity
  behavior are covered by focused compatibility and replay tests.
- Loading, inspection, and verification reject unsafe paths, unsafe NPZ data,
  malformed manifests, and excessive input before executing recorded code.
- Study planning and recovery preserve deterministic task identity and a
  single-writer journal across interruption, retry, and resume.

### Compatibility and known limitations

- Semantic-versioning commitments begin with this release. No reader or shim
  is provided for internal pre-public artifacts.
- Exact replay is limited to reconstructable built-in components in the same
  materially relevant environment and backend; it does not install missing
  dependencies or execute recorded custom Python.
- Durable study mutation is single-owner. Concurrent writers, distributed
  study execution, and cross-process cancellation are not supported in 1.0.0.
- Cross-backend bitwise equality is not promised. Optional dependencies and
  third-party integrations may have narrower platform support.
- Studio, tuning, visualization, provider integrations, plugin interfaces, and
  non-stable CLI commands remain experimental.

[Unreleased]: https://github.com/vamos-optimization/VAMOS/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v2.0.0
[1.6.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.6.0
[1.5.3]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.5.3
[1.5.2]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.5.2
[1.5.1]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.5.1
[1.5.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.5.0
[1.4.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.4.0
[1.3.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.3.0
[1.2.1]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.2.1
[1.2.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.2.0
[1.1.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.1.0
[1.0.2]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.0.2
[1.0.1]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.0.1
[1.0.0]: https://github.com/vamos-optimization/VAMOS/releases/tag/v1.0.0
