---
description: Which functions, commands, files and exceptions of VAMOS are stable, and what a new version can change.
---

# Stability and versioning

VAMOS follows semantic versioning. VAMOS 2.0.0 is the current compatibility
baseline: what this document calls stable stays compatible for the complete 2.x
series. VAMOS 1.0.0 was the first official public release; earlier version
strings, Git tags, artifacts, and undocumented APIs were internal development
markers and are not public compatibility contracts.

`tests/compatibility/v2_0_0/` holds the baseline in machine-readable form, and
the test suite compares every change with it. [Migrating to VAMOS 2.0](migrating-to-2.0.md)
lists what changes from 1.x. The baseline of 1.0, which every 1.x release kept,
is in the Git tags of those releases. The run and study artifacts of VAMOS 1.0.0
stay under `tests/compatibility/v1_0_0/`, because VAMOS 2.x reads them too.

## Stability labels

Every supported surface has one of three labels:

- **Stable** means that the compatibility rules in this document apply for the
  complete 2.x series.
- **Experimental** means that the feature is supported for evaluation but may
  change incompatibly in a minor release. Experimental status is stated in
  its documentation and help.
- **Internal** means that the implementation is not a public interface and has
  no compatibility guarantee.

An importable name is not automatically stable. A surface is stable only when
it is listed here and represented in the VAMOS 2.0 compatibility baseline. A
later 2.x release may make more surfaces stable; this policy then lists each one
with the release that made it stable.

During 2.x, a stable function, method or class may gain optional keyword-only
arguments, so every call that worked keeps working. The compatibility check
accepts such an argument when it has a default. It fails when a parameter is
removed, renamed or reordered, when its kind or default changes, and when a new
argument is positional or has no default.

## Stable Python API

The stable Python surface is exposed through these modules:

- `vamos`, and `vamos.api`, which exports the same stable names; examples import
  from `vamos`;
- `vamos.algorithms` and `vamos.problems`;
- `vamos.indicators`, `vamos.statistics` and `vamos.parameter_spaces`;
- `vamos.exceptions`;
- `vamos.run_artifacts` and `vamos.study_artifacts`.

### Names that are not stable

These modules also export names that this policy does not cover. They are
experimental, and a minor release may change them:

- `select_survivors` and `EnvironmentalSelectionResult`, direct environmental
  selection, and `configure_logging` and `run_self_check`, development
  diagnostics, from `vamos` and `vamos.api`;
- `GenericAlgorithmConfig`, `discover_algorithm_plugins`, and
  `resolve_algorithm`, for custom and plugin algorithms, from
  `vamos.algorithms`;
- from `vamos.algorithms`, the configuration classes of the
  [algorithms for one objective](#algorithms-for-one-objective): `DEConfig`,
  `SHADEConfig`, `LSHADEConfig`, `CMAESConfig`, `PSOConfig`, `GAConfig`,
  `CROConfig`, `CROSLConfig`, `ILSConfig`, `SAConfig`, `VNSConfig`, and
  `TabuConfig`;
- `objective_range` and `ObjectiveRange`, from `vamos.algorithms`, and
  `KnownOptimum`, `TourLengthProblem`, and `QuadraticAssignmentProblem`, from
  `vamos.problems`;
- `split_study` and `merge_study`, from `vamos.study_artifacts`.

### Core optimization

The stable core consists of:

- `Problem`, `make_problem`, `make_problem_selection`, and
  `available_problem_names`;
- `optimize`;
- `OptimizationResult` and `StudyResult`;
- the documented problem classes exported by `vamos.problems`;
- the configuration classes of the stable built-in algorithms, exported by
  `vamos.algorithms`;
- `available_algorithms`, `available_crossover_methods`, and
  `available_mutation_methods`;
- the `__version__` runtime version.

The stable built-in algorithms are `agemoea`, `ccmo`, `cmoeams`, `ctaea`, `gde3`,
`ibea`, `moead`, `nsgaii`, `nsgaiii`, `paes`, `pesa2`, `pps`, `rvea`, `smpso`,
`smsemoa`, `spea2`, and `top`. The identifiers, and the fields of the
configuration classes with their defaults, are frozen in
`tests/compatibility/v2_0_0/stable_algorithm_configs.json`. Eight of them are
stable since VAMOS 2.0: `ccmo`, `cmoeams`, `ctaea`, `gde3`, `paes`, `pesa2`,
`pps`, and `top`, with `CCMOConfig`, `CMOEAMSConfig`, `CTAEAConfig`,
`GDE3Config`, `PAESConfig`, `PESA2Config`, `PPSConfig`, and `ToPConfig`.

Built-in algorithms may be added during 2.x. A new one is experimental until this
policy lists it, and the compatibility check fails only when a stable one
disappears.

For these entry points:

- `max_evaluations` is a hard evaluation budget unless the selected algorithm
  documents a population-cardinality requirement that makes the requested
  value invalid;
- a supplied integer seed owns the stochastic path and produces deterministic
  same-environment behavior for the documented built-in implementation;
- an omitted seed is the fixed default seed 42, so repeating a call without a
  seed repeats the same run; `seed=None` draws a new seed before execution, and
  a canonical run persists the resolved integer;
- an explicitly requested unavailable backend fails rather than silently
  selecting another backend;
- `numpy` is the deterministic reference backend. Cross-backend bitwise
  equality is not promised.

Omitting `engine` selects NumPy throughout 2.x. Explicit `auto`
opts into an environment-dependent acceleration heuristic; its coverage may
expand as built-in backends gain support. Persisted runs and created studies
retain their resolved engine and never reapply that heuristic for exact replay
or execution of an existing study plan. See the
[automatic engine policy](../reference/algorithms.md#automatic-engine-selection).

#### Algorithms for one objective

`de`, `shade`, `lshade`, `cmaes`, `pso`, `ga`, `cro`, `crosl`, `ils`, `sa`, `vns`,
and `tabu` are new in VAMOS 2.0 and experimental, with their configuration classes. They stay
experimental at least until VAMOS 2.1. Until then a minor release may change
their options, their defaults and their results.

So are what they add to a run: `optimize`'s `trace`, the `any` termination, the
`incumbent`, `trace` and `optimum_gap` of a result, and the names of
[the list above](#names-that-are-not-stable).

### Canonical run lifecycle

The stable run lifecycle consists of:

- `save_result`;
- `load_run`;
- `load_result`;
- `verify_run`;
- `reproduce`;
- `StoredRun`, `RunManifest`, `LoadLimits`,
  `IncompleteRunMetadataError`, `CompatibilityReport`,
  `VerificationReport`, and `ReplayReport`.

Loading and verification are inert, data-only operations. `reproduce` is the
separate executable operation and supports exact replay only for reconstructable
built-in components in the same materially relevant environment and backend.

The successful run layout contains `manifest.json`, `result.npz`, and
`environment.json`. A run with one objective whose caller passed `trace=True`
also has the experimental `trace.json`. A failed canonical run contains
`manifest.json` and `environment.json` and does not pretend to have numerical
results. Relative, root-confined artifact references and their integrity evidence
are part of the stable contract.

### Canonical single-owner study lifecycle

The stable study lifecycle consists of:

- `StudySpec`, `StudyLoadLimits`, and `StudyPlanReport`;
- `plan_study`, `create_study`, and `load_study`;
- `Study` and its documented `run`, `inspect`, `summarize`, `cancel`, `resume`,
  and `retry` methods;
- `StudyReport` and `StudySummary`.

Study mutation is single-owner. While one process runs, resumes, or retries a
study, the same operation from another process stops with `StudyLockedError`, a
`StudyError` (exit code 5), before it changes a canonical file. Inspection and
summary are immutable, data-only projections, and reading a study while another
process runs it is supported.

These parts of the study lifecycle are experimental, so a minor release may change
them:

- `run`, `resume`, and `retry` with `workers=N`, and the `--workers` option, which
  run up to N tasks at a time, each in a worker process of the owning process, with
  the same results as a sequential run. Calls without `workers` keep the stable
  sequential behavior.
- `Study.cancel()` called from another process, and the `vamos study cancel`
  command, which record a durable cancellation request that the owner honors.
- The coordination protocol behind them: the operational `coordination/` files, the
  lock and lease timings, and the point at which a running task is cancelled.
- `split_study`, `merge_study`, the `vamos study split` and `vamos study merge`
  commands, and the `vamos.study_split` entry that they keep in the `metadata` of a
  part.

What they write are studies in the stable 1.0.0 documents: a study run with
workers, a part, and a merged study load, inspect, resume, and retry like any other.

### Indicators, vectors, live callbacks and parameter spaces

These surfaces serve the tools built on VAMOS, such as VAMOS-Studio. They are
stable since VAMOS 1.6.0:

- `vamos.indicators`, the quality indicators: `get_indicator`,
  `available_indicators`, `canonical_indicator_name`,
  `REFERENCE_POINT_INDICATORS`, `REFERENCE_FRONT_INDICATORS`,
  `HV_APPROX_METHODS`, `has_moocore`, `QualityIndicator`, `IndicatorResult`, and
  the classes `HVIndicator`, `HVContributionsIndicator`, `HVApproxIndicator`,
  `WHVRectIndicator`, `IGDIndicator`, `IGDPlusIndicator`,
  `EpsilonAdditiveIndicator`, `EpsilonMultiplicativeIndicator` and
  `AvgHausdorffIndicator`. They compute with MooCore, which the `compute` extra
  installs. The experimental `vamos.ux.api` exports `HVIndicator`,
  `HVApproxIndicator`, `HV_APPROX_METHODS` and `IndicatorResult` too, the same
  objects.
- `vamos.problems.reference_front(name, n_obj=None, *, source="vamos")`, which
  returns a `ReferenceFront` with the `points`, the `source` and the `file`
  read, or `None` when the problem has no front of that source and number of
  objectives, and `REFERENCE_FRONT_SOURCES`. The lookup rules are stable; a
  release may add packaged fronts.
- In `vamos.algorithms`: `select_subset(F, k, method, *, rng_seed=None,
  seed=None)` and `SUBSET_SELECTION_METHODS`, which select exactly the rows
  that `external_archive(final_selection=method, final_size=k)` reports when a
  run ends; `read_vector_file(path, n_obj)`, which reads and checks a weight or
  reference vector file as a run does, and `packaged_vector_files(n_obj)`,
  which lists the packaged ones; `moead_populations(n_obj, *, max_pop_size=1000)`,
  which lists the populations that MOEA/D runs without weight options (stable since
  VAMOS 2.0); and `config_from_values(space, values, *,
  n_obj=None, pop_size=None)`, which builds the algorithm configuration of a
  parameter space's values.
- In `vamos` and `vamos.api`: `LiveVisualization`, the interface of
  `optimize(..., live_viz=...)`, and `StoppableLiveVisualization`, which adds
  `should_stop()`. The stable contract is the methods and their parameters
  (`on_start(ctx)`, `on_generation(generation, F, X, stats)`,
  `on_end(final_F, final_stats)` and `should_stop()`), generation 0 as the
  evaluated initial population, `stats["evals"]` (the evaluations used so far)
  in every `on_generation` call, and `stats["archive"]`, the external archive as
  `{"X": ..., "F": ...}`, with `live_callback_mode="population_archive"` when
  the run has one. `stats` may gain keys, and the attributes of `ctx` are not
  covered. `should_stop` is optional: every built-in algorithm calls it at least
  after each generation it reports, and ends the run when it returns true.
- `vamos.parameter_spaces`, the parameter-space grammars: `ParameterSpace`,
  `Parameter`, `ParameterConfiguration`, `SpaceIdentity`, `ParameterSpaceError`,
  `builtin_parameter_space`, `builtin_parameter_space_names`, `configuration`,
  `default_configuration`, `configuration_from_command_line`,
  `configuration_from_document` and `load_parameter_space`, with the documented
  fields and methods of the classes, and the schemas `vamos.parameter-space`
  1.0.0 and `vamos.parameter-configuration` 1.0.0. The built-in spaces are not
  covered: which spaces exist, and their parameters, ranges and defaults, may
  change in any release (VAMOS 1.5.3 added constraint-handling options, for
  example, and VAMOS 2.0 changed the defaults of the integer ones). Each space's SHA-256, in its `identity`, identifies its content; a
  `ParameterConfiguration` records it, and `configuration_from_document` and
  `config_from_values` reject a configuration of another content.
  `config_from_values` reads only the space's own parameter names; the
  experimental tuning bridges also read earlier ones.

### Statistics

`vamos.statistics`, stable since VAMOS 2.0, has the functions that Studio,
`vamos bench` and `vamos tune` use to compare algorithms: the tests
`rank_sum_test`, `signed_rank_test` and `friedman`, the corrections `holm`,
`benjamini_hochberg` and `adjust_p_values`, the effect size `a12` and its label
`a12_magnitude`, the ranking functions `average_ranks` and
`nemenyi_critical_difference`, and `attainment_surface_2d`. The stable contract
is each function's arguments, what it returns and the method that
[Statistical methods](../reference/statistics.md) gives for it. The rank tests
compute with SciPy, so another SciPy version may change the last digits of a
p-value. The tools that report these numbers stay experimental.

### Exceptions

The stable API raises errors of one hierarchy, exported by `vamos.exceptions`. The
stable contract is the classes and what each one derives from, so catch them by
class; their messages and constructors may change.

- `VAMOSError` is the base of every error below.
- `ConfigurationError` (also a `ValueError`) and its subclass
  `InvalidAlgorithmError` report invalid arguments and configurations.
- `ProblemError` and its subclasses `InvalidProblemError` (also a `KeyError`),
  `ProblemDimensionError`, and `BoundsError` report invalid problems.
- `OptimizationError` and its subclass `EvaluationError` report failures while
  a run executes.
- `ResultSelectionError` (also a `ValueError`) and its subclass
  `NoSolutionsError` report selections that a result cannot satisfy.
- `DataError` and its subclass `InvalidResultsError` are base classes: they catch
  `ResultSelectionError`, which derives from them. VAMOS does not raise them
  directly.
- `DependencyError` reports a missing optional dependency.
- `RunArtifactError` is the base of the errors of the run lifecycle, and
  `StudyError` the base of the errors of the study lifecycle.

VAMOS 2.0 removed seven classes that VAMOS never raised; see
[Migrating to VAMOS 2.0](migrating-to-2.0.md#exceptions).

## Stable CLI

The stable command surface is:

- the documented top-level optimization invocation;
- `vamos results inspect`;
- `vamos results verify`;
- `vamos reproduce`;
- `vamos study plan`;
- `vamos study create`;
- `vamos study run`;
- `vamos study inspect`;
- `vamos study resume`;
- `vamos study retry`;
- `vamos study summarize`.

The command tree, documented argument names, JSON output shapes, and exit-code
semantics are frozen in `tests/compatibility/v2_0_0/`. During 2.x, a stable
command may gain an optional argument or a JSON object may gain an additive
field, but existing valid invocations and fields retain their meaning. JSON
mode writes exactly one JSON document to stdout; diagnostics and warnings use
stderr.

Other commands, including `study cancel`, `study split`, `study merge`, `studio`, `tune`, `ablation`, `profile`,
`bench`, `zoo`, `quickstart`, `create-problem`, `summarize`, `open-results`,
and development diagnostics, are experimental unless a later stability policy
explicitly promotes them.

## Stable artifact schemas and envelopes

The artifact baseline is the one of VAMOS 1.0.0:

- `vamos.run-manifest` schema `1.0.0`;
- `vamos.environment` schema `1.0.0`;
- the canonical study documents `vamos.study-spec`,
  `vamos.resolved-study-plan`, `vamos.study-manifest`, `vamos.study-task`,
  `vamos.study-attempt`, and `vamos.study-event`, all schema `1.0.0`;
- `vamos.study-report` and `vamos.study-summary`, schema `1.0.0`;
- `vamos.study-command-result`, schema `1.0.0`;
- run inspection, verification, replay, and command-error envelopes at
  envelope version `1`.

Every VAMOS 2.x release must load, verify where applicable, and inspect the valid
public run and study artifacts that VAMOS 1.x and earlier 2.x releases wrote. A breaking artifact change
requires a new schema identity or version and a supported transition for
publicly released artifacts. Integrity hashes are tamper-detection evidence,
not authenticity signatures.

## Stable configuration

Documented fields of stable algorithm configuration classes and `StudySpec`
retain their names and meanings during 2.x. New optional fields and stricter
rejection of previously invalid input are compatible changes. Removing a
field, changing a default incompatibly, changing an identifier's meaning, or
accepting a different backend silently is a breaking change.

Undocumented provider, plugin, tuning, Studio, and internal configuration is
not covered by this promise.

VAMOS 2.0 removed six fields that had no effect; see
[configuration fields without effect](migrating-to-2.0.md#configuration-fields-without-effect).

## Experimental surface

The following are experimental in VAMOS 2.0:

- the [algorithms for one objective](#algorithms-for-one-objective) and their
  configuration classes;
- Studio;
- plugin discovery and custom component interfaces without a frozen
  descriptor contract;
- tuning and racing APIs outside the stable facades;
- `vamos.ux.api`: analysis, visualization, and MCDM helpers;
- direct environmental-selection helpers;
- worker processes and cross-process cancellation of a study, and studies split
  into parts, as described under
  [Canonical single-owner study lifecycle](#canonical-single-owner-study-lifecycle);
- optional third-party integrations without a compatibility contract;
- profiling, research, development, and the non-stable CLI commands listed
  above.

Several processes cannot share one study, and distributed study execution is not
supported: `vamos study split` divides a study into parts that run apart, each with
one owner.

## Internal surface

Deep modules not exported through a documented stable facade are internal.
This includes filesystem transaction helpers, journal implementation,
checkpoint projection, schema decoders, internal registries, numerical helpers
not listed in the stable API, and test hooks. Documentation or source access to
an internal module does not create a compatibility promise.

## Semantic-versioning policy

VAMOS has followed semantic versioning since 1.0.0:

- patch releases fix defects without intentionally changing stable behavior;
- minor releases may add stable functionality and may change experimental
  functionality;
- incompatible changes to a stable Python API, CLI contract, configuration,
  or public artifact schema require a new major version, except for the
  scientific corrections and the security exception below.

## Scientific corrections

A built-in algorithm, operator, problem, or
indicator that departs from its published definition is a defect. Its fix
ships in a patch or minor release even when it changes numerical results, or
the default value of a stable signature, because results of the faulty
definition are not results of the published method. The changelog lists such a
fix as Fixed with a note on which results change and how, so that affected
experiments can be rerun. Two fixes in VAMOS 1.2.0 are examples:

- CEC2009 UF3 searches its published domain `[0, 1]^n` (pull request #104).
  VAMOS 1.1.0 searched `[-1, 1]` for every variable after the first, a
  different problem.
- IBEA defaults to `kappa=0.05`, the value of Zitzler and Künzli (2004),
  instead of 1.0, and normalizes the objectives before the epsilon indicator,
  as adaptive IBEA does (pull request #115).

Choices that the literature leaves open, such as a default population size,
are not corrections; changing them follows the rules for stable defaults.

## Deprecation policy

A stable API is documented as deprecated before removal and remains available
through the rest of its major series. Removal normally occurs only in a later
major release. Deprecation warnings identify the replacement and planned
major-version boundary. Compatibility aliases are not added for pre-1.0
internal prototypes.

## Security exception

A critical security fix may restrict or remove stable behavior before the next
major release when preserving it would expose users to material harm. The
release notes and security advisory must identify the exception, impact,
replacement where available, and affected versions.

## Python and operating-system support

VAMOS supports only the Python versions and operating systems exercised by the
final hosted release matrix and declared in package metadata. VAMOS 2.0 requires
Python 3.11 or newer (`Requires-Python: >=3.11`) and declares Python 3.11 to 3.14.
CI tests Python 3.11 to 3.14 on Linux and Python 3.12 to 3.14 on Windows for every
change, and Python 3.12 to 3.14 on macOS every week and before each release.

Dropping a supported Python version during 2.x requires advance documentation and a
minor release. Optional dependencies may have narrower platform support and
must fail clearly when unavailable.

## Support window

The newest 2.x release is the primary supported release. The valid public artifacts
of VAMOS 1.x remain loadable and inspectable throughout 2.x, even when users are
asked to update to the newest patch or minor release. Security backports to an
older release, VAMOS 1.6.0 included, are made only when explicitly announced.

## Pre-1.0 development policy

Pre-1.0 development artifacts, internal version tags, undocumented APIs, and
prototype formats are unsupported. They do not receive readers, migrations,
aliases, or deprecation cycles. Git history and the external pre-public tag
archive preserve that development history without turning it into a runtime
compatibility burden.
