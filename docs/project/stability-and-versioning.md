---
description: Which functions, commands, files and exceptions of VAMOS are stable, and what a new version can change.
---

# Stability and versioning

VAMOS 1.0.0 is the first official public release and the first compatibility
baseline. Earlier version strings, Git tags, artifacts, and undocumented APIs
were internal development markers and are not public compatibility contracts.

This document defines the surfaces covered by semantic versioning. The
machine-readable baseline is the enforcement companion to this policy.

**Development after 1.6.0:** VAMOS 2.0 starts a new baseline, under
`tests/compatibility/v2_0_0/`. The one of 1.0, which every 1.x release kept, is
in the Git tags of those releases. [Migrating to VAMOS 2.0](migrating-to-2.0.md)
lists what changes. The run and study artifacts of VAMOS 1.0.0 stay under
`tests/compatibility/v1_0_0/`, because VAMOS 2.0 reads them too.

## Stability labels

Every supported surface has one of three labels:

- **Stable** means that the compatibility rules in this document apply for the
  complete 1.x series.
- **Experimental** means that the feature is supported for evaluation but may
  change incompatibly in a minor release. Experimental status is stated in
  its documentation and help.
- **Internal** means that the implementation is not a public interface and has
  no compatibility guarantee.

An importable name is not automatically stable. A surface is stable only when
it is listed here and represented in the VAMOS 1.0 compatibility baseline.

**VAMOS 1.6.0:** a surface made stable after VAMOS 1.0, such as
`vamos.exceptions` (VAMOS 1.2.0) or the
[names added after 1.5.3](#indicators-vectors-live-callbacks-and-parameter-spaces),
is stable because this policy lists it with the release that made it stable;
the VAMOS 1.0 baseline does not represent it.

**VAMOS 1.3.0:** during 1.x, a stable function, method or class may
gain optional keyword-only arguments, so every call that worked keeps working.
The compatibility check accepts such an argument when it has a default and still
fails when a parameter is removed, renamed, reordered, changes kind or default,
or when a new argument is positional or has no default. `load_study` and
`create_study` are the first to use this (see [Studies](../guide/studies.md)).

## Stable Python API

The stable Python surface is exposed through `vamos`, `vamos.api`,
`vamos.algorithms`, `vamos.problems`, `vamos.run_artifacts`, and
`vamos.study_artifacts`. `vamos.api` exports the same stable names as `vamos`;
examples import from `vamos`. `vamos.ux.api` is an experimental facade.

These facades also export a few experimental names, which this policy does not
cover even though a stable facade exports them: `select_survivors` and
`EnvironmentalSelectionResult` (direct environmental selection),
`configure_logging` and `run_self_check` (development diagnostics) from `vamos`
and `vamos.api`, and `GenericAlgorithmConfig`, `discover_algorithm_plugins`,
and `resolve_algorithm` (custom and plugin algorithms) from `vamos.algorithms`.
Their docstrings say so.

**VAMOS 1.6.0:** `vamos.indicators` and `vamos.parameter_spaces`
are stable facades too, and `vamos`, `vamos.api`, `vamos.algorithms` and
`vamos.problems` gain stable names; see
[Indicators, vectors, live callbacks and parameter spaces](#indicators-vectors-live-callbacks-and-parameter-spaces).

**Development after 1.6.0:** `vamos.statistics` is a stable facade too; see
[Statistics](#statistics).

### Core optimization

The stable core consists of:

- `Problem`, `make_problem`, `make_problem_selection`, and
  `available_problem_names`;
- `optimize`;
- `OptimizationResult` and `StudyResult`;
- the documented problem classes exported by `vamos.problems`;
- the built-in algorithm configuration classes exported by
  `vamos.algorithms`;
- `available_algorithms`, `available_crossover_methods`, and
  `available_mutation_methods`;
- the `__version__` runtime version.

The stable built-in algorithm identifiers are `agemoea`, `ibea`, `moead`,
`nsgaii`, `nsgaiii`, `rvea`, `smpso`, `smsemoa`, and `spea2`. Their public
configuration fields are frozen in
`tests/compatibility/v2_0_0/stable_algorithm_configs.json`.

**VAMOS 1.2.0:** built-in algorithms may be added during 1.x; the
compatibility check accepts identifiers added after the frozen ones and still
fails when a 1.0 identifier disappears. `ccmo` and its `CCMOConfig` are the
first such addition, `ctaea` with its `CTAEAConfig` the second, `top` with
its `ToPConfig` the third and `cmoeams` with its `CMOEAMSConfig` the fourth.
Until a later release lists them here, they are not part of the stable surface,
although `vamos.algorithms` exports `CCMOConfig`, `CTAEAConfig`, `ToPConfig`
and `CMOEAMSConfig`. **VAMOS 1.5.3:** `pps` with its `PPSConfig` is the fifth, `paes` with its `PAESConfig` the sixth, `gde3` with its `GDE3Config` the seventh, and `pesa2` with its `PESA2Config` the eighth. **Development after 1.6.0:** `de` with its `DEConfig`, `ils` with its `ILSConfig`, `shade` with its `SHADEConfig`, `lshade` with its `LSHADEConfig`, `sa` with its `SAConfig`, `vns` with its `VNSConfig`, `tabu` with its `TabuConfig`, `cmaes` with its `CMAESConfig`, `pso` with its `PSOConfig`, `ga` with its `GAConfig`, `cro` with its `CROConfig` and `crosl` with its `CROSLConfig`, for one objective, are the ninth to the twentieth.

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

Omitting `engine` continues to select NumPy throughout 1.x. Explicit `auto`
opts into an environment-dependent acceleration heuristic; its coverage may
expand as built-in backends gain support. Persisted runs and created studies
retain their resolved engine and never reapply that heuristic for exact replay
or execution of an existing study plan. See the
[automatic engine policy](../reference/algorithms.md#automatic-engine-selection).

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
`environment.json`. A failed canonical run contains `manifest.json` and
`environment.json` and does not pretend to have numerical results. Relative,
root-confined artifact references and their integrity evidence are part of the
stable contract.

**Development after 1.6.0:** a run with one objective whose caller passed
`trace=True` also has `trace.json`. The other runs keep the three files. The
names that this adds (`optimize`'s `trace`, the `any` termination, the
`incumbent`, `trace` and `optimum_gap` of a result, `KnownOptimum`,
`TourLengthProblem`, `QuadraticAssignmentProblem`, `objective_range` and
`ObjectiveRange`) are not stable until a release lists them
here.

### Canonical single-owner study lifecycle

The stable study lifecycle consists of:

- `StudySpec`, `StudyLoadLimits`, and `StudyPlanReport`;
- `plan_study`, `create_study`, and `load_study`;
- `Study` and its documented `run`, `inspect`, `summarize`, `cancel`, `resume`,
  and `retry` methods;
- `StudyReport` and `StudySummary`.

Study mutation is single-owner in VAMOS 1.5.3. Do not run concurrent
`run`, `resume`, or `retry` operations against the same study. There is no
cross-process cancellation command. Inspection and summary are immutable,
data-only projections.

**VAMOS 1.6.0:** VAMOS enforces the single owner. While one
process runs, resumes, or retries a study, the same operation from another
process stops with `StudyLockedError`, a `StudyError` (exit code 5), before it changes a
canonical file. `run`, `resume`, and `retry` accept an optional `workers=N`
that runs up to N tasks at a time, each in a worker process of the owning
process, with the same results as a sequential run. `Study.cancel()` called
from another process records a durable cancellation request that the owner
honors. Inspection and summary remain immutable, data-only projections, and
reading a study while another process runs it is supported. The study
documents these operations write are the stable 1.0.0 documents, so a study
run with workers loads, inspects, resumes, and retries like any other. The
`workers` argument, the `--workers` option, the `vamos study cancel` command,
and the coordination protocol behind them (the operational `coordination/`
files, the lock and lease timings, and the point at which a running task is
cancelled) are experimental, so a minor release may change them; calls without
`workers` keep the stable sequential behavior.

**Development after 1.6.0:** `split_study` and `merge_study` in
`vamos.study_artifacts`, the `vamos study split` and `vamos study merge`
commands, and the `vamos.study_split` entry that they keep in the `metadata` of a
part are experimental. The parts and the merged study are studies written in the
stable 1.0.0 documents.

### Indicators, vectors, live callbacks and parameter spaces

**VAMOS 1.6.0:** tools built on VAMOS, such as VAMOS-Studio,
used internal or experimental modules for these surfaces. They are stable now:

- `vamos.indicators`, the quality indicators: `get_indicator`,
  `available_indicators`, `canonical_indicator_name`,
  `REFERENCE_POINT_INDICATORS`, `REFERENCE_FRONT_INDICATORS`,
  `HV_APPROX_METHODS`, `has_moocore`, `QualityIndicator`, `IndicatorResult`, and
  the classes `HVIndicator`, `HVContributionsIndicator`, `HVApproxIndicator`,
  `WHVRectIndicator`, `IGDIndicator`, `IGDPlusIndicator`,
  `EpsilonAdditiveIndicator`, `EpsilonMultiplicativeIndicator` and
  `AvgHausdorffIndicator`. They compute with MooCore, which the `compute` extra
  installs. The experimental `vamos.ux.api` keeps exporting `HVIndicator`,
  `HVApproxIndicator`, `HV_APPROX_METHODS` and `IndicatorResult`, the same
  objects; until now the exact hypervolume was not stable either.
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
  which lists the packaged ones; and `config_from_values(space, values, *,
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
  example). Each space's SHA-256, in its `identity`, identifies its content; a
  `ParameterConfiguration` records it, and `configuration_from_document` and
  `config_from_values` reject a configuration of another content.
  `config_from_values` reads only the space's own parameter names; the
  experimental tuning bridges also read earlier ones.

### Statistics

**Development after 1.6.0:** `vamos.statistics` has the functions that Studio,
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

**VAMOS 1.2.0:** the stable API raises errors of one hierarchy,
exported by `vamos.exceptions`. Catch them by class; their messages may change.

- `VAMOSError` is the base of every error below.
- `ConfigurationError` (also a `ValueError`) and its subclass
  `InvalidAlgorithmError` report invalid arguments and configurations.
- `ProblemError` and its subclasses `InvalidProblemError` (also a `KeyError`,
  the type an unknown problem name raised in VAMOS 1.1.0),
  `ProblemDimensionError`, and `BoundsError` report invalid problems.
- `OptimizationError` and its subclass `EvaluationError` report failures while
  a run executes.
- `ResultSelectionError` (also a `ValueError`) and its subclass
  `NoSolutionsError` report selections that a result cannot satisfy.
- `DependencyError` reports a missing optional dependency.
- `RunArtifactError` is the base of the errors of the run lifecycle, and
  `StudyError` the base of the errors of the study lifecycle. In VAMOS 1.1.0
  they derived only from `Exception`.

**Development after 1.6.0:** VAMOS 2.0 removes seven classes that VAMOS never
raised; see [Migrating to VAMOS 2.0](migrating-to-2.0.md#exceptions).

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
semantics are frozen in `tests/compatibility/v2_0_0/`. During 1.x, a stable
command may gain an optional argument or a JSON object may gain an additive
field, but existing valid invocations and fields retain their meaning. JSON
mode writes exactly one JSON document to stdout; diagnostics and warnings use
stderr.

Other commands, including `studio`, `tune`, `ablation`, `profile`,
`bench`, `zoo`, `quickstart`, `create-problem`, `summarize`, `open-results`,
and development diagnostics, are experimental unless a later stability policy
explicitly promotes them.

## Stable artifact schemas and envelopes

The first public artifact baseline uses:

- `vamos.run-manifest` schema `1.0.0`;
- `vamos.environment` schema `1.0.0`;
- the canonical study documents `vamos.study-spec`,
  `vamos.resolved-study-plan`, `vamos.study-manifest`, `vamos.study-task`,
  `vamos.study-attempt`, and `vamos.study-event`, all schema `1.0.0`;
- `vamos.study-report` and `vamos.study-summary`, schema `1.0.0`;
- `vamos.study-command-result`, schema `1.0.0`;
- run inspection, verification, replay, and command-error envelopes at
  envelope version `1`.

Future VAMOS 1.x releases must continue to load, verify where applicable, and
inspect valid public 1.0.0 run and study artifacts. A breaking artifact change
requires a new schema identity or version and a supported transition for
publicly released artifacts. Integrity hashes are tamper-detection evidence,
not authenticity signatures.

## Stable configuration

Documented fields of stable algorithm configuration classes and `StudySpec`
retain their names and meanings during 1.x. New optional fields and stricter
rejection of previously invalid input are compatible changes. Removing a
field, changing a default incompatibly, changing an identifier's meaning, or
accepting a different backend silently is a breaking change.

Undocumented provider, plugin, tuning, Studio, and internal configuration is
not covered by this promise.

**VAMOS 1.3.0:** `mutation_prob_factor` sets the mutation
probability to `factor / n_var` (at most 1) in MOEA/D, NSGA-III, SMS-EMOA,
SPEA2, AGE-MOEA and RVEA, as it already did in NSGA-II and IBEA; in VAMOS
1.2.0 those six algorithms ignored it. Five stable fields had no effect, and a
`FutureWarning` reported them when they were set.

**Development after 1.6.0:** VAMOS 2.0 removes those five and
`NSGAIIConfig.replacement_size`, which had no effect either; see
[configuration fields without effect](migrating-to-2.0.md#configuration-fields-without-effect).

## Experimental surface

The following remain experimental in VAMOS 1.6.0:

- Studio;
- plugin discovery and custom component interfaces without a frozen
  descriptor contract;
- tuning and racing APIs outside the stable facade;
- `vamos.ux.api`, statistical analysis, visualization, and MCDM helpers;
- direct environmental-selection helpers;
- optional third-party integrations without a compatibility contract;
- profiling, research, development, and the non-stable CLI commands listed
  above;
- multiprocess ownership, worker pools, and distributed study execution.

**VAMOS 1.6.0:** the worker processes of one study execution and
cross-process cancellation are implemented and experimental, as described under
[Canonical single-owner study lifecycle](#canonical-single-owner-study-lifecycle);
several processes still cannot share one execution, and distributed study
execution remains unsupported. **Development after 1.6.0:**
`vamos study split` divides a study into parts that run apart, each with one
owner, instead of sharing one.

**VAMOS 1.4.0:** the experimental `vamos.assist` package with the
`vamos assist` command, Studio's Problem Builder, and the `openai`,
`anthropic` and `gemini` extras are removed. VAMOS no longer calls an LLM
provider, and Studio no longer runs Python typed into it.

## Internal surface

Deep modules not exported through a documented stable facade are internal.
This includes filesystem transaction helpers, journal implementation,
checkpoint projection, schema decoders, internal registries, numerical helpers
not listed in the stable API, and test hooks. Documentation or source access to
an internal module does not create a compatibility promise.

## Semantic-versioning policy

VAMOS follows semantic versioning from 1.0.0 onward:

- patch releases fix defects without intentionally changing stable behavior;
- minor releases may add stable functionality and may change experimental
  functionality;
- incompatible changes to a stable Python API, CLI contract, configuration,
  or public artifact schema require a new major version, except for the
  scientific corrections and the security exception below.

## Scientific corrections

**VAMOS 1.2.0:** a built-in algorithm, operator, problem, or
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
through the rest of the 1.x series. Removal normally occurs only in a later
major release. Deprecation warnings identify the replacement and planned
major-version boundary. Compatibility aliases are not added for pre-1.0
internal prototypes.

## Security exception

A critical security fix may restrict or remove stable behavior before the next
major release when preserving it would expose users to material harm. The
release notes and security advisory must identify the exception, impact,
replacement where available, and affected versions.

## Python and operating-system support

VAMOS 1.6.0 supports only the Python versions and operating systems exercised
by the final hosted release matrix and declared in package metadata. Dropping
a supported Python version during 1.x requires advance documentation and a
minor release. Optional dependencies may have narrower platform support and
must fail clearly when unavailable.

**VAMOS 1.2.0:** CI tests Python 3.10 to 3.14 on Linux and
Python 3.12 to 3.14 on Windows and macOS, and the package metadata declares
Python 3.10 to 3.14. The metadata also declares the development status
"Production/Stable", which matches the commitments of this policy. VAMOS 1.1.0
declared Python 3.10 to 3.12 and the status "Beta".

**VAMOS 1.2.0:** Python 3.10 reached its end of life in October
2026. VAMOS 1.2.0 is the last minor release that supports it: VAMOS 1.3.0 will
require Python 3.11 or newer, and the 1.2 patch releases keep Python 3.10.

**VAMOS 1.3.0:** VAMOS requires Python 3.11 or newer
(`Requires-Python: >=3.11`), so pip does not install it on Python 3.10. CI
tests Python 3.11 to 3.14 on Linux and Python 3.12 to 3.14 on Windows and
macOS, and the package metadata declares Python 3.11 to 3.14.

## Support window

The newest 1.x release is the primary supported release. Valid public 1.0.0
artifacts remain loadable and inspectable throughout 1.x even when users are
asked to update to the newest patch or minor release. Security backports to an
older installer are made only when explicitly announced.

## Pre-1.0 development policy

Pre-1.0 development artifacts, internal version tags, undocumented APIs, and
prototype formats are unsupported. They do not receive readers, migrations,
aliases, or deprecation cycles. Git history and the external pre-public tag
archive preserve that development history without turning it into a runtime
compatibility burden.
