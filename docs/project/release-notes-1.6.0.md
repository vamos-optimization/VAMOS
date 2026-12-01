# VAMOS 1.6.0 release notes

Released 2026-12-01.

VAMOS 1.6.0 is a minor release of [VAMOS 1.5.3](release-notes-1.5.3.md). It
makes stable the surfaces that tools built on VAMOS use: quality indicators,
reference fronts, archive subset selection, weight and reference vector files,
live callbacks and the parameter-space grammars, with the configuration that a
space's values give. Durable studies gain settings per problem, named
contenders, quality indicators of each run, and, as experimental features,
worker processes and cancellation from another process; a study now refuses a
second owner. MOEA/D, PPS and RVEA run the Riesz s-energy vectors for every
population that no Das-Dennis lattice has, instead of jMetal's packaged files
or an error, and MOEA/D's default population is 100 from four objectives. This
changes the results of those runs; read [which results change](#which-results-change)
before comparing results with those of earlier versions. The stable 1.x API,
the omitted-engine NumPy default, and the 1.0.0 run and study schemas remain
the compatibility baseline.

## Stable surfaces for tools built on VAMOS

These names were reachable only through the experimental `vamos.ux.api` or
internal modules. They are now part of the stable API; see
[indicators, vectors, live callbacks and parameter spaces](stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces)
in the stability policy and the new API reference pages.

- **`vamos.indicators`**, a new facade for the quality indicators:
  `get_indicator`, `available_indicators()`, `canonical_indicator_name`, the
  exact and approximate hypervolume (`HVIndicator`, `HVApproxIndicator`,
  `HV_APPROX_METHODS`), its contributions, IGD, IGD+, the additive and
  multiplicative epsilon, the average Hausdorff distance and `WHVRectIndicator`.
  `vamos.ux.api` keeps exporting the same objects.
- **`vamos.problems.reference_front(name, n_obj=None, *, source="vamos")`**
  returns a problem's packaged reference front as a `ReferenceFront`
  (`points`, `source`, `file`), from VAMOS's or jMetal's fronts.
- **`vamos.algorithms.select_subset(F, k, method)`** selects exactly the
  subset that an external archive's `final_selection` reports, for example to
  preview it during a run (`SUBSET_SELECTION_METHODS`).
- **`vamos.algorithms.read_vector_file(path, n_obj)`** and
  **`packaged_vector_files(n_obj)`** read and check a weight or reference
  vector file, and list the packaged ones by size.
- **`vamos.algorithms.config_from_values(space, values, ...)`** builds the
  algorithm configuration of a parameter space's values, given with the
  space's own parameter names and validated against it.
- **`vamos.LiveVisualization`**, the interface of
  `optimize(..., live_viz=...)`, and **`vamos.StoppableLiveVisualization`**,
  which adds the optional `should_stop()`. The stable payload is
  `stats["evals"]` and, with `live_callback_mode="population_archive"`,
  `stats["archive"]`.
- **`vamos.parameter_spaces`**, a new facade for the parameter-space grammars:
  `ParameterSpace`, `ParameterConfiguration`, `builtin_parameter_space`,
  `load_parameter_space`, the configuration readers and their errors. The
  model and the schemas `vamos.parameter-space` 1.0.0 and
  `vamos.parameter-configuration` 1.0.0 are stable; the contents of the
  built-in spaces are not.

## Studies: problems, contenders and indicators

- **Settings per problem.** An entry of `StudySpec.problems` can be an object
  with the problem's own `n_var`, `n_obj`, `problem_kwargs` and a `label`,
  such as `{"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5obj"}`, so one
  study holds ZDT1 and a three-objective DTLZ2, or DTLZ2 with three and five
  objectives. Summary rows name each entry with `problem_label`. A study of
  problem names plans to the same plan and task IDs as with VAMOS 1.5.3.
- **Named contenders.** `StudySpec.algorithms` can map a contender's name to
  `{"algorithm": ..., "config": {...}}` or to a configuration of a built-in
  parameter space, `{"algorithm": ..., "space": ..., "values": {...}}`, so one
  study compares several configurations of one algorithm, such as NSGA-II
  with SBX and with differential evolution, or a tuned configuration with the
  default. Each task's resolved spec records the configuration it runs.
  Summary rows, Studio, its comparison and its SAES export name each
  contender as given; `"auto"` is reserved for automatic selection.
- **Quality indicators of each run.**
  `StudySpec(indicators=["hv", "igd_plus"], reference_front="vamos")`
  computes `hv`, `igd`, `igd_plus`, `epsilon_additive`,
  `epsilon_multiplicative` or `avg_hausdorff` when each run succeeds, from the
  run's non-dominated feasible solutions, against the packaged `"vamos"` or
  `"jmetal"` reference front. The hypervolume reference point is the
  reference front's nadir plus 10% of its range, without normalization, as
  for the command line's hypervolume termination. The plan records the
  policy, the front's file and SHA-256 and the reference point; the values
  are stored with the study and `summarize()` reports them in each row's
  `metrics` and `indicators`. A problem without a packaged front, or a run
  without feasible solutions, gets a stated reason instead of a value.

`vamos study plan` and `vamos study create` read the new fields from the JSON
config. A study that uses none of them writes the same documents, plan and
task IDs as with VAMOS 1.5.3. See [settings per problem](../guide/studies.md#settings-per-problem),
[several configurations of one algorithm](../guide/studies.md#several-configurations-of-one-algorithm)
and [quality indicators of each run](../guide/studies.md#quality-indicators-of-each-run).

## Studies: one owner, worker processes and cancellation

- **One owner.** `run`, `resume` or `retry` on a study that another process
  runs raise `StudyLockedError` (command-line exit code 5) before any change.
  With VAMOS 1.5.3 a second process could run a task twice and stop with
  `EVENT_APPEND_COLLISION`.
- **Worker processes (experimental).** `Study.run/resume/retry(workers=N)`
  and `vamos study run/resume/retry --workers N` run up to N tasks at a time,
  each in a fresh interpreter. Task IDs, runs, results, indicators and summary
  rows equal those of a sequential run; only completion order, event order
  and timings differ. The calling script needs no `__main__` guard.
- **Cancellation from another process (experimental).** `Study.cancel()` on a
  study that another process runs records a durable request that the running
  process honors, and `vamos study cancel STUDY_DIR` does the same from the
  command line.
- **Recovery.** A killed or stalled worker's task is recovered by lease, and
  the journal records each takeover as a `lease_reclaimed` event. Loading a
  study while another process commits to it retries the read.

Without `workers`, a study runs sequentially in the calling process and writes
the stable 1.0.0 documents. See the
[study contract](../dev/study_manifest_contract.md).

## Reference and weight vectors

- **The Riesz s-energy set for every population without a lattice.** MOEA/D
  and PPS without weight options, and RVEA's default configuration, run the
  Riesz s-energy set of seed 0 (`method="riesz_energy"`, added in 1.5.3) for
  every population from the number of objectives to 5000 that no Das-Dennis
  lattice has. MOEA/D and PPS ran jMetal's packaged file of that size where
  VAMOS shipped one (`W3D_100.dat`, `W8D_156.dat`, ...) and failed otherwise;
  RVEA raised `ReferenceDirectionPopulationError`. The packaged files run only
  when `path=` names them. Two objectives, lattice sizes, NSGA-III, C-TAEA and
  every explicit vector option are unchanged.
- **The resolved configuration names the set**, `method="riesz_energy"` and
  `seed=0`, and `algorithm.resolution` its digest, so replay never chooses the
  vectors again.
- **MOEA/D's default population** without `pop_size` is 100 with the Riesz
  s-energy set from four objectives up, instead of the lattice of 6 divisions
  (84 to 5005 individuals with 4 to 10 objectives), so
  `optimize("dtlz2", algorithm="moead", n_obj=10, max_evaluations=1000)` runs.
  PPS's default keeps the paper's 300 subproblems, which now run with any
  number of objectives.
- **Tuning** runs a sampled MOEA/D, PPS or RVEA population as it is, and
  records RVEA's effective population. Studio lets MOEA/D, PPS and RVEA take
  their population.
- **The command line** builds MOEA/D's weights as `optimize` does, instead of
  reading the directory of packaged files; it no longer writes a generated
  lattice into the installation.
- **Repeated vectors.** Reading a vector file that repeats vectors gives a
  `RuntimeWarning` with the counts. jMetal's `W8D_156.dat` and `W10D_275.dat`,
  which VAMOS ships, repeat their axes. The algorithms reference lists which
  packaged files are lattices.

## Studio

The Compare page's SAES export is the single CSV that SAES 2 reads
(`algorithm, instance, metric, run_id, value, maximize`), replacing SAES 1's
results and metrics files. `run_id` is the run's seed, so runs pair up by seed
even when one failed. A run without a feasible solution keeps its HV row and
has no IGD+ row, since SAES requires finite values.

## Fixes

- **Reference front file names.** On Windows and macOS, the path of a
  packaged reference front named the file in the casing it was asked for
  (`zdt1.csv`) rather than its packaged name (`ZDT1.csv`). The file recorded
  by the hypervolume termination, `reference_front(...).file` and a study's
  indicator policy now name the packaged file on every platform.

## Which results change

- **MOEA/D, PPS and RVEA with three or more objectives and a population
  without a lattice.** They run the Riesz s-energy set of seed 0. Where VAMOS
  1.5.3 ran a packaged file (MOEA/D and PPS at 100 with three or four
  objectives, 500 with three, 1000 with five, 156 with eight, 275 with ten,
  and the other packaged sizes), the vectors and results differ. Where it
  failed (every other such population, and RVEA's default), the run now
  completes.
- **MOEA/D's default population** with four or more objectives is 100, and
  **PPS's** default is 300 with any number of objectives (it was 286, 210,
  252, 156 and 275 with 4, 5, 6, 8 and 10 objectives).
- **Tuning.** A sampled MOEA/D, PPS or RVEA population runs as sampled: 150
  with three objectives ran 136.
- **The command line's MOEA/D** at a lattice size computes the lattice, as
  `optimize` does, instead of reading the packaged file; at 91 individuals
  with three objectives the two differ by up to `1.1e-16` in some components.
- **Stored runs and studies.** A run or study task of VAMOS 1.5.3 that
  recorded a packaged file chosen without weight options is refused with
  `ResolvedSpecMismatchError` instead of being replayed with other vectors.
  Verify and replay it with VAMOS 1.5.3, or name the file with `path=`.
- **Everything else is unchanged.** Two objectives, lattice sizes, NSGA-III,
  C-TAEA and every explicit `path`, `divisions`, `inner_divisions` and
  `method` run the vectors and results of VAMOS 1.5.3.

## Compatibility

- VAMOS 1.5.3 cannot load a study that uses settings per problem, named
  contenders or indicators. It loads, inspects and summarizes a study without
  them, also one that VAMOS 1.6.0 ran with worker processes.
- `StudySpec` gains keyword-only fields after the frozen ones, and
  `StudySummaryRow` gains `problem_label`, `contender` and `indicators` with
  defaults.
- Studio's `vamos.ux.studio.comparison_export.saes_metrics_csv` is removed,
  and `saes_csv` writes SAES 2's columns (`SAES_COLUMNS`); Studio is
  experimental.

## Dependencies

The core and optional dependencies do not change.

## Known limitations

See [known limitations](known-limitations.md).
