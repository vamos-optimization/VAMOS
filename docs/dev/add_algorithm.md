# Adding an algorithm

Add an algorithm when VAMOS needs a new search/update lifecycle. A new crossover, mutation, repair, or numerical primitive belongs at its narrower extension boundary.

## Built-in workflow

1. Study `AlgorithmLike` in `src/vamos/engine/algorithm/registry.py` and the closest built-in package. The run method accepts a problem, termination, seed, evaluation strategy, and optional live visualization, and returns the current result mapping.
2. Implement the lifecycle under `src/vamos/engine/algorithm/<name>/`. Reuse shared builders/components without importing orchestration or CLI modules into `engine`.
3. Add a typed config under `src/vamos/engine/algorithm/config/` when the algorithm has a supported declarative configuration. Its serialized form must contain every choice needed by execution and exact replay.
4. Add a builder with the registry signature `(config_mapping, kernel) -> AlgorithmLike`, then register the canonical lower-case name in `_register_algorithms(...)` and `get_builtin_algorithm_names()`.
5. The command line and `vamos.optimize` build the algorithm from its `default()` configuration; `configure_algorithm` in `src/vamos/engine/algorithm/_block_config.py` applies the fields that a command-line block sets, and needs a change only for an option that is not a field of the configuration. Validate encoding, reference directions, population size, operator choices, and backend capability before entering the run loop. An algorithm that does not take every encoding names those it takes in `SUPPORTED_ENCODINGS` in `src/vamos/engine/algorithm/catalog.py`, which `vamos.optimize`, studies and the command line check before a run. **Development after 1.6.0:** they all run it through `prepare_run` in `src/vamos/experiment/algorithm_run.py`, and `GENEALOGY_ALGORITHMS`, the algorithms that accept `--track-genealogy`, are those whose configuration has a `track_genealogy` field.
6. Export a stable config through `vamos.algorithms` only if public callers need it. Update CLI/spec parsing, artifact reconstruction, and public API snapshots whenever the public/resolved configuration surface changes.
7. Add the name to every list of built-in algorithms; `tests/architecture/test_builtin_component_lists.py` keeps them equal:
   - `ENABLED_ALGORITHMS`, `ALGORITHM_MINIMUMS` and `_LABELS` in `src/vamos/engine/algorithm/catalog.py`;
   - `_register_algorithms(...)` and `get_builtin_algorithm_names()` in `src/vamos/engine/algorithm/registry.py`;
   - `_DEFAULT_FACTORIES` in `src/vamos/engine/algorithm/config/defaults.py`, which `vamos.optimize` and the command line use;
   - the fields of `VariationConfigs` in `src/vamos/experiment/_execution_support.py`, which the command line fills;
   - `BUILT_IN_ALGORITHMS` in `src/vamos/experiment/artifacts/component_support.py`, which run specifications and exact replay read.

The implementation must honor exact evaluation budgets and explicit seed/RNG ownership. It must not switch backends silently. Reference-direction algorithms must define and validate how direction count constrains population size.

Parse `termination` with `parse_termination(termination, name, pop_size)` from `src/vamos/engine/algorithm/components/termination.py`, so the algorithm accepts `max_evaluations`, `n_gen` and `hv` like the built-ins, and report `hv_reached` in the result. **Development after 1.6.0:** it also returns the budget of an `any` termination. Besides the `ask` and `tell` of `InteractiveAlgorithmProtocol` (`src/vamos/engine/algorithm/components/protocol.py`), give it `initialize`, `should_terminate` and `result`, as every built-in has: `tell` returns whether the HV target is reached, and `result` equals what `run` returns for the same seed.

**Development after 1.6.0:** evaluate every solution, the initial population included, through the `eval_strategy` the run receives, in evaluation order. A parallel backend serves only what goes through it, and `optimize` takes the best solution, the target, the stagnation and the trace of a single-objective run from there; `tests/engine/test_evaluation_backend_coverage.py` checks it for every algorithm. An algorithm that takes a limited number of objectives names the largest in `ALGORITHM_MAX_OBJECTIVES`, beside its minimum in `ALGORITHM_MINIMUMS`.

**Development after 1.6.0:** derive an algorithm for one objective from `SingleObjectiveAlgorithm` in `src/vamos/engine/algorithm/components/single_objective.py`. It has the run, the `ask` and `tell` loop, the budget, the hypervolume target and the live callback; the algorithm writes its first state, the solutions it proposes, what it does with their evaluation and its result. [DE](../algorithms/de.md) has a population, [L-SHADE](../algorithms/lshade.md) one that changes size, [CMA-ES](../algorithms/cmaes.md) a distribution that it samples, [PSO](../algorithms/pso.md) a swarm, [GA](../algorithms/ga.md) the operators of every encoding, [CRO](../algorithms/cro.md) a population with a different size in each step, [CRO-SL](../algorithms/crosl.md) several operators and a local search that evaluates one solution at a time, and [ILS](../algorithms/ils.md), [SA](../algorithms/sa.md), [VNS](../algorithms/vns.md) and [tabu search](../algorithms/tabu.md) follow one solution, so they derive from `TrajectoryAlgorithm`, in `trajectory.py` of the same folder, and move it with a `MoveSearch` ([evaluating a move](add_problem.md#evaluating-a-move-of-a-local-search)): `LocalSearch` descends, `MetropolisWalk` accepts random moves and `TabuSearch` makes the best one that its memory allows. An algorithm that changes a local optimum and descends again derives from `IteratedDescent`, in `iterated_descent.py`, as ILS and VNS do, and says how to change it and which one to go on from. Name its encodings in `SUPPORTED_ENCODINGS` and, when it has no population, itself in `POPULATION_FREE_ALGORITHMS`, in `src/vamos/engine/algorithm/catalog.py`. Compare two solutions with `better`, the feasibility rule, and end a study of a new algorithm with a comparison against published values.

Use `VariationPipeline` from `src/vamos/engine/variation/` for shared operator orchestration. If the algorithm exposes an external result archive, use `ExternalArchiveConfig` from `src/vamos/engine/archive/config.py`; experiment specifications contain only `archive.external`, parsed by `build_archive_cfg` in `src/vamos/engine/hooks/config_parse.py`.

## Package plugin workflow

External packages may expose a builder using the `vamos.algorithms` entry-point group. Discovery is lazy through `vamos.algorithms.available_algorithms()`, `resolve_algorithm(...)`, or explicit plugin discovery. A plugin is not automatically eligible for exact replay.

**Development after 1.6.0:** a run that gives no configuration passes the builder the mapping `pop_size`, `offspring_size`, `n_var`, `n_obj` and `encoding`, from `vamos.optimize` and from the command line alike. In VAMOS 1.x `optimize` left out `offspring_size` and `encoding`, so read the keys that you need and ignore the others.

```toml
[project.entry-points."vamos.algorithms"]
my_algorithm = "my_package.vamos_plugin:build_my_algorithm"
```

**VAMOS 1.2.0:** a plugin whose name is that of a built-in algorithm
(`nsgaii`, `moead`, and the others, in any case) is ignored with a
`RuntimeWarning`; VAMOS 1.1.0 ignored it silently. Setting the environment
variable `VAMOS_DISABLE_PLUGINS=1` stops the first use of the algorithm registry
(`optimize`, `available_algorithms()`, `resolve_algorithm(...)`) from loading
installed plugins, for example to rule a plugin out of a run;
`discover_algorithm_plugins()` still loads them when called. The VAMOS 1.0
compatibility snapshot lists only the built-in algorithms, whatever plugins are
installed.

## Required tests

- Registry name and builder resolution.
- Tiny exact-budget smoke with deterministic seed.
- Supported and rejected encodings.
- Config serialization/defaults and CLI/spec parsing when exposed.
- Backend parity/capability, warm start, hooks/observers, and reference directions where applicable.
- Replay reconstruction matrix when adding a supported built-in replay component.

Run:

```bash
python -m pytest -q tests/engine/test_algorithm_registry.py tests/engine/test_algorithms_smoke.py
python -m pytest -q tests/engine/test_algorithm_encodings.py tests/engine/test_algorithm_problem_matrix.py tests/engine/test_warm_start_algorithms.py
```

Add the focused algorithm tests and apply the full tier from `/AGENTS.md` before completion.

```agent-docs
path: src/vamos/engine/algorithm/registry.py
path: src/vamos/engine/algorithm/_block_config.py
path: src/vamos/engine/algorithm/catalog.py
path: src/vamos/experiment/algorithm_run.py
path: src/vamos/engine/algorithm/config
path: src/vamos/engine/variation
path: src/vamos/engine/archive/config.py
path: src/vamos/engine/hooks/config_parse.py
path: src/vamos/experiment/artifacts/reconstruction.py
path: src/vamos/algorithms.py
path: tests/engine/test_algorithm_registry.py
path: tests/engine/test_algorithms_smoke.py
path: tests/engine/test_algorithm_encodings.py
path: tests/engine/test_algorithm_problem_matrix.py
path: tests/engine/test_warm_start_algorithms.py
symbol: vamos.algorithms:available_algorithms
symbol: vamos.algorithms:resolve_algorithm
symbol: vamos.engine.algorithm.registry:AlgorithmLike
symbol: vamos.engine.algorithm.registry:AlgorithmBuilder
symbol: vamos.engine.variation:VariationPipeline
symbol: vamos.engine.archive.config:ExternalArchiveConfig
symbol: vamos.engine.hooks.config_parse:build_archive_cfg
command: python -m pytest -q tests/engine/test_algorithm_registry.py tests/engine/test_algorithms_smoke.py
command: python -m pytest -q tests/engine/test_algorithm_encodings.py tests/engine/test_algorithm_problem_matrix.py tests/engine/test_warm_start_algorithms.py
```
