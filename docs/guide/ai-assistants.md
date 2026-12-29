---
description: Write correct VAMOS code with an AI assistant, from a problem of your own to a fair experiment, with the equivalents in pymoo and jMetal and the JSON output of the command line.
search:
  boost: 2
---

# Write VAMOS code with an AI assistant

This page is for AI assistants that write programs with VAMOS, and for the people who check them. Its Python examples run as they are; copy one and change it. [`llms.txt`](https://vamos-optimization.org/llms.txt) lists the pages to read next. An assistant that changes VAMOS itself follows [`AGENTS.md`](https://github.com/vamos-optimization/VAMOS/blob/main/AGENTS.md) instead.

## Rules that avoid most mistakes

- Import only from the public modules: `vamos`, `vamos.algorithms`, `vamos.problems`, `vamos.indicators`, `vamos.statistics`, `vamos.parameter_spaces`, `vamos.run_artifacts`, `vamos.study_artifacts` and `vamos.exceptions`. The [stability policy](../project/stability-and-versioning.md) says what each one promises. `vamos.engine`, `vamos.foundation` and `vamos.experiment` are internal.
- VAMOS minimizes every objective. To maximize one, return its negative, and change the sign back when you report it.
- A constraint is satisfied when `g(x) <= 0`.
- Always write `pop_size`, `max_evaluations` and `seed`. Without them `optimize` uses quick defaults for a first look, such as 3000 evaluations on ZDT1, which are too few for results to publish.
- Do not guess a name. Ask the installed version:

```python
import vamos
from vamos import available_problem_names
from vamos.algorithms import available_algorithms, available_crossover_methods, available_mutation_methods

print(vamos.__version__)
print(available_algorithms())
print(available_problem_names())
print(available_crossover_methods("real"), available_mutation_methods("real"))
```

## A problem of your own, with constraints

A cantilever beam: choose its diameter and length to minimize its mass and its deflection, with limits on the stress and the deflection.

```python
import numpy as np

from vamos import make_problem, optimize


def deflection(diameter, length):  # mm, with a load of 1 kN and steel of 207 GPa
    return 64 * 1000 * length**3 / (3 * 207_000 * np.pi * diameter**4)


def objectives(x):
    diameter, length = x  # mm
    mass = 7.8e-6 * np.pi / 4 * diameter**2 * length  # kg
    return [mass, deflection(diameter, length)]


def constraints(x):
    diameter, length = x
    stress = 32 * 1000 * length / (np.pi * diameter**3)  # MPa
    return [stress - 300, deflection(diameter, length) - 5]


problem = make_problem(
    objectives,
    n_var=2,
    n_obj=2,
    bounds=[(10, 50), (200, 1000)],
    encoding="real",
    constraints=constraints,
    n_constraints=2,
)
result = optimize(problem, algorithm="nsgaii", pop_size=100, max_evaluations=10_000, engine="numpy", seed=1)

F, rows = result.front(return_indices=True)
X, G = result.X[rows], result.data["G"][rows]
print(len(F), "designs; all feasible:", bool((G <= 0).all()))
```

`make_problem` calls the functions with one solution. With `vectorized=True` it calls them with a matrix of `n` rows, and they return `n` rows, which is much faster with NumPy. `encoding` is `real`, `integer`, `binary`, `permutation` or `mixed`. Test the functions with solutions whose values you know before you spend the budget: [Solve your own problem](custom-problem.md) shows how.

## Choose and configure an algorithm

The [capability matrix](../reference/algorithms.md#capability-matrix) says which encodings, numbers of objectives and constraints each algorithm supports. A configuration comes from the class of its algorithm:

```python
from vamos import optimize
from vamos.algorithms import NSGAIIConfig

config = (
    NSGAIIConfig.builder()
    .pop_size(100)
    .crossover("sbx", prob=0.9, eta=20)
    .mutation("pm", prob="1/n", eta=20)
    .selection("tournament", size=2)
    .build()
)
result = optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=10_000, engine="numpy", seed=1)
print(result.front().shape)
```

The population goes in the configuration, and the name of the algorithm goes with it. `prob="1/n"` is one divided by the number of variables. The [configuration reference](../reference/api/algorithms/index.md) lists the methods of every builder.

## One objective

**Development after 1.6.0:** name an algorithm for one objective, such as `cmaes`, `de` or `ga`. `algorithm="auto"` needs two objectives.

```python
import numpy as np

from vamos import make_problem, optimize


def rosenbrock(X):
    return np.sum(100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, axis=1)


problem = make_problem(rosenbrock, n_var=5, n_obj=1, bounds=[(-5, 5)] * 5, encoding="real", vectorized=True)
result = optimize(problem, algorithm="cmaes", max_evaluations=20_000, engine="numpy", seed=1)
best = result.incumbent
print(best["value"], best["X"], best["feasible"])
```

Without `pop_size`, CMA-ES takes its population from the number of variables, as its authors advise; give `pop_size` to the others that have a population. [Optimize one objective](single-objective.md) covers targets, stagnation and convergence traces.

## Read the results

| Read | What it is |
| --- | --- |
| `result.X`, `result.F` | One row per returned solution: its variables and its objectives. They can be the whole population, dominated solutions included. |
| `result.data["G"]` | The constraint values of the same rows, for a problem with constraints. There is no `result.G`. |
| `result.front(return_indices=True)` | The objectives of the non-dominated feasible solutions, and their rows in `X`. Without a feasible one, it uses the least violated. |
| `result.incumbent` | With one objective, the best solution of all those evaluated. |
| `result.data["evaluations"]` | The evaluations used. |

`save_result(result, "results/run-1")` writes a run and `load_result("results/run-1")` reads it back: see [Run artifacts](run-artifacts.md). The front of a run approximates the Pareto front; do not call it the true one.

## Compare algorithms fairly

1. Give every algorithm the same `max_evaluations`. Do not compare by generations or by time alone.
2. State the population, the operators and their parameters. If you tune one algorithm, tune the others with the same effort.
3. Run every algorithm with several seeds, a few dozen to publish. Fix the number before you see any result, and report all the runs, also those that fail or find nothing feasible.
4. Choose the indicator before you look at the results, and use the same reference for every algorithm. **Never invent a reference front, a reference point or an optimum.** Take the front that VAMOS includes ([Reference fronts](../reference/api/reference-fronts.md)), or build one from all the runs together and say so.
5. Test the differences on each problem, correct the p-values for the number of tests, and give an effect size. A smaller mean alone shows nothing. [Comparing algorithms rigorously](../foundations/advanced/performance-assessment.md) explains why.

A study keeps the plan, the runs and their indicators on disk, and can resume after an interruption. The indicators need `pip install "vamos-optimization[compute]"`. **Development after 1.6.0:** `vamos.statistics` is new.

```python
import numpy as np

from vamos import StudySpec, create_study
from vamos.statistics import a12, holm, rank_sum_test

spec = StudySpec(
    problems=["zdt1", "zdt2"],
    algorithms=["nsgaii", "smsemoa"],
    seeds=list(range(5)),  # a quick example: a few dozen to publish
    max_evaluations=2_000,  # and a budget with which the algorithms converge
    pop_size=100,
    engine="numpy",
    indicators=["igd_plus"],
    reference_front="vamos",
)
summary = create_study(spec, output="studies/comparison").run().summarize()

igd = {}
for row in summary.rows:
    igd.setdefault((row.problem_label, row.contender), []).append(row.metrics["igd_plus"])

pairs = [(igd[problem, "nsgaii"], igd[problem, "smsemoa"]) for problem in ("zdt1", "zdt2")]
p_values = holm([rank_sum_test(a, b)[1] for a, b in pairs])
for problem, (a, b), p in zip(("zdt1", "zdt2"), pairs, p_values, strict=True):
    print(problem, np.median(a), np.median(b), f"p={p:.3g}", f"A12={a12(a, b, higher_is_better=False):.2f}")
```

`output` must be a new directory. `A12` above 0.5 favours the first algorithm. For three or more algorithms on several problems, use the Friedman test on one value per problem, such as the median: [Statistical methods](../reference/statistics.md). [Durable studies](studies.md) covers several configurations of one algorithm, workers and clusters.

## From pymoo and jMetal

| pymoo | jMetal | VAMOS |
| --- | --- | --- |
| `minimize(problem, NSGA2(pop_size=100), ("n_eval", 10000), seed=1)` | `new NSGAIIBuilder<>(problem, crossover, mutation, 100)`, `.setMaxEvaluations(10000)` | `optimize(problem, algorithm="nsgaii", pop_size=100, max_evaluations=10000, seed=1)` |
| `("n_gen", 100)` | `.setMaxEvaluations(...)`, always in evaluations | `termination=("n_gen", 100)` |
| `ElementwiseProblem`; `Problem` | `Problem<DoubleSolution>` | `make_problem(...)`; with `vectorized=True` |
| `out["G"] <= 0` is feasible | `constraints()[i] >= 0` is feasible: **change the sign** | `g(x) <= 0` is feasible |
| `SBX(prob=0.9, eta=15)` | `new SBXCrossover(0.9, 15.0)` | `.crossover("sbx", prob=0.9, eta=15)` |
| `PM(prob=1.0, prob_var=1/n, eta=20)` | `new PolynomialMutation(1.0 / n, 20.0)` | `.mutation("pm", prob="1/n", eta=20)` |
| `BitflipMutation(prob=1.0, prob_var=1/n)` | `new BitFlipMutation<>(1.0 / n)` | `.mutation("bitflip", prob="1/n")` |
| `NSGA2(n_offsprings=1)` | `.setOffspringPopulationSize(1)` | `.offspring_size(1)` |
| `result.F`: the non-dominated solutions | `algorithm.result()`: the non-dominated solutions with `NSGAII`, the whole population with `SMSEMOA` | `result.front()`: the non-dominated solutions with every algorithm |

- The `prob` of a mutation in VAMOS is the probability **of each variable**, as in jMetal. In pymoo it is that of each solution, 0.9 by default in `PM`, and `prob_var` is that of each variable.
- The names of the other libraries, such as `simulated_binary`, `eta_c` or `n_gen=100`, are not arguments of VAMOS.
- The same configuration gives comparable results in the three libraries, not equal ones: they draw random numbers in another order and differ in details. The [algorithm pages](../tutorials/index.md) say what each implementation follows.

## From VAMOS 1.x to 2.0

**Development after 1.6.0:** an assistant may know VAMOS 1.x. These changes affect its programs most:

- `NSGAIIConfig.replacement_size`, `NSGAIIIConfig.pop_size_auto` and `enforce_ref_dirs`, the `selection` of `SPEA2Config`, and the `track_genealogy` of AGE-MOEA and RVEA are gone. They had no effect: delete them.
- MOEA/D uses the Tchebycheff aggregation by default, and no longer PBI.
- `best("knee")` is an error: write `best("balanced_sum")` for the same solution.
- The command line saves the final population, dominated solutions included: call `front()`.

[Migrating to VAMOS 2.0](../project/migrating-to-2.0.md) has the whole list and what to write instead.

## The command line in JSON

With `--json`, these commands write one JSON document to standard output. Warnings go to standard error. Read `document_type` first, and use the exit code to know whether the command worked.

| Command | Read |
| --- | --- |
| `vamos study plan study.json --json` | `payload.task_count`, `payload.total_evaluation_budget`, `payload.warnings`. It writes and runs nothing. |
| `vamos study create study.json --output DIR --json` | `study_id`, `plan_id` |
| `vamos study run DIR --json` | `status`, and `payload.report.counts`, which has the tasks in each state |
| `vamos study inspect DIR --json` | The same report, without running anything |
| `vamos study summarize DIR --json` | `payload.summary.rows`, one per task: `problem_label`, `contender`, `seed`, `state`, `evaluations`, `metrics` |
| `vamos results inspect RUN --json` | `algorithm`, `problem`, `actual_evaluations`, `resolved_seed`, `replayability` |
| `vamos results verify RUN --json` | `artifact_integrity`, `effective_replayability`, `reasons` |

`study.json` holds the arguments of `StudySpec`:

```json
{
  "problems": ["zdt1", "zdt2"],
  "algorithms": ["nsgaii", "smsemoa"],
  "seeds": [0, 1, 2, 3, 4],
  "max_evaluations": 2000,
  "pop_size": 100,
  "engine": "numpy",
  "indicators": ["igd_plus"]
}
```

Every `vamos study` document also has `exit_code`, `errors` and `next_actions`. An error has a stable `reason`, such as `UNKNOWN_FIELD`, with what was `expected` and the `action` to take. The `vamos results` commands put it in `error`. The exit code is 0 when the command works, 2 for a wrong argument or configuration, 6 when some tasks of a study failed and 8 when it was cancelled; [CLI & Config](cli.md#canonical-run-commands-stable) describes the commands.
