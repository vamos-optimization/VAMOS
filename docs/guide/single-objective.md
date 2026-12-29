---
description: Optimize one objective with VAMOS, read the best solution of the whole run, stop at a target or when the search stagnates, measure the gap to a known optimum, and keep the convergence trace.
---

# Optimize one objective

**Development after 1.6.0:** `optimize` records the best solution of a run with one objective, can stop at a target or when the search stagnates, and can keep how the best solution improved. Twelve algorithms are for one objective only. [DE](../algorithms/de.md), [SHADE](../algorithms/shade.md), [L-SHADE](../algorithms/lshade.md), [CMA-ES](../algorithms/cmaes.md) and [PSO](../algorithms/pso.md) are for real variables: DE runs with the parameters you give it, SHADE learns them during the run, L-SHADE also shrinks its population as the budget is spent, CMA-ES samples a normal distribution that learns how the variables depend on each other, and PSO moves a swarm whose particles learn from the best position of their neighbours. [GA](../algorithms/ga.md) is a genetic algorithm with operators for every encoding: real, integer, binary, permutation and mixed variables. [CRO](../algorithms/cro.md) takes the same operators and encodings, and its solutions fight for the squares of a reef; [CRO-SL](../algorithms/crosl.md) uses several operators at once and a local search, for real variables. [ILS](../algorithms/ils.md), [VNS](../algorithms/vns.md), [SA](../algorithms/sa.md) and [tabu search](../algorithms/tabu.md) are for permutations and binary variables, and follow one solution: ILS descends to a local optimum, changes it and descends again, VNS does the same with a change that grows until the solution improves, SA accepts worse solutions less and less often, and tabu search makes the best move that does not undo a recent one. These functions also work with the twelve multi-objective ones that accept one objective. `vamos.algorithms.objective_range(name)` gives the smallest and largest number of objectives of each one.

## Run and read the best solution

Give the problem its optimum when you know it, always with its source, and name the algorithm: `algorithm="auto"` needs at least two objectives.

```python
import numpy as np
from vamos import make_problem, optimize
from vamos.problems import KnownOptimum


def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)


problem = make_problem(
    rastrigin,
    n_var=5,
    n_obj=1,
    xl=-5.12,
    xu=5.12,
    vectorized=True,
    encoding="real",
    known_optimum=KnownOptimum(0.0, "analytical"),
)
result = optimize(problem, algorithm="de", max_evaluations=20000, pop_size=50, seed=1)

best = result.incumbent
print(best["value"], best["X"], best["feasible"], best["evaluations"])
print(result.optimum_gap)
```

`result.incumbent` is the best solution **of every evaluation**. `result.X` and `result.F` are the rows that the algorithm returns. The algorithms for one objective return one, their best solution. A multi-objective algorithm returns its population, which may not keep the best solution: PPS, for example, ignores the constraints during its push stage, so its final population can lose a feasible solution it evaluated. A solution is better with less constraint violation or, at equal violation, a lower objective, so an infeasible incumbent means that the run found no feasible solution. `best["evaluations"]` is the evaluation, counted from 1, that found it.

`result.optimum_gap` is the value of the incumbent minus the known optimum, or `None` without a known optimum or a feasible solution. Pass `proven=False` to `KnownOptimum` for a best known value that nobody has proved optimal; the gap is negative when the run improves it. A class derived from `vamos.Problem` sets the attribute `known_optimum`.

With several seeds, `StudyResult` aggregates these values by name:

```python
runs = optimize(problem, algorithm="de", max_evaluations=5000, pop_size=50, seed=[1, 2, 3])
print(runs.mean("incumbent.value"), runs.std("incumbent.value", ddof=1))
```

## Stop at the first of several criteria

`termination=("any", {...})` takes a mapping from each criterion to its value, and the first one met stops the run:

```python
result = optimize(
    problem,
    algorithm="de",
    pop_size=50,
    seed=1,
    termination=("any", {"max_evaluations": 50000, "target": 1e-8, "stagnation": 10000}),
)
print(result.meta["stopped_by"], result.data["evaluations"])
```

| Criterion | Value | The run stops |
| --- | --- | --- |
| `max_evaluations` | A count | At exactly that number of evaluations. |
| `n_gen` | A count | After that many generations of `pop_size` evaluations, the initial population included. ILS, SA, VNS and tabu search, which have no population, L-SHADE, whose population shrinks, CMA-ES, whose population grows at each restart, and PSO, which evaluates only the particles within the bounds, reject it. |
| `max_time` | Seconds | When the time has passed. The run is then [not reproducible](../reference/algorithms.md). |
| `hv` | `target_value` and `reference_point` | When the hypervolume reaches the target. |
| `target` | A number | When a feasible solution has an objective of at most that value. |
| `stagnation` | A count, or `{"evaluations": n, "min_improvement": d}` | After `n` evaluations without a better solution. With `min_improvement`, smaller improvements of the objective do not count. |

- `target` and `stagnation` need one objective. The others combine with any number of objectives.
- One of `max_evaluations`, `n_gen` and `max_time` is required, so that the run always ends.
- The target, the stagnation and the time are checked after each generation, so the run ends with the generation that met them. ILS, VNS, SA and tabu search also check them inside a generation, which can be long. The incumbent and the trace still give the exact evaluation.
- `result.meta["stopped_by"]` names the criterion that stopped the run, or `callback` when your live callback did. The saved run keeps it in `outcome.termination_reason`.

A run without `max_time` is as reproducible as one with a fixed budget.

## Keep the convergence trace

`trace=True` keeps every improvement of the incumbent. It does not change the run.

```python
result = optimize(problem, algorithm="de", max_evaluations=20000, pop_size=50, seed=1, trace=True)

trace = result.trace
print(len(trace), trace.n_evaluations)
print(trace.value_at(5000))
print(trace.evaluations_to(1.0))
```

`trace.evaluations`, `trace.objective` and `trace.violation` have one entry per improvement. Between two of them the incumbent does not change, so the trace gives the best value after any number of evaluations: `value_at(n)`, `inf` while no solution is feasible. `evaluations_to(target)` is the number of evaluations that reached a target, or `None`.

[`save_result`](run-artifacts.md) writes the incumbent with the results and, only when you asked for it, the trace to a fourth file, `trace.json`. `load_result` restores both, and exact replay compares them. The trace counts evaluations, not time.

## Tune an algorithm

[`vamos tune`](../topics/tuning.md) looks for the configuration of an algorithm that gives the **best objective value** on your problems, with a budget of runs:

```bash
vamos tune --algorithm de --problem rastrigin --n-var 10 --pop-size 50 --budget 5000 --tune-budget 200 --n-seeds 5 --backend racing
```

Every algorithm of this page has a [tuning space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for each encoding that it takes. The algorithms with several objectives that also run with one, such as NSGA-II, need `--n-obj 1`.

## Limits

- The incumbent comes from `vamos.optimize` and from the command line, which has neither the trace nor the criteria of this page. Driving an algorithm yourself with `ask` and `tell` does not record it.
- Studies stop at an evaluation budget and do not keep traces.
- Studio compares fronts, so it offers neither these algorithms nor problems with one objective.
- VAMOS 1.6.0 and earlier cannot load the results of a saved single-objective run that has an incumbent. Runs with several objectives do not change.
