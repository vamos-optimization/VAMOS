---
description: 'GA, a genetic algorithm for one objective with the operators of VAMOS for real, integer, binary, permutation and mixed variables: selection, elitist, generational and steady-state replacement, constraints with the rule of Deb (2000), and its agreement with the results of that paper.'
---

# GA

**GA**, a *genetic algorithm*, optimizes **one objective** with a population that improves by **selection, crossover and mutation**. It takes the operators of VAMOS for **every encoding**: real, integer, binary, permutation and mixed variables. Solutions compare with the feasibility rule that Deb proposed for genetic algorithms in 2000 [1].

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** With the operators of Deb's paper, the algorithm [repeats the results that it publishes](#agreement-with-the-published-results). For several objectives, see [NSGA-II](nsgaii.md).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/ga.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **Rastrigin** function with 30 variables, the default configuration, **100,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import GAConfig

result = optimize(
    "rastrigin",
    algorithm="ga",
    algorithm_config=GAConfig.default(n_var=30),
    max_evaluations=100_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 100000 (1, 30)
print(result.data["generation"])  # 999
print(result.data["population"]["F"].shape)  # (100, 1)
print(result.optimum_gap < 0.05)  # True
```

The result is the best solution, less than 0.01 above the optimum, and `result.data["population"]` has the last population. `optimize(problem, algorithm="ga", max_evaluations=100_000)` takes the default operators for the encoding of any problem with one objective.

## How it works

Each generation:

1. **Selects the parents.** A tournament draws `size` different solutions and keeps the best one.
2. **Makes `offspring_size` children** with the crossover, the mutation and the repair, and evaluates them as one batch.
3. **Replaces the population**, in one of two ways.

| Part | Configuration field | Default |
| --- | --- | --- |
| population | `pop_size` | 100 |
| children of a generation | `offspring_size` | `pop_size` |
| parents | `selection` | `"tournament"` of `size` 2, or `"random"` |
| operators | `crossover`, `mutation` and `repair` | those of the encoding |
| replacement | `replacement` | `"plus"`, or `"generational"` |
| best parents that always stay in the generational replacement | `elites` | 1 |

This builder gives the default configuration for 30 real variables:

```python
from vamos.algorithms import GAConfig

config = (
    GAConfig.builder()
    .pop_size(100)
    .crossover("sbx", prob=0.9, eta=20.0)
    .mutation("pm", prob=1 / 30, eta=20.0)
    .selection("tournament", size=2)
    .replacement("plus")
    .build()
)
```

`GAConfig.default(encoding=...)` gives the operators of the other encodings: uniform crossover and bit-flip mutation for binary variables, order crossover and swap mutation for permutations, SBX and polynomial mutation with a step of at least 1 for integers, and the operator of each type for mixed variables. Any other [operator of the encoding](../foundations/intermediate/operators/overview.md) works too.

### Replacement

- **`"plus"`** keeps the `pop_size` best of parents and children. The best solution never gets lost. With the same operators and seed, it gives the population of NSGA-II with one objective, except when solutions tie.
- **`"generational"`** puts the children in the place of the worst parents, whether they are better or not. The `elites` best parents always stay. When there are more children than places, the best children enter.
- **`offspring_size=1`** makes a **steady-state** GA: each child can be a parent at once. It evaluates one solution at a time, so it is slower to run and gains nothing from evaluating in parallel.

This is the median distance to the optimum of 25 runs with 20,000 evaluations, a population of 100 and the default operators. The functions have 30 variables; for the tour and the assignments it is a percentage of the best known value.

| Problem | `"plus"` | `"plus"`, one child | `"generational"` |
| --- | ---: | ---: | ---: |
| `sphere` | 0.94 | 0.56 | 24 |
| `rosenbrock` | 159 | 112 | 832 |
| `rastrigin` | 1.6 | 1.3 | 20 |
| `ackley` | 0.24 | 0.20 | 2.1 |
| `griewank` | 0.82 | 0.50 | 1.2 |
| `schwefel226` | 595 | 950 | 789 |
| `tsp_kroa100` | 124% | 122% | 266% |
| `qap_tai20a` | 5.5% | 5.6% | 11% |
| `qap_tai30a` | 6.0% | 5.8% | 12% |

**That is why `"plus"` is the default.** The generational replacement is there to repeat the work that uses it.

### Constraints

A solution is better with less total violation or, at equal violation, with a lower objective. The rule decides both the tournaments and the replacement, and needs no penalty weight. `constraint_mode="none"` ignores the constraints.

## Budget

The initial population takes `pop_size` evaluations, and the budget must cover them. Budgets are exact: the last generation makes fewer children when fewer evaluations remain. `n_gen` counts `pop_size` evaluations for each generation, whatever `offspring_size` is, as in NSGA-II. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria).

You can drive GA from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

With `engine="numba"`, the tournaments and the operators that have a compiled version run compiled, and the run is the same, bit by bit. This is the processor time of an evaluation, in microseconds, on a laptop:

| Variables and operators | NumPy | Numba |
| --- | ---: | ---: |
| 30 real, SBX and polynomial | 6.1 | 2.9 |
| 30 integer, SBX and polynomial | 11.8 | 2.3 |
| A tour of 100 cities, `ox` and `swap` | 14.4 | 6.3 |
| A tour of 100 cities, `pmx` and `swap` | 28.3 | 6.4 |

The [table of the engines](../reference/algorithms.md#numba-engine-coverage) says which operators are compiled. The first run also compiles them, which takes about 4 seconds. `vamos tune --algorithm ga` searches the operators, the selection and the replacement in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for real variables; `ga_binary`, `ga_integer`, `ga_permutation` and `ga_mixed` are those of the other encodings. Studio does not offer GA.

**GA is a general baseline: use it for integer and mixed variables, or to compare operators.** For the other encodings, VAMOS has algorithms that get closer to the optimum. After 300,000 evaluations with 30 variables, the median distance to the optimum of 25 runs is 71 on `rosenbrock`, 0.0002 on `rastrigin` and 592 on `schwefel226`, and [L-SHADE](lshade.md) reaches the three optima. After 100,000 evaluations of `tsp_kroa100`, GA is 65% above the optimal tour and [ILS](ils.md) 4%.

## Agreement with the published results

Deb [1] runs a real-coded GA on constrained problems, 50 times each, and counts the runs that end within a percentage of the optimum. His algorithm is generational without elites, has a population of ten solutions per variable, and uses binary tournaments and SBX with probability 0.9 and distribution index 1. The rows of the paper **without niching and without mutation** can be compared, because VAMOS has neither his niching nor his mutation, whose index grows with the generations.

VAMOS ran them with `replacement="generational"`, `elites=0`, no mutation and seeds 0 to 199. The numbers are percentages of runs:

| Problem of the paper | Within | Paper | VAMOS, operators of the paper | VAMOS, its own operators |
| --- | ---: | ---: | ---: | ---: |
| 1, 50 generations | 1% | 58 | 62 | 22 |
| | 50% | 78 | 74 | 36 |
| 3 | 1% | 50 | 46 | 98 |
| | 20% | 88 | 86 | 100 |
| 4 | 5% | 16 | 14 | 28 |
| | 20% | 58 | 57 | 56 |
| 5 | 1% | 82 | 74 | 74 |
| | 2% | 88 | 90 | 90 |
| 6 | 1% | 36 | 31 | 12 |
| | 2% | 68 | 72 | 62 |
| 8 | 5% | 16 | 17 | 38 |
| | 20% | 56 | 64 | 92 |
| Welded beam, 500 generations | 10% | 8 | 10 | 0 |
| | 50% | 32 | 49 | 2 |

**With the operators of the paper, the algorithm agrees with it.** The largest difference, in the last row, is about twice the standard error of the paper's 50 runs. Problem 2, with 38 constraints, and problem 7, with equality constraints, were not run.

Those operators differ from those of VAMOS in two details, which matter in a GA without mutation:

- **The tournaments of the paper are drawn without replacement**, so every solution takes part in exactly two. In VAMOS, each tournament draws its solutions from the whole population, so some take part in none.
- **In the SBX of the paper, each child stays close to one parent in every variable.** The SBX of VAMOS, that of the public code of NSGA-II, gives each child the values close to one parent or to the other at random, which mixes the variables more.

The constraints are divided by their constants, as the paper says, although it only gives one example.

## References

[1] Deb, K. (2000). [An efficient constraint handling method for genetic algorithms](https://doi.org/10.1016/S0045-7825(99)00389-8). *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.
