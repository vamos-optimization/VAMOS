---
description: 'VNS: variable neighbourhood search for one objective over permutations and binary variables, with k-opt shaking for tours, compiled 2-opt descents, exact budgets, its agreement with the published results of Hansen and Mladenović, and its distance to the optima of TSPLIB.'
---

# VNS

**Variable neighbourhood search** [1, 2] optimizes **one objective** by following **one solution**, as [ILS](ils.md) does: it changes a local optimum, repeats the local search from there, and keeps the better of the two. What it adds is **how much it changes it**. The change starts small, so that the search first looks near the best solution, and grows each time that this fails.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** VNS runs on permutations and on binary variables. It has no population: `optimize` rejects `pop_size` for it.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/vns.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Look for the shortest tour of the 100 cities of TSPLIB's **kroA100**, whose optimal length is 21282, with the default configuration, **20,000,000 evaluations**, **Numba** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import VNSConfig

result = optimize(
    "tsp_kroa100",
    algorithm="vns",
    algorithm_config=VNSConfig.default(),
    max_evaluations=20_000_000,
    engine="numba",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 20000000 (1, 100)
print(result.F[0, 0], result.optimum_gap)  # 21282.0 0.0
print(result.data["generation"], result.data["k"])  # 197 60
```

The run finds an optimal tour in 197 descents. The result is the best tour of the run, one row; `result.data["current"]` is the local optimum that the next iteration would change, and `result.data["k"]` the number of edges that it would replace. After the compilation of the first run, these twenty million evaluations take 0.2 seconds. Without Numba, use `engine="numpy"` and fewer evaluations: it gives the same runs, much more slowly.

## How it works

VNS evaluates one random solution and descends from it. Then, from `k = k_min`, each iteration:

1. **shakes** the current local optimum: it takes a random solution of its `k`-th neighbourhood;
2. **descends** from there until no move improves the solution;
3. **moves or not**: when the new local optimum is better, it becomes the current one and `k` goes back to `k_min`; when it is not, `k` grows by `k_step`. After `k_max`, `k` starts again at `k_min`.

| Option | Values |
| --- | --- |
| `neighborhood` | The moves of the descent. Permutations: `"two_opt"` reverses a part of the tour, `"swap"` exchanges two items and `"insertion"` moves one. Binary variables: `"bit_flip"` changes one bit. By default, the moves that [fit the problem](#the-default-moves). |
| `improvement` | `"best"` (default) evaluates the whole neighbourhood and makes its best move; `"first"` makes a move as soon as it improves. |
| `shaking` | Permutations: `"k_opt"`, the default with `"two_opt"`, replaces `k` edges of the closed tour, `"swap"` exchanges two random items `k` times and `"insertion"` moves a random item `k` times. Binary variables: `"bit_flip"` changes `k` random bits. The default with the other moves is the shaking of the same name. |
| `k_min` | The first `k`: 2 for `"k_opt"`, the fewest edges that a tour can replace, and 1 for the others. |
| `k_max` | The last `k`: the number of variables (`None`). |
| `k_step` | How much `k` grows (1). |

This is the default configuration for a tour:

```python
from vamos.algorithms import VNSConfig

config = VNSConfig.builder().neighborhood("two_opt").improvement("best").shaking("k_opt").k_min(2).k_max(None).k_step(1).build()
```

### The default moves

Without a `neighborhood`, VNS takes the moves that fit the problem:

- **For a tour of VAMOS**, 2-opt, with `k_opt`. It is the VNS that Hansen and Mladenović use for the travelling salesman problem, VNS-1 [2].
- **For another permutation**, the moves that the problem [evaluates from what they change](../dev/add_problem.md#evaluating-a-move-of-a-local-search), or swaps when it defines none.
- **For binary variables**, bit flips.

**Choose `"two_opt"` only for closed tours.** It never changes the first item, and neither does `"k_opt"`. A tour can start anywhere, so it loses nothing, but in an assignment or a sequence the first item would stay as the random initial solution has it, and the optimum would usually be out of reach. For a tour that your problem evaluates as a whole solution, do choose it: it finds shorter tours than swaps.

`VNSConfig().for_problem(problem)` returns the configuration that a run would take.

**A smaller `k_max` is usually better.** With `k_max` equal to the number of cities, most iterations change so many edges that they start almost from a random tour. With a [budget of hundreds of descents](#distance-to-the-published-optima), stopping at 10 edges and `improvement="first"` give shorter tours.

**Constraints** follow the feasibility rule, in the descent and in the decision to move: less total violation first, then a lower objective.

## Evaluations

**A move whose objective is computed counts as one evaluation, made or not.** Making a move already evaluated costs none. Budgets are exact, and a run may end inside a descent: the result is then the best solution seen.

A problem that [evaluates a move from what it changes](../dev/add_problem.md#evaluating-a-move-of-a-local-search), as `tsp_kroa100` and the other tours of one objective do for `two_opt`, has the whole descent compiled by the Numba engine. For the others, each move is evaluated as a whole solution. With the same moves and budget, both ways give the same run, up to the rounding of the objective.

VNS accepts `max_evaluations`, `max_time` and, in combination, `target` and `stagnation`. It rejects `n_gen`: an iteration takes as many evaluations as its descent needs. `result.data["generation"]` is the number of local optima reached, and a live callback gets the best solution after each one. The time limit, the other criteria and the callback's `should_stop` are also checked inside a descent: after each evaluation of a whole solution, or every 65,536 moves evaluated from what they change.

`vamos tune --algorithm vns_permutation` searches the moves, the improvement and the shaking in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for permutations, and `vns_binary` is that of bits. Studio does not offer VNS.

## Agreement with the paper

Hansen and Mladenović [2, Table 1] take random cities in a square of side 100, keep the best of two 2-opt descents from random tours, and give VNS-1 the time of both. These are the mean lengths of the same experiment here, with evaluations instead of time: 100 sets of cities for up to 300 of them, 50 for 400 and 25 for 500; the paper has 100 of each size. The sets are not the same, since the paper does not give its own.

| Cities | Two descents, paper | Two descents, VAMOS | VNS, paper | VNS, VAMOS | Improvement, paper | Improvement, VAMOS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 825.69 | 821.97 | 817.55 | 814.54 | 0.99 % | 0.90 % |
| 200 | 1156.98 | 1157.18 | 1143.19 | 1141.58 | 1.19 % | 1.35 % |
| 300 | 1409.24 | 1415.93 | 1398.16 | 1397.85 | 0.79 % | 1.28 % |
| 400 | 1623.60 | 1623.06 | 1602.59 | 1602.52 | 1.29 % | 1.27 % |
| 500 | 1812.08 | 1810.94 | 1794.59 | 1789.02 | 0.96 % | 1.21 % |

The lengths agree within 0.5 %. The descents use `improvement="best"`, which the paper does not mention: with `"first"`, two descents of 100 cities give 839.50, so its 2-opt made the best move too. That is why `"best"` is the default here.

## Distance to the published optima

The table has the mean distance to the optimum of 25 runs (seeds 1 to 25), and how many of them reach it, for TSPLIB's [five tours of 100 cities](../reference/problems.md#tours-of-one-objective). The last two columns have `improvement="first"` and `k_max=10`.

| Instance | Optimum | 20 million | Optimal runs | 100 million | Optimal runs | 20 million, `k_max=10` | Optimal runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tsp_kroa100` | 21282 | 0.22 % | 7/25 | 0.05 % | 16/25 | 0.01 % | 22/25 |
| `tsp_krob100` | 22141 | 0.51 % | 5/25 | 0.20 % | 11/25 | 0.14 % | 10/25 |
| `tsp_kroc100` | 20749 | 0.39 % | 7/25 | 0.17 % | 14/25 | 0.05 % | 22/25 |
| `tsp_krod100` | 21294 | 0.55 % | 5/25 | 0.25 % | 11/25 | 0.23 % | 7/25 |
| `tsp_kroe100` | 22068 | 0.52 % | 1/25 | 0.20 % | 6/25 | 0.33 % | 3/25 |

With those two options, VNS is as close to the optima as [ILS](ils.md#distance-to-the-published-optima) with the same budget.

## Where the papers leave a choice

- **The first solution** is random, and VNS descends from it before the first shaking. The `initializer` of the configuration can give another.
- **A random solution of the `k`-th neighbourhood** of a tour, for the paper, is one that differs from it in exactly `k` edges. `"k_opt"` cuts `k` edges, all the choices equally likely, and joins the parts in a random order, each in a random direction, until no edge cut comes back.
- **The last neighbourhood**, `k_max`, is also used. Read literally, the paper's "until `k = k_max`" leaves it out.
- **An improvement** must exceed the rounding of the objective (a relative 1e-12). The same tour written from another city adds its distances in another order; without this rule, the difference would take `k` back to `k_min`.
- **More than one neighbourhood in the descent**, variable neighbourhood descent [2], is not implemented.

## References

[1] Mladenović, N., and Hansen, P. (1997). [Variable neighborhood search](https://doi.org/10.1016/S0305-0548(97)00031-2). *Computers & Operations Research*, 24(11), 1097–1100.

[2] Hansen, P., and Mladenović, N. (2001). [Variable neighborhood search: principles and applications](https://doi.org/10.1016/S0377-2217(00)00100-4). *European Journal of Operational Research*, 130(3), 449–467.
