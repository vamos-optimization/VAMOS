---
description: 'Tabu search for one objective over permutations and binary variables, with the random list sizes of Taillard (1991), compiled incremental moves, exact budgets, its agreement with the published results on the quadratic assignment problem, and its distance to known optima.'
---

# Tabu search

**Tabu search** [1] optimizes **one objective** by following **one solution**. Each iteration evaluates **every move** of its neighbourhood and makes the best one, even when it worsens the solution, so the search does not stop at a local optimum. A short-term **memory** keeps it from going back: what a move changed stays forbidden, *tabu*, for some iterations. This is the **robust** version of Taillard [2], which draws that number at random again and again.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** Tabu search runs on permutations and on binary variables. It has no population: `optimize` rejects `pop_size` for it.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/tabu.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Place 20 units in 20 locations at the lowest cost: QAPLIB's **tai20a**, a [quadratic assignment problem](../reference/problems.md#quadratic-assignment) whose optimal cost is 703482, with `swap` moves, **20,000,000 evaluations**, **Numba** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import TabuConfig

result = optimize(
    "qap_tai20a",
    algorithm="tabu",
    algorithm_config=TabuConfig.builder().neighborhood("swap").build(),
    max_evaluations=20_000_000,
    engine="numba",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 20000000 (1, 20)
print(result.F[0, 0], result.optimum_gap)  # 703482.0 0.0
print(result.data["moves"])  # 105263
```

The run finds an optimal assignment in 105,263 iterations of 190 moves. The result is the best solution of the run, one row; `result.data["current"]` is the solution that the search would go on from. After the compilation of the first run, these twenty million evaluations take 0.7 seconds. Without Numba, use `engine="numpy"` and fewer evaluations: it gives the same runs, much more slowly.

## How it works

Tabu search starts with a random solution. Each iteration:

1. **evaluates** every move of the neighbourhood;
2. **chooses** the best move that is not tabu, or a tabu one that gives a solution better than every one before, the **aspiration**;
3. **makes it**, whether or not it improves the solution, and remembers what it took away.

A move is **tabu** when it brings back two things that both left the solution within the last `s` iterations, the **tenure**:

| `neighborhood` | What the memory records | Tenure by default, for `n` variables |
| --- | --- | --- |
| `"two_opt"` | The two edges of the tour that the move replaces | `n / 4` to `n`, the list sizes of Glover for tours [1] |
| `"swap"` | The two items, each in its position | `0.9 n` to `1.1 n`, those of Taillard [2] |
| `"insertion"` | The item that moves, in its position | `0.9 n` to `1.1 n` |
| `"bit_flip"`, for binary variables | The bit, with its value | 5 to 12, those that Glover reports for other problems [1] |

The tenure is a random integer of that range, and changes every `2 * tenure_max` iterations. `tenure_min` and `tenure_max` set another range.

This is the default configuration for a tour:

```python
from vamos.algorithms import TabuConfig

config = TabuConfig.builder().neighborhood("two_opt").build()
```

**Without a `neighborhood`**, tabu search takes the moves that fit the problem: 2-opt for a tour of VAMOS, swaps for a quadratic assignment, bit flips for binary variables and, for another permutation, the moves that the problem [evaluates from what they change](../dev/add_problem.md#evaluating-a-move-of-a-local-search), or swaps when it defines none. `TabuConfig().for_problem(problem)` returns the configuration that a run would take.

**Choose `"two_opt"` only for closed tours.** It never changes the first item. A tour can start anywhere, so it loses nothing, but in an assignment or a sequence the first item would stay as the random initial solution has it, and the optimum would usually be out of reach. For a tour that your problem evaluates as a whole solution, do choose it: it finds shorter tours than swaps.

**Long runs may go round in circles.** The search is deterministic between two changes of the tenure, and a random tenure does not always break a cycle: after 20,000 iterations on `qap_tai17a`, 18 of 100 runs repeated the same solutions. Taillard's second aspiration avoids it: with `aspiration_age`, a move that puts both items where they have not been for that many iterations goes before the others, whatever its cost. With `5 n²`, 1445 there, 2 of 100 runs did. The paper uses it for very irregular flows and for its largest problems, from 30 units on, there with values from 3000 to 10000. Do not use it with `two_opt`, where it brings in every edge that the tour never had.

**Constraints** follow the feasibility rule, to choose a move and for the aspiration: less total violation first, then a lower objective.

## Evaluations

**A move whose objective is computed counts as one evaluation, made or not.** An iteration therefore costs as many evaluations as the neighbourhood has moves: 190 for `swap` with 20 items, 4850 for `two_opt` with 100 cities. Budgets are exact, and a run may end in the middle of a neighbourhood: the result is then the best solution seen.

A problem that [evaluates a move from what it changes](../dev/add_problem.md#evaluating-a-move-of-a-local-search) has the whole search compiled by the Numba engine. The quadratic assignment problem does it for `swap`, and the tours of one objective for `two_opt`. For the others, the neighbours are evaluated as whole solutions, up to 64 together. With the same moves and budget, both ways give the same run, up to the rounding of the objective.

Tabu search accepts `max_evaluations`, `max_time` and, in combination, `target` and `stagnation`. It rejects `n_gen`: `result.data["generation"]` counts the changes of the tenure, `result.data["moves"]` the iterations, and a live callback gets the best solution after each generation. The time limit, the other criteria and the callback's `should_stop` are also checked inside a generation: after each group of up to 64 whole solutions, or every 65,536 moves evaluated from what they change.

`vamos tune --algorithm tabu_permutation` searches the moves, the tenure and the aspiration in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for permutations, and `tabu_binary` is that of bits. Studio does not offer tabu search.

## Agreement with the paper

Taillard [2, Table 2] gives the mean percentage above the best known cost after 1000, `4 n` and `n²` iterations, from 30 random assignments for each size. VAMOS builds the same instances, since the paper has their generator. These are the means of 100 runs with `swap` moves and the default tenure:

| Units | 1000 iterations, paper | VAMOS | `4 n` iterations, paper | VAMOS | `n²` iterations, paper | VAMOS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.6 | 0.28 | 3.5 | 3.34 | 1.1 | 1.42 |
| 15 | 0.1 | 0.17 | 1.6 | 1.44 | 0.7 | 0.63 |
| 17 | 0.6 | 0.66 | 2.2 | 2.36 | 1.1 | 1.17 |
| 20 | 0.9 | 0.91 | 2.7 | 2.31 | 1.5 | 1.35 |
| 25 | 1.3 | 1.36 | 2.8 | 2.64 | 1.5 | 1.56 |
| 30 | 1.4 | 1.33 | 2.4 | 2.50 | 1.5 | 1.37 |
| 35 | 1.6 | 1.54 | 2.5 | 2.38 | 1.5 | 1.45 |

The iterations until the best known cost also agree [2, Table 3]. With the tenures of that table, the mean is 2027 for 15 units (100 runs) and 4351 for 17 (60 runs); the paper gives 2168 and 5020, and says that this number varies as much as its own mean.

## Distance to known optima

Mean distance to the best known cost of 25 runs of 5 million evaluations (seeds 1 to 25), and how many reach it, on three assignment problems. All the algorithms make `swap` moves. [ILS](ils.md) exchanges two random items three times to leave a local optimum, and [VNS](vns.md) has `improvement="first"`, `shaking="swap"` and `k_max=8`:

| Instance | Tabu search | Runs | SA | Runs | ILS | Runs | VNS | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qap_tai20a` | 0.20 % | 10/25 | 0.38 % | 4/25 | 0.53 % | 2/25 | 0.48 % | 4/25 |
| `qap_tai25a` | 0.53 % | 4/25 | 0.81 % | 0/25 | 0.93 % | 0/25 | 0.92 % | 2/25 |
| `qap_tai30a` | 0.54 % | 2/25 | 0.88 % | 0/25 | 1.19 % | 1/25 | 0.95 % | 0/25 |

**On tours, use ILS or VNS instead.** Each iteration of tabu search pays for the 4850 moves of 100 cities to make one. The same measure on TSPLIB's [five tours](../reference/problems.md#tours-of-one-objective), with the default configuration:

| Instance | Optimum | 20 million | Optimal runs | 100 million | Optimal runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tsp_kroa100` | 21282 | 1.42 % | 0/25 | 0.87 % | 0/25 |
| `tsp_krob100` | 22141 | 0.97 % | 0/25 | 0.34 % | 2/25 |
| `tsp_kroc100` | 20749 | 1.46 % | 2/25 | 0.62 % | 7/25 |
| `tsp_krod100` | 21294 | 1.64 % | 0/25 | 0.42 % | 9/25 |
| `tsp_kroe100` | 22068 | 0.81 % | 0/25 | 0.51 % | 0/25 |

Shorter lists do worse there: with tenures from 5 to 12, the mean distance after 20 million evaluations goes from 4.7 % to 6.5 %.

## Where the papers leave a choice

- **When every move is tabu**, the first that will stop being so is made, as if the search had waited for it. The papers used here do not say what to do; it only happens with long lists and small neighbourhoods.
- **A tie** goes to the first move, in the fixed order of the neighbourhood.
- **An insertion** also shifts the items between the two positions. The memory records only the item that moves, or both when the positions are neighbours, since the move is then a swap.
- **Better than every solution before**, for the aspiration, means by more than the rounding of the objective (a relative 1e-12).
- **The cost of a swap** is computed from the rows of the two units, in a time proportional to `n`. Taillard also updates most of them in constant time from the previous iteration, which gives the same moves; that is not implemented.
- **Longer-term memories**, such as those of the second part of Glover's paper, are not implemented.

## References

[1] Glover, F. (1989). [Tabu search — Part I](https://doi.org/10.1287/ijoc.1.3.190). *ORSA Journal on Computing*, 1(3), 190–206.

[2] Taillard, É. (1991). [Robust taboo search for the quadratic assignment problem](https://doi.org/10.1016/S0167-8191(05)80147-4). *Parallel Computing*, 17(4–5), 443–455.
