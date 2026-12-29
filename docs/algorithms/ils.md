---
description: 'ILS: iterated local search for one objective over permutations and binary variables, with 2-opt and the double-bridge move for tours, compiled incremental moves, exact budgets, and its distance to the optima of TSPLIB.'
---

# ILS

**Iterated local search** [1] optimizes **one objective** by following **one solution**. A local search takes it to a **local optimum**, which no move of its neighbourhood improves. Each iteration then changes that local optimum a little, a **perturbation**, repeats the local search from there, and decides whether to go on from the new local optimum or from the old one.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** ILS runs on permutations and on binary variables. It has no population: `optimize` rejects `pop_size` for it.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/ils.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Look for the shortest tour of the 100 cities of TSPLIB's **kroA100**, whose optimal length is 21282, with the default configuration, **10,000,000 evaluations**, **Numba** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import ILSConfig

result = optimize(
    "tsp_kroa100",
    algorithm="ils",
    algorithm_config=ILSConfig.default(),
    max_evaluations=10_000_000,
    engine="numba",
    seed=42,
)
print(result.data["evaluations"])  # 10000000
print(result.X.shape)  # (1, 100)
print(result.F[0, 0], result.optimum_gap)  # 21282.0 0.0
```

The run finds an optimal tour. The result is the best tour of the run, one row, and `result.data["current"]` the local optimum that the next iteration would change. After the compilation of the first run, about three seconds, these ten million evaluations take 0.2 seconds. Without Numba, use `engine="numpy"` and fewer evaluations: it gives the same runs, some 200 times slower.

For your own cities, use [`TourLengthProblem`](../reference/problems.md#tours-of-one-objective), which has the same compiled moves.

To stop at the optimum instead of spending the budget, use `termination=("any", {"max_evaluations": 10_000_000, "target": 21282})`.

## How it works

ILS evaluates one random solution and descends from it. Each iteration then:

1. **perturbs** the current local optimum;
2. **descends** over the moves of the neighbourhood until none improves the solution;
3. **accepts** the new local optimum as the current one, or keeps the old one.

| Option | Values |
| --- | --- |
| `neighborhood` | Permutations: `"two_opt"` reverses a part of the tour, `"swap"` exchanges two items and `"insertion"` moves one. Binary variables: `"bit_flip"` changes one bit. By default, the moves that [fit the problem](#the-default-moves). |
| `improvement` | `"first"` (default) makes a move as soon as it improves; `"best"` evaluates the whole neighbourhood and makes its best move. |
| `perturbation` | Permutations: `"double_bridge"`, the default with `"two_opt"`, and `"swap"`, the default with the other moves, which exchanges two random items `strength` times (3). Binary variables: `"bit_flip"`, which changes `strength` random bits (3). |
| `acceptance` | `"better"` (default) goes on from the new local optimum when it is better; `"random_walk"` always does. |

This is the default configuration for a tour:

```python
from vamos.algorithms import ILSConfig

config = ILSConfig.builder().neighborhood("two_opt").improvement("first").perturbation("double_bridge").acceptance("better").build()
```

### The default moves

Without a `neighborhood`, ILS takes the moves that fit the problem:

- **For a tour of VAMOS**, 2-opt, with the double bridge. It is the ILS that Lourenço, Martin and Stützle describe for the travelling salesman problem, with 2-opt instead of 3-opt.
- **For another permutation**, the moves that the problem [evaluates from what they change](../dev/add_problem.md#evaluating-a-move-of-a-local-search), or swaps when it defines none.
- **For binary variables**, bit flips.

**Choose `"two_opt"` only for closed tours.** It never changes the first item. A tour can start anywhere, so it loses nothing, but in an assignment or a sequence the first item would stay as the random initial solution has it, and the optimum would usually be out of reach. For a tour that your problem evaluates as a whole solution, do choose it: it finds shorter tours than swaps.

`ILSConfig().for_problem(problem)` returns the configuration with the moves and the perturbation that a run would take.

**The double bridge** [2] cuts four edges of the tour, which leaves the parts A, B, C and D, and joins them as A, D, C, B. It reverses nothing, it changes few edges wherever they are, and 2-opt cannot easily undo it. The order A, C, B, D, often given for this move, changes only three edges of a closed tour, since it keeps the one from D to A.

**Constraints** follow the feasibility rule, in the descent and in the acceptance: less total violation first, then a lower objective.

## Evaluations

**A move whose objective is computed counts as one evaluation, made or not.** Making a move already evaluated costs none. Budgets are exact, and a run may end inside a descent: the result is then the best solution seen.

How a move is evaluated depends on the problem:

- **From what it changes**, when the problem [defines it](../dev/add_problem.md#evaluating-a-move-of-a-local-search), as `tsp_kroa100` and the other tours of one objective do for `two_opt`. The Numba engine compiles the whole descent.
- **As a whole solution**, one at a time, otherwise. Any problem with one objective works, at the cost of a full evaluation per move.

With the same moves and budget, both ways give the same run, up to the rounding of the objective. Runs are therefore comparable in evaluations with those of algorithms that evaluate whole solutions, although an evaluation takes much less time here.

ILS accepts `max_evaluations`, `max_time` and, in combination, `target` and `stagnation`. It rejects `n_gen`: an iteration takes as many evaluations as its descent needs, so a number of iterations is not a budget. `result.data["generation"]` is the number of local optima reached, and a live callback gets the best solution after each one. The time limit, the other criteria and the callback's `should_stop` are also checked inside a descent: after each evaluation of a whole solution, or every 65,536 moves evaluated from what they change.

`vamos tune --algorithm ils_permutation` searches the moves, the improvement, the perturbation and the acceptance in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for permutations, and `ils_binary` is that of bits. Studio does not offer ILS.

## Distance to the published optima

The lengths of `tsp_kroa100` to `tsp_kroe100` use TSPLIB's rounded distances, so they compare with the [published optima](../reference/problems.md#tours-of-one-objective). The table has the mean distance to the optimum of 25 runs (seeds 1 to 25) with the default configuration, and how many of them reach it. The last column restarts the 2-opt descent from random tours with the same budget:

| Instance | Optimum | 2 million | 20 million | Optimal runs | 100 million | Optimal runs | Restarts, 20 million |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tsp_kroa100` | 21282 | 0.56 % | 0.01 % | 21/25 | 0.00 % | 25/25 | 0.78 % |
| `tsp_krob100` | 22141 | 1.09 % | 0.12 % | 12/25 | 0.06 % | 19/25 | 1.42 % |
| `tsp_kroc100` | 20749 | 0.65 % | 0.04 % | 23/25 | 0.00 % | 25/25 | 1.13 % |
| `tsp_krod100` | 21294 | 1.40 % | 0.30 % | 5/25 | 0.03 % | 19/25 | 1.86 % |
| `tsp_kroe100` | 22068 | 1.09 % | 0.28 % | 4/25 | 0.16 % | 8/25 | 1.74 % |

ILS is well ahead of restarting the same local search, as [1] reports for 3-opt. With 100 cities, a run of 20 million evaluations takes 0.35 seconds.

This is the basic algorithm. Every descent scans the whole neighbourhood, 4850 moves for 100 cities, so the cost of an iteration grows fast with the number of cities. The usual ways to avoid it, neighbour lists, don't-look bits and Or-opt or 3-opt moves, are not implemented.

## Where the papers leave a choice

- **The initial solution** is random. The `initializer` of the configuration can give another.
- **The cuts of the double bridge** are uniform among all choices of four edges. Martin, Otto and Felten [2] also bias them toward nearby cities.
- **The order of the moves** is fixed, `(i, j)` by increasing `i` and then `j`. After a move, the scan goes on from the next one; the descent ends when a whole neighbourhood has been evaluated without an improvement.
- **An improvement** must exceed the rounding of the objective (a relative 1e-12), so that a descent always ends.
- **A tie** keeps the current local optimum with `"better"`.

## References

[1] Lourenço, H. R., Martin, O. C., and Stützle, T. (2003). [Iterated local search](https://doi.org/10.1007/0-306-48056-5_11). In F. Glover and G. A. Kochenberger (eds.), *Handbook of Metaheuristics*, 321–353. Kluwer.

[2] Martin, O., Otto, S. W., and Felten, E. W. (1991). Large-step Markov chains for the traveling salesman problem. *Complex Systems*, 5(3), 299–326.
