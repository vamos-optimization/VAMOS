---
description: 'SA: simulated annealing for one objective over permutations and binary variables, with the schedule of Johnson et al. (1989), compiled incremental moves, exact budgets, its agreement with published numbers, and its distance to the optima of TSPLIB.'
---

# SA

**Simulated annealing** [1] optimizes **one objective** by following **one solution**. It proposes one random move at a time. A move that does not worsen the solution is made; one that raises the objective by `d` is made with probability `exp(-d / T)`. The **temperature** `T` starts high, when the search accepts many worse solutions, and falls slowly, until it accepts none and the solution **freezes**.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** SA runs on permutations and on binary variables. It has no population: `optimize` rejects `pop_size` for it.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/sa.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Look for the shortest tour of the 100 cities of TSPLIB's **kroA100**, whose optimal length is 21282, with the default configuration, **20,000,000 evaluations**, **Numba** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import SAConfig

result = optimize(
    "tsp_kroa100",
    algorithm="sa",
    algorithm_config=SAConfig.default(),
    max_evaluations=20_000_000,
    engine="numba",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 20000000 (1, 100)
print(result.F[0, 0], result.optimum_gap)  # 21296.0 14.0
print(result.data["annealings"])  # 4
```

The run anneals four random tours and starts a fifth. The result is the best tour of the run, one row, 0.07 % above the optimum. After the compilation of the first run, about three seconds, these twenty million evaluations take 0.6 seconds. Without Numba, use `engine="numpy"` and a [shorter schedule](#fit-the-schedule-to-the-budget): it gives the same runs, much more slowly.

`result.data` also has the solution that SA would go on from (`current`), the last temperature (`temperature`) and the one that every annealing starts at (`initial_temperature`).

## How it works

The schedule is the one of Johnson, Aragon, McGeoch and Schevon [2], whose names are in parentheses:

1. **Find the starting temperature.** A short trial annealing looks for the temperature at which SA makes a fraction `initial_acceptance` of the moves.
2. **Anneal a random solution.** At each temperature, evaluate `size_factor` times as many random moves as the neighbourhood has, and then multiply the temperature by `cooling`.
3. **Stop when it freezes**: after five temperatures that made at most a fraction `min_acceptance` of their moves and did not improve the best solution of the annealing. An improvement sets this count to zero.
4. **Anneal another random solution** from the same starting temperature, while the budget lasts.

| Option | Values |
| --- | --- |
| `neighborhood` | Permutations: `"two_opt"` reverses a part of the tour, `"swap"` exchanges two items and `"insertion"` moves one. Binary variables: `"bit_flip"` changes one bit. By default, the moves that [fit the problem](#the-default-moves). Every move of the neighbourhood is equally likely. |
| `initial_acceptance` | The fraction of moves made at the starting temperature (0.4, INITPROB). |
| `initial_temperature` | The starting temperature itself, in the units of the objective, which saves the trial (none, STARTTEMP). |
| `size_factor` | The moves of a temperature, as a multiple of the size of the neighbourhood (16, SIZEFACTOR). |
| `cooling` | The factor of each reduction (0.95, TEMPFACTOR). |
| `min_acceptance` | The fraction of moves made below which a temperature counts as frozen (0.02, MINPERCENT). |

This is the default configuration for a tour:

```python
from vamos.algorithms import SAConfig

config = SAConfig.builder().neighborhood("two_opt").initial_acceptance(0.4).size_factor(16).cooling(0.95).min_acceptance(0.02).build()
```

### The default moves

Without a `neighborhood`, SA takes the moves that fit the problem: 2-opt for a tour of VAMOS, bit flips for binary variables and, for another permutation, the moves that the problem [evaluates from what they change](../dev/add_problem.md#evaluating-a-move-of-a-local-search), or swaps when it defines none. `SAConfig().for_problem(problem)` returns the configuration that a run would take.

**Choose `"two_opt"` only for closed tours.** It never changes the first item. A tour can start anywhere, so it loses nothing, but in an assignment or a sequence each annealing would keep the first item of its random initial solution. For a tour that your problem evaluates as a whole solution, do choose it: it finds shorter tours than swaps.

**Constraints.** Less total violation comes first: a move that raises it is never made, and one that lowers it always is. The rule above compares the objectives when the violation does not change.

## Fit the schedule to the budget

**SA needs a budget that lets the solution freeze.** With the default schedule, one annealing of 100 cities takes about 60 temperatures, that is, 1000 times the 4850 moves of the neighbourhood, or 5 million evaluations. A run that ends before is still warm, and its result is poor. `optimize` then gives a `RuntimeWarning` with the last temperature.

The size of the neighbourhood of `n` variables is `n (n - 3) / 2` for `two_opt`, `n (n - 1) / 2` for `swap`, `(n - 1)²` for `insertion` and `n` for `bit_flip`. Then:

- **For a smaller budget**, lower `size_factor`. A bit less than `max_evaluations / (60 × size)` leaves room for one annealing of a tour.
- **For a larger budget**, keep the defaults, which anneal more solutions. On the tours below, that does better than one slow annealing.
- **If you make `cooling` slower, lower `min_acceptance` too.** On tours, SA makes fewer than 2 % of the moves while the solution can still improve a lot. With fast cooling, every temperature improves it, so it does not count as frozen; with slow cooling, five temperatures in a row may not. With 20 million evaluations on `tsp_kroa100`, `cooling=0.983` ends 6.4 % above the optimum with `min_acceptance=0.02` and 0.4 % with 0.002 (15 runs).

## Evaluations

**A move whose objective is computed counts as one evaluation, made or not**, and so do those of the trial. Budgets are exact, and a run may end in the middle of a temperature: the result is then the best solution seen.

How a move is evaluated depends on the problem:

- **From what it changes**, when the problem [defines it](../dev/add_problem.md#evaluating-a-move-of-a-local-search), as `tsp_kroa100` and the other tours of one objective do for `two_opt`. The Numba engine compiles the whole walk.
- **As a whole solution**, one at a time, otherwise. Any problem with one objective works, at the cost of a full evaluation per move.

With the same moves and budget, both ways give the same run, up to the rounding of the objective.

SA accepts `max_evaluations`, `max_time` and, in combination, `target` and `stagnation`. It rejects `n_gen`: a number of temperatures is not a number of evaluations. `result.data["generation"]` is the number of temperatures, and a live callback gets the best solution after each one. The time limit, the other criteria and the callback's `should_stop` are also checked inside a temperature: after each evaluation of a whole solution, or every 65,536 moves evaluated from what they change.

`vamos tune --algorithm sa_permutation` searches the moves and the cooling in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for permutations, and `sa_binary` is that of bits. Studio does not offer SA.

## Agreement with the paper

Johnson et al. partition a random graph of 500 vertices with a mean degree of 5 into two equal halves with few edges between them. Their objective, over all partitions, is the number of edges cut plus 0.05 times the square of the difference of sizes, and the moves change the side of one vertex, `bit_flip` here. That graph is not published, so these are the means of 20 runs on each of six random graphs with 500 vertices and the same number of edges, 1196. **Trials** are the evaluations of one annealing divided by the 500 moves of the neighbourhood, without those of the search for the starting temperature.

| `size_factor` | `cooling` | Trials, paper | Trials, VAMOS | Above the best cut, paper | Above the best cut, VAMOS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.95 | 734 | 716 | 3.7 % | 2.5 % |
| 1 | 0.95 | 49 | 49 | 14.1 % | 13.1 % |
| 16 | 0.6634 | 174 | 175 | 8.4 % | 9.2 % |
| 16 | 0.9873 | 2602 | 2492 | 1.8 % | 1.2 % |
| 64 | 0.95 | 2874 | 2780 | 2.6 % | 1.2 % |

The lengths of the annealings agree within 5 %. The trial finds starting temperatures from 1.24 to 1.32, and the paper reports 1.3. The last two columns compare different graphs, and each uses the best cut that its own runs found, so they agree only roughly.

## Distance to the published optima

The table has the mean distance to the optimum of 25 runs (seeds 1 to 25), and how many of them reach it, for TSPLIB's [five tours of 100 cities](../reference/problems.md#tours-of-one-objective).

| Instance | Optimum | 2 million, `size_factor=4` | 20 million | Optimal runs | 100 million | Optimal runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tsp_kroa100` | 21282 | 1.65 % | 0.39 % | 4/25 | 0.08 % | 13/25 |
| `tsp_krob100` | 22141 | 3.07 % | 0.59 % | 2/25 | 0.12 % | 11/25 |
| `tsp_kroc100` | 20749 | 2.48 % | 0.39 % | 4/25 | 0.01 % | 19/25 |
| `tsp_krod100` | 21294 | 2.81 % | 0.54 % | 4/25 | 0.04 % | 14/25 |
| `tsp_kroe100` | 22068 | 2.44 % | 0.71 % | 0/25 | 0.30 % | 3/25 |

The last four columns have the default configuration; with it, a run of 2 million evaluations never freezes and ends about 60 % above the optimum. A run of 20 million evaluations takes 0.6 seconds.

With the same budget, [ILS](ils.md#distance-to-the-published-optima) gets closer to these optima.

## Where the papers leave a choice

- **The search for the starting temperature.** The paper uses "an abbreviated trial annealing run" and does not describe it. Here, the trial first makes as many random moves as the neighbourhood has, all of them, and measures the mean increase of the objective among those that worsen the solution. It starts at the temperature that would accept that increase with probability `initial_acceptance`, evaluates one neighbourhood of moves at each temperature, cools with the same factor, and stops at the first that makes at most `initial_acceptance` of them. When so many moves are neutral that this never happens, it takes its first temperature. The annealing then goes back to the first random solution.
- **The initial solution** is random. The `initializer` of the configuration can give the first one.
- **After the solution freezes**, a run of the paper ends. Here, it anneals another random solution while the budget lasts, and keeps the best.

## References

[1] Kirkpatrick, S., Gelatt, C. D., and Vecchi, M. P. (1983). [Optimization by simulated annealing](https://doi.org/10.1126/science.220.4598.671). *Science*, 220(4598), 671–680.

[2] Johnson, D. S., Aragon, C. R., McGeoch, L. A., and Schevon, C. (1989). [Optimization by simulated annealing: an experimental evaluation; Part I, graph partitioning](https://doi.org/10.1287/opre.37.6.865). *Operations Research*, 37(6), 865–892.
