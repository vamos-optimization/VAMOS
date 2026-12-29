---
description: 'L-SHADE: SHADE with linear population size reduction for one objective, from 18 vectors per variable to 4 at the end of the budget, checked against the results of the CEC 2014 competition.'
---

# L-SHADE

**L-SHADE** [1] optimizes **one objective** of real variables. It is [SHADE](shade.md), a differential evolution that learns its crossover rate CR and its scale factor F during the run, with a **population that shrinks linearly** as the budget is spent: it starts wide, to explore, and ends with four vectors, to refine the best solution.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** The algorithm and its default parameters are as Tanabe and Fukunaga describe them. Its runs are [compared with the results they sent to the CEC 2014 competition](#agreement-with-the-published-results), and with those of their program.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/lshade.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **Rastrigin** function with 30 variables, the default configuration, the paper's budget of 10,000 evaluations per variable, **300,000**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import LSHADEConfig

result = optimize(
    "rastrigin",
    algorithm="lshade",
    algorithm_config=LSHADEConfig.default(n_var=30),
    max_evaluations=300_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 300000
print(result.data["generation"])  # 2745
print(result.data["population"]["F"].shape)  # (4, 1)
print(result.optimum_gap < 1e-12)  # True
```

The population starts with 540 vectors, 18 per variable, and ends with 4. The best one is the optimum, 0, up to the rounding of the processor. `optimize("rastrigin", algorithm="lshade", max_evaluations=300_000)` runs the same configuration: without `pop_size`, the population comes from the number of variables.

**Give L-SHADE the budget you will really use.** The size of the population depends on the fraction of the budget already spent, so a run stopped early, or limited only by time, stays with many vectors that have not converged, and a run of 100,000 evaluations is not the first third of one of 300,000.

## How it works

Each generation makes and compares the trial vectors [as SHADE does](shade.md#how-it-works). Four things change:

- **The population.** After each generation, its size becomes `round(N_init + (N_min - N_init) * evaluations / budget)`, and the worst vectors leave. The archive keeps its proportion to the population.
- **The best vectors.** `x_pbest` is random among the best 11% of the population, always at least two vectors, where SHADE draws a percentage for each target.
- **The memory of CR** takes the weighted Lehmer mean of the successful values, as that of F. When every successful CR is 0, the slot takes a **terminal value** that gives a CR of 0 for the rest of the run: one variable changes at a time, which suits separable functions.
- **The sizes.** The memory has 6 slots and the archive 2.6 times the population.

| Paper | Configuration field | Default |
| --- | --- | --- |
| initial population N_init (at least 4) | `pop_size` | 18 per variable |
| final population N_min (at least 4) | `min_pop_size` | 4 |
| fraction p of best vectors, in (0, 1] | `p` | 0.11 |
| memory size H | `memory_size` | 6 |
| archive size, as a multiple of the population | `archive_rate` | 2.6 |
| vector that a success archives | `archive_stores` | `"target"` |
| variables outside the bounds | `repair` | `"auto"`: halfway between the bound and the target |

```python
from vamos.algorithms import LSHADEConfig

config = LSHADEConfig.builder().pop_size(540).min_pop_size(4).p(0.11).memory_size(6).archive_rate(2.6).build()
```

The defaults are the parameters that the authors tuned on the CEC 2014 functions. With `min_pop_size` equal to `pop_size`, the population does not shrink, which is the **SHADE 1.1** of the paper.

**Constraints** follow Deb's feasibility rule, as in [SHADE](shade.md#how-it-works), also to choose the vectors that leave.

## Budget

The initial population takes `pop_size` evaluations, and the budget must cover them: 540 with 30 variables by default. Budgets are exact. The generations shrink with the population, so `n_gen` gives no budget and L-SHADE rejects it. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria); the population shrinks as if it were going to spend `max_evaluations`.

The command line starts from `--population-size` vectors, 100 when it is not given. You can drive L-SHADE from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

L-SHADE is vectorized NumPy. With `engine="numba"`, the trial vectors run compiled, and the run is the same, bit by bit. 300,000 evaluations of Rastrigin's function take about 0.67 seconds with NumPy and 0.56 with Numba, after a compilation of about 1.2 seconds the first time. `vamos tune --algorithm lshade` searches the sizes of the memory and the archive and `p` in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective); give `--pop-size`, because the default there is 100 and not 18 for each variable. Studio does not offer L-SHADE.

## Where VAMOS follows the paper and not the program

The C++ program that the authors sent to the competition (version 1.0, April 2014) differs from the paper in two points. VAMOS follows the paper:

- **The archive** stores the targets that a better trial replaces. The program stores the trials. `archive_stores="trial"` does as the program ([more about it](shade.md#what-the-archive-stores)).
- **The terminal value** of a slot of the memory lasts for the rest of the run. The program loses it when it writes the slot again.

In one point the paper contradicts itself: its pseudocode deletes vectors when the new size is larger, and its text when it is smaller. VAMOS and the program do as the text.

## Agreement with the published results

The CEC 2014 competition keeps the final errors that the authors sent for its 30 functions [2], each one minimized 51 times with 10,000 evaluations per variable. VAMOS ran the same functions, through the official C code of the competition, with seeds 1 to 51 and the default configuration. The authors' program was compiled and run again too. The table compares the 51 errors of each function with those that were sent (Mann–Whitney tests at 5%, with Holm's correction for the functions compared); *the same* means no significant difference:

| Compared with the published errors | 10 variables | 30 variables |
| --- | --- | --- |
| The authors' program, run again | The same in the 30 functions | The same in the 30 functions |
| VAMOS, default | The same in 29; worse in f22 | The same in 27; better in f10, worse in f18 and f30 |
| VAMOS, `archive_stores="trial"` | The same in 29; worse in f22 | The same in 29; better in f10 |
| VAMOS, with the two differences of the program | The same in the 30 functions | The same in the 27 that were run (all but f6, f26 and f27) |

The last row comes from a modified copy of VAMOS, made only for this check. It shows that the [two differences](#where-vamos-follows-the-paper-and-not-the-program) between the paper and the program explain every disagreement:

| Function (variables) | Published mean | VAMOS, default | VAMOS, `"trial"` | What explains it |
| --- | ---: | ---: | ---: | --- |
| f18 (30) | 5.9 | 8.2 | 6.0 | The archive |
| f30 (30) | 1.2e+03 | 2.3e+03 | 1.2e+03 | The archive |
| f10 (30) | 1.6e-02 | 6.1e-03 | 2.4e-03 | The terminal value |
| f22 (10) | 4.4e-02 | 1.1e-01 | 8.3e-02 | The terminal value |

To compare with the results of the authors' program, use `archive_stores="trial"`, which is closer to it.

## References

[1] Tanabe, R., and Fukunaga, A. S. (2014). [Improving the search performance of SHADE using linear population size reduction](https://doi.org/10.1109/CEC.2014.6900380). *2014 IEEE Congress on Evolutionary Computation*, 1658–1665.

[2] Liang, J. J., Qu, B. Y., and Suganthan, P. N. (2013). [Problem definitions and evaluation criteria for the CEC 2014 special session and competition on single objective real-parameter numerical optimization](https://github.com/P-N-Suganthan/CEC2014). Technical Report 201311, Zhengzhou University and Nanyang Technological University.
