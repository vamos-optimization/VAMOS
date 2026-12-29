---
description: 'SHADE: success-history based adaptive differential evolution for one objective, which learns CR and F from the trial vectors that succeed, with an archive and the feasibility rule, checked against the results published by Tanabe and Fukunaga.'
---

# SHADE

**SHADE** [1] optimizes **one objective** of real variables. It is a differential evolution that sets its own parameters: it remembers the crossover rates CR and the scale factors F that produced better vectors, and draws the next ones around them. It starts from [JADE](https://doi.org/10.1109/TEVC.2009.2014613) [2], whose mutation strategy and archive it keeps, and replaces its two running means by a **memory** of several pairs, so that one bad generation does not spoil what the search has learned.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** The algorithm and its default parameters are as Tanabe and Fukunaga describe them. Its runs are [compared with the results they publish](#agreement-with-the-published-results), which come from [a variant that VAMOS also has](#what-the-archive-stores). [L-SHADE](lshade.md) is SHADE with a population that shrinks. [DE](de.md) is the algorithm with a fixed CR and F.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/shade.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **Ackley** function with 30 variables, the default configuration (N = **100**, a memory of H = **100** pairs and an archive of **100** vectors), **100,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import SHADEConfig

result = optimize(
    "ackley",
    algorithm="shade",
    algorithm_config=SHADEConfig.default(),
    max_evaluations=100_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 100000
print(result.data["generation"])  # 999
print(result.F.shape)  # (1, 1)
print(result.optimum_gap < 1e-12)  # True
```

The best vector is less than 1e-12 above the optimum, 0; how much less depends on how the processor rounds. [DE](de.md#run-an-example) with its default parameters ends the same run at 4.7e-05. `result.data["population"]` is the final population. For the whole population in `result.X` and `result.F`, build the configuration with `.result_mode("population")`.

## How it works

SHADE evaluates N random vectors in the bounds, and starts with an empty archive and a memory of H pairs `(M_CR, M_F)`, all 0.5. Each generation then makes, for every target `x_i`:

1. its **parameters**, from a random slot `r` of the memory: `CR_i` is normal with mean `M_CR[r]` and deviation 0.1, brought to [0, 1], and `F_i` follows a Cauchy distribution with location `M_F[r]` and scale 0.1, drawn again while it is not positive and reduced to 1 when it is larger;
2. a **mutant** by the strategy **current-to-pbest/1**: `v_i = x_i + F_i (x_pbest - x_i) + F_i (x_r1 - x_r2)`. `x_pbest` is random among the best `p_i N` vectors, with `p_i` uniform between `2/N` and 0.2; `x_r1` is another vector of the population, and `x_r2` another one of the population or the archive;
3. a **trial vector**, by binomial crossover with `CR_i`, as in [DE](de.md#how-it-works);
4. a **selection**: the trial replaces the target when it is not worse. When it is better, `CR_i` and `F_i` are recorded as successful, and the target goes to the archive.

At the end of the generation, random vectors leave the archive until it has its size, and, if any trial was better, one slot of the memory, each in its turn, takes the mean of the successful CR and the Lehmer mean of the successful F, `sum(w F^2) / sum(w F)`. Each success weighs `w` as much as it improved the objective.

**Constraints.** A solution is better than another when its total constraint violation is smaller or, at equal violation, when its objective is lower (Deb's feasibility rule). The papers have no constraints: when a trial changes the violation, VAMOS weighs its parameters by the violation it removes.

| Paper | Configuration field | Default |
| --- | --- | --- |
| population size N (at least 4) | `pop_size` | 100 |
| memory size H | `memory_size` | 100 |
| archive size, as a multiple of N; 0 for none | `archive_rate` | 1 |
| vector that a success archives | `archive_stores` | `"target"` |
| variables outside the bounds | `repair` | `"auto"`: halfway between the bound and the target |

```python
from vamos.algorithms import SHADEConfig

config = SHADEConfig.builder().pop_size(100).memory_size(100).archive_rate(1.0).archive_stores("target").build()
```

## What the archive stores

The paper archives the **target** that a better trial replaces: a vector that was good a while ago, and whose difference with the current ones points where the search is going. The C++ program of [L-SHADE](lshade.md) that the authors sent to the CEC 2014 competition does something else. It writes the trial over the target first and archives that position afterwards, so its archive stores the **trials**, the vectors that have just won.

`archive_stores="trial"` runs that variant. It matters: **the results that the paper publishes are those of the trials**, as the table shows. The trials make SHADE converge faster in the first generations. The targets keep the population more diverse, which pays off in long runs on Schwefel's functions 1.2 and 2.21. Use the default to run the algorithm of the paper, and `"trial"` to compare with its numbers.

## Budget

The initial population takes N evaluations, and the budget must cover them. Each generation takes N more. Budgets are exact: when fewer than N evaluations remain, only the trials of the first targets are evaluated. `n_gen` counts generations of N evaluations, the initial population included. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria).

You can drive SHADE from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

SHADE is vectorized NumPy. With `engine="numba"`, the trial vectors run compiled, and the run is the same, bit by bit. 100,000 evaluations of Ackley's function take about 0.23 seconds with NumPy and 0.19 with Numba, after a compilation of about 1.2 seconds the first time. SHADE adapts CR and F by itself; `vamos tune --algorithm shade` searches the sizes of the memory and the archive in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective). Studio does not offer it.

## Where the paper leaves a choice

- **The rounding.** `p_i N` is rounded to the nearest integer and is at least 2. With fewer than 10 vectors, `2/N` exceeds 0.2 and `x_pbest` is one of the two best.
- **The draws.** `r1` and `r2` are different from each other and from `i`; `x_pbest` may be any of them. A run draws, for the whole population at once, the slots, the CR, the F, the `p_i`, the `x_pbest`, `r1`, `r2`, the variable that always crosses and the uniforms of the crossover.
- **The archive** takes all the vectors of a generation before random ones leave it.

## Agreement with the published results

Tanabe and Fukunaga publish the results of SHADE on the 12 functions that VAMOS registers (Table III of [1]: 30 variables, N = H = 100; the mean and, in brackets, the standard deviation of the error in 50 runs). VAMOS ran them with the same settings and seeds 1 to 50, with both contents of the archive:

| Function | Generations | Published | VAMOS, `"trial"` | VAMOS, `"target"` (default) |
| --- | ---: | --- | --- | --- |
| `sphere` | 1500 | 1.0e-70 (4.4e-70) | 4.9e-71 (9.7e-71) | 2.2e-70 (2.9e-70) |
| `schwefel222` | 2000 | 4.5e-49 (5.1e-49) | 7.8e-49 (1.2e-48) | 1.1e-47 (2.0e-47) |
| `schwefel12` | 5000 | 5.4e-64 (3.3e-63) | 9.2e-67 (3.3e-66) | 9.0e-80 (6.0e-79) |
| `schwefel221` | 5000 | 2.4e-41 (9.6e-41) | 9.5e-46 (6.6e-45) | 1.0e-67 (2.5e-67) |
| `rosenbrock` | 3000 | 8.0e-02 (5.6e-01) | 8.0e-02 (5.6e-01) | 8.0e-02 (5.6e-01) |
| `rosenbrock` | 20000 | 8.0e-02 (5.6e-01) | 8.0e-02 (5.6e-01) | 8.0e-02 (5.6e-01) |
| `step` | 100 | 2.7e+00 (1.2e+00) | 3.3e+00 (1.2e+00) | 6.3e+00 (1.5e+00) |
| `step` | 1500 | 0 (0) | 0 (0) | 0 (0) |
| `schwefel226` | 1000 | 1.4e-03 (1.7e-03) | 1.4e-03 (1.2e-03) | 2.4e+00 (1.7e+01) |
| `schwefel226` | 9000 | 0 (0) | 0 (0) | 2.4e+00 (1.7e+01) |
| `rastrigin` | 1000 | 1.6e-02 (7.4e-03) | 1.6e-02 (8.4e-03) | 2.3e-02 (9.6e-03) |
| `rastrigin` | 5000 | 0 (0) | 0 (0) | 0 (0) |
| `ackley` | 500 | 2.5e-10 (9.4e-11) | 2.5e-10 (9.5e-11) | 6.9e-10 (2.3e-10) |
| `ackley` | 2000 | 5.5e-15 (1.8e-15) | 6.2e-15 (1.7e-15) | 5.6e-15 (1.8e-15) |
| `griewank` | 500 | 1.5e-14 (9.3e-14) | 7.7e-10 (5.4e-09) | 1.5e-12 (7.7e-12) |
| `griewank` | 3000 | 0 (0) | 0 (0) | 0 (0) |
| `penalized1` | 500 | 3.7e-19 (1.2e-18) | 4.2e-19 (4.7e-19) | 3.0e-18 (4.5e-18) |
| `penalized1` | 1500 | 1.6e-32 (0) | 1.6e-32 (0) | 1.6e-32 (0) |
| `penalized2` | 500 | 3.9e-18 (5.6e-18) | 5.2e-18 (3.9e-18) | 2.8e-17 (2.1e-17) |
| `penalized2` | 1500 | 1.3e-32 (0) | 1.3e-32 (0) | 1.3e-32 (0) |

**The published values match `archive_stores="trial"`.** The rows with few generations tell the variants apart best, because their results vary little from run to run: on `ackley` after 500 generations, the published 2.5e-10 (9.4e-11) is the value of the trials, and the targets are at 6.9e-10 (2.3e-10). The means of the long runs on `schwefel12`, `schwefel221` and `griewank` depend on one or two runs of the 50, and only their order of magnitude can be compared. The mean of `rosenbrock` is one run of the 50 that ends in the local optimum at 3.99, in the paper and in VAMOS, and that of `schwefel226` with the targets, one run that ends in a local optimum at 118.4.

## References

[1] Tanabe, R., and Fukunaga, A. (2013). [Success-history based parameter adaptation for Differential Evolution](https://doi.org/10.1109/CEC.2013.6557555). *2013 IEEE Congress on Evolutionary Computation*, 71–78.

[2] Zhang, J., and Sanderson, A. C. (2009). [JADE: adaptive differential evolution with optional external archive](https://doi.org/10.1109/TEVC.2009.2014613). *IEEE Transactions on Evolutionary Computation*, 13(5), 945–958.
