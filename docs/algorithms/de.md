---
description: 'DE: differential evolution for one objective, with the rand/1, best/1 and current-to-best/1 strategies, binomial crossover and the feasibility rule, checked against the results published by Zhang and Sanderson.'
---

# DE

**Differential evolution** [1, 2] optimizes **one objective** of real variables. Each generation makes one **trial vector** for every member of the population, its **target**, by adding the scaled difference of two other members to a third one and crossing the result with the target. The trial replaces its target when it is better. The differences shrink as the population converges, so the size of the steps adapts to the search.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** The mutation and the selection are those of Storn and Price's report [1]. The binomial crossover, the strategies, the repair of the bounds and the default parameters are as Zhang and Sanderson [3] give them. Its runs are [compared with the results they publish](#agreement-with-the-published-results). [SHADE](shade.md) and [L-SHADE](lshade.md) learn CR and F during the run. For several objectives, use [GDE3](gde3.md), which is this algorithm with constraint-domination and a pruned population.

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/de.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **Ackley** function with 30 variables, the default configuration (NP = **100**, CR = **0.9** and F = **0.5**), **100,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import DEConfig

result = optimize(
    "ackley",
    algorithm="de",
    algorithm_config=DEConfig.default(),
    max_evaluations=100_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 100000
print(result.data["generation"])  # 999
print(result.F.shape)  # (1, 1)
print(f"{result.optimum_gap:.1e}")  # 4.7e-05
```

The initial population takes 100 evaluations and each generation 100 more, so 100,000 evaluations are the initial population and 999 generations. The result is the best vector, 4.7e-05 above the optimum, 0. `result.data["population"]` is the final population, and `result.incumbent` the best solution of the run with the evaluation that found it. For the whole population in `result.X` and `result.F`, build the configuration with `.result_mode("population")`.

## How it works

DE evaluates NP random vectors in the bounds. Each generation then makes, for every target `x_i`:

1. a **mutant** `v_i`, by the strategy. `r0`, `r1` and `r2` are drawn at random, different from each other and from `i`, and `x_best` is the best vector of the population:

    | `strategy` | Mutant |
    | --- | --- |
    | `"rand/1/bin"` (default) | `x_r0 + F (x_r1 - x_r2)` |
    | `"best/1/bin"` | `x_best + F (x_r1 - x_r2)` |
    | `"current-to-best/1/bin"` | `x_i + F (x_best - x_i) + F (x_r1 - x_r2)` |

2. a **trial vector** `u_i`, by binomial crossover: it takes the mutant's value in each variable `j` with probability CR, and always in one variable drawn at random, and the target's value in the others;
3. a **selection**: the trial replaces the target when it is better, and a tie keeps the target.

All the trials of a generation come from the same population and are evaluated as one batch. `"rand/1/bin"` explores more. The two strategies that use the best vector converge faster, and more often to a local optimum.

**Constraints.** A solution is better than another when its total constraint violation is smaller or, at equal violation, when its objective is lower (Deb's feasibility rule), so a feasible trial always replaces an infeasible target.

| Paper | Configuration field | Default |
| --- | --- | --- |
| population size NP (at least 4) | `pop_size` | 100 |
| crossover rate CR, in [0, 1] | `cr` | 0.9 |
| scale factor F, positive | `f` | 0.5 |
| strategy | `strategy` | `"rand/1/bin"` |
| variables outside the bounds | `repair` | `"auto"`: halfway between the bound and the target |

```python
from vamos.algorithms import DEConfig

config = DEConfig.builder().pop_size(100).cr(0.9).f(0.5).strategy("rand/1/bin").build()
```

The defaults are the parameters that Zhang and Sanderson [3] run on 30 variables. They take NP = 30 up to 10 variables and NP = 400 for 100. A separable function often needs a smaller CR: with CR = 0.9, DE is slow on Rastrigin's (see [the table](#agreement-with-the-published-results)).

## Budget

The initial population takes NP evaluations, and the budget must cover them. Each generation takes NP more. Budgets are exact: when fewer than NP evaluations remain, only the trials of the first targets are evaluated. `n_gen` counts generations of NP evaluations, the initial population included. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria).

You can drive DE from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

DE is vectorized NumPy. With `engine="numba"`, the donors and the trial vectors run compiled, and the run is the same, bit by bit. 100,000 evaluations of Ackley's function take about 0.17 seconds with NumPy and 0.13 with Numba, after a compilation of about 1.4 seconds the first time. `vamos tune --algorithm de` searches the strategy, CR and F in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective); Studio does not offer DE.

## Where the papers leave a choice

- **The crossover.** The report [1] crosses a run of consecutive variables, the exponential crossover (`exp`). VAMOS has the binomial one (`bin`), which treats every variable alike and is the one of the results below.
- **The bounds.** The report treats them as constraints. `repair="auto"` puts a variable outside its bounds halfway between the bound and the target's value, the rule of Zhang and Sanderson. VAMOS's other real repairs, such as `"clip"`, can be named instead.
- **The draws.** `r1`, `r2` and `r0` are uniform among the ordered triples of the other indices. A run draws them for the whole population, then the variable that always crosses, then the uniforms of the crossover. GDE3 draws in the same order, so with one objective, no ties and the same parameters and repair, both give the same run, which a test checks.
- **The selection** needs a strictly better trial, as the report says.

## Agreement with the published results

Zhang and Sanderson publish results of DE/rand/1/bin on the 12 functions that VAMOS registers (Table IV of [3]: 30 variables, NP = 100, CR = 0.9 and F = 0.5; the mean and, in brackets, the standard deviation of the error in 50 runs). VAMOS ran them with the same settings and seeds 1 to 50, with its repair of the bounds and without any:

| Function | Generations | Published | VAMOS without repair | VAMOS |
| --- | ---: | --- | --- | --- |
| `sphere` | 1500 | 9.8e-14 (8.4e-14) | 9.7e-14 (8.7e-14) | 4.5e-14 (3.5e-14) |
| `schwefel222` | 2000 | 1.6e-09 (1.1e-09) | 1.3e-09 (8.2e-10) | 3.5e-10 (1.6e-10) |
| `schwefel12` | 5000 | 6.6e-11 (8.8e-11) | 6.7e-11 (6.6e-11) | 5.8e-11 (1.9e-10) |
| `schwefel221` | 5000 | 4.2e-01 (1.1e+00) | 3.1e-01 (8.9e-01) | 2.6e-01 (5.7e-01) |
| `rosenbrock` | 3000 | 2.1e+00 (1.5e+00) | 1.8e+00 (1.1e+00) | 1.3e+00 (9.6e-01) |
| `step` | 100 | 4.7e+03 (1.1e+03) | 4.7e+03 (1.1e+03) | 2.3e+03 (5.1e+02) |
| `step` | 1500 | 0 (0) | 0 (0) | 0 (0) |
| `schwefel226` | 1000 | 5.9e+03 (1.1e+03) | not bounded | 6.1e+03 (1.0e+03) |
| `rastrigin` | 1000 | 1.8e+02 (1.3e+01) | 1.9e+02 (1.0e+01) | 1.9e+02 (1.1e+01) |
| `ackley` | 500 | 1.1e-01 (3.9e-02) | 1.2e-01 (2.7e-02) | 7.4e-02 (2.4e-02) |
| `griewank` | 500 | 2.0e-01 (1.1e-01) | 2.0e-01 (1.2e-01) | 1.4e-01 (9.8e-02) |
| `penalized1` | 500 | 1.2e-02 (1.0e-02) | 1.2e-02 (8.4e-03) | 4.2e-03 (2.9e-03) |
| `penalized2` | 500 | 7.5e-02 (3.8e-02) | 6.7e-02 (2.6e-02) | 2.8e-02 (1.5e-02) |

**The published values match DE without a repair of the bounds**, although the paper describes one. Without it, VAMOS agrees with every value of the table except Schwefel's function 2.26, which has no minimum outside its bounds and whose published value matches the run with the repair. With the repair, VAMOS is ahead by some 25 generations, because many of the first trials fall outside the bounds. Other implementations that repair them are ahead too: SciPy 1.17.1, which draws the variable again, gives 2.3e+03 (5.0e+02) on `step` after 100 generations and 7.5e-02 (2.0e-02) on `ackley` after 500, against VAMOS's 2.3e+03 and 7.4e-02.

## References

[1] Storn, R., and Price, K. (1995). Differential evolution: a simple and efficient adaptive scheme for global optimization over continuous spaces. Technical Report TR-95-012, International Computer Science Institute, Berkeley.

[2] Storn, R., and Price, K. (1997). [Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces](https://doi.org/10.1023/A:1008202821328). *Journal of Global Optimization*, 11, 341–359.

[3] Zhang, J., and Sanderson, A. C. (2009). [JADE: adaptive differential evolution with optional external archive](https://doi.org/10.1109/TEVC.2009.2014613). *IEEE Transactions on Evolutionary Computation*, 13(5), 945–958.
