---
description: 'CMA-ES with restarts for one objective of real variables: how the distribution adapts, the default parameters of Hansen''s tutorial, the bounds, exact budgets, and its agreement with the results of Auger and Hansen (2005).'
---

# CMA-ES

**CMA-ES**, the *covariance matrix adaptation evolution strategy* [1], optimizes **one objective** of real variables. It has no parents to cross: each generation **samples a normal distribution**, and moves and reshapes it towards the best samples. The distribution learns which variables depend on each other and the scale of each one, so CMA-ES is at its best on **ill-conditioned problems whose variables cannot be optimized one by one**. When a search converges, it **starts again with twice the population**, as IPOP-CMA-ES does [2].

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** The algorithm and its default parameters are those of Hansen's tutorial of 2016, and the restarts those of Auger and Hansen. Its runs are [compared with the results they publish](#agreement-with-the-published-results).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/cmaes.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use **Schwefel's function 1.2** with 30 variables, a long valley that depends on all of them at once, the default configuration, **20,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import CMAESConfig

result = optimize(
    "schwefel12",
    algorithm="cmaes",
    algorithm_config=CMAESConfig.default(n_var=30),
    max_evaluations=20_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 20000 (1, 30)
print(result.incumbent["evaluations"] < 15_000)  # True
print(result.data["restarts"])  # 1
print(result.optimum_gap < 1e-12)  # True
```

The first start, with 14 solutions per generation, finds the optimum in about 12,000 evaluations, how many exactly depends on how the processor rounds, and ends there; the rest of the budget goes to a second one, with 28. The result is the best solution of the run. `result.data["population"]` has the solutions of the last generation. `optimize("schwefel12", algorithm="cmaes", max_evaluations=20_000)` runs the same configuration: without `pop_size`, the population comes from the number of variables.

**To stop when the optimum is found**, use a [target](../guide/single-objective.md#stop-at-the-first-of-several-criteria). Otherwise CMA-ES keeps restarting until the budget ends.

This function has one optimum, so every start finds it. On a function with several, a start can end at a worse one: with 30 variables, Rosenbrock's function has a second one, 3.99 above the optimum, where 8 of 40 runs of 60,000 evaluations end. Run several seeds, and leave budget for the restarts.

## How it works

The distribution has a **mean**, a **step size** σ and a **covariance matrix** C. Each generation:

1. **samples** λ solutions of the normal distribution with that mean and covariance σ²C, and evaluates them as one batch;
2. **moves the mean** to a weighted average of the best half;
3. **updates the step size** from the path of the last means: it grows when they advance in the same direction, and shrinks when they cancel out;
4. **updates the covariance matrix** with the path of the means and with the steps of every solution: the good ones stretch the distribution in their direction, and the bad ones, with **negative weights**, narrow it.

Only the order of the solutions counts, not the values of the objective, so an increasing transformation of the objective does not change a run.

| Paper | Configuration field | Default |
| --- | --- | --- |
| λ, the solutions of a generation (at least 2) | `pop_size` | `4 + floor(3 ln n)`: 10 for 10 variables, 14 for 30, 17 for 100 |
| σ(0), the initial step size | `sigma` | 0.3 of the range of each variable |
| growth of the population at each restart (at least 1) | `restart_growth` | 2 |
| initial mean | `initializer` | A random point, evaluated as the first solution |

```python
from vamos.algorithms import CMAESConfig

config = CMAESConfig.builder().pop_size(14).sigma(0.3).restart_growth(2.0).build()
```

The rest of the parameters, such as the weights and the learning rates, are functions of λ and the number of variables in Table 1 of the tutorial, and are not options: Hansen advises against changing them. **`pop_size` is the one to change**: a larger population is slower but finds better optima on functions with many of them, which is what the restarts exploit.

**To refine a solution you already have**, start from it with a small step:

```python
import numpy as np

from vamos import optimize
from vamos.algorithms import CMAESConfig

known = np.full((1, 30), 0.9)
config = CMAESConfig.builder().pop_size(14).sigma(0.05).initializer("custom", fn=lambda: known).build()
result = optimize("rosenbrock", algorithm="cmaes", algorithm_config=config, max_evaluations=30_000, seed=1)
```

### Restarts

A search ends by one of the criteria of the tutorial's appendix B.3: the objective or the distribution hardly change any more, the best values have stopped improving, or the matrix is so ill-conditioned that rounding would spoil the search. The next one starts from a random point within the bounds, with the initial step size and a population `restart_growth` times larger. `restart_growth=1` keeps the size.

### Bounds

A sample outside the bounds is **evaluated at the closest point inside**, and its fitness gets a **penalty** that grows with the distance, with one weight per variable that adapts during the run. It is the method of Hansen et al. [3] with the corrections that Hansen published in 2011. The solutions that you see, in the result and in the batches to evaluate, are always within the bounds.

The distribution lives in coordinates where every variable goes from 0 to 1, so the units of the variables do not matter.

### Constraints

An infeasible solution ranks after every feasible one of its generation, and two infeasible ones by their total violation, which is Deb's feasibility rule. Its fitness is the worst feasible objective of the generation plus the violation [4]. `constraint_mode="none"` ignores the constraints.

## Budget

The first evaluation is the initial mean, and each generation takes λ more. Budgets are exact: when fewer than λ evaluations remain, only that many solutions of the generation are evaluated. The population grows with the restarts, so `n_gen` gives no budget and CMA-ES rejects it.

The command line starts from `--population-size` solutions, 100 when it is not given. You can drive CMA-ES from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

CMA-ES is vectorized NumPy, and every engine gives the same run. It takes about 6 microseconds per evaluation with 30 variables, plus the objective. Numba compiles none of it: NumPy already calls compiled libraries for the axes and the products of the matrix, and compiled exponentials would not give the same floats. The axes of the matrix cost a time that grows with the cube of the variables, and they are computed only every few generations, as the tutorial says. `vamos tune --algorithm cmaes` searches `sigma` and `restart_growth` in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective); give `--pop-size`, because the default there is 100 and not `4 + floor(3 ln n)`. Studio does not offer CMA-ES.

## CMA-ES or L-SHADE?

Compare them on your problem; these are the differences to expect. Every value is a median, with 30 variables, 300,000 evaluations and the default configurations (a population of 100 for DE and SHADE). The first three functions are VAMOS's, with 25 runs, and the last two those of the CEC 2005 competition [5], with 15:

| Function | Measure | CMA-ES | [L-SHADE](lshade.md) | [SHADE](shade.md) | [DE](de.md) |
| --- | --- | ---: | ---: | ---: | ---: |
| `rosenbrock` | Final error | 3e-15 | 3e-26 | 1e-30 | 0.8 |
| `rastrigin`, separable, with many local optima | Final error | 0.08 | 0 | 5e-10 | 141 |
| `schwefel226`, separable, with its optimum near the bounds | Final error | 4570 | 0 | 0 | 118 |
| f3, an ellipsoid with rotated axes and a condition number of a million | Evaluations to an error of 1e-6 | 28,900 | 182,000 | not reached | not reached |
| f6, Rosenbrock's function displaced | Evaluations to an error of 1e-2 | 40,200 | 235,000 | 111,000 | not reached |

CMA-ES needs far fewer evaluations when the variables interact and the function has one valley. L-SHADE is better on separable functions with many local optima, and needs to know the budget.

## Agreement with the published results

Auger and Hansen [2] give the mean number of evaluations that IPOP-CMA-ES needs to reach the optimum of the functions of the CEC 2005 competition [5], within 1e-6 (f1 to f5) or 1e-2 (the others), and the fraction of runs that reach it within 10,000 evaluations per variable. These are the means of the runs that reach it, with the fraction of those runs in brackets when it is not all of them: 25 runs in the paper, and in VAMOS 50 with 10 variables and 25 with 30. All of them take `sigma=0.5`, as the paper does. The column *2005* is a modified copy of VAMOS with the parameters of that year, which had no negative weights:

| Function | 10 variables, paper | 2005 | VAMOS | 30 variables, paper | 2005 | VAMOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f1, sphere | 1610 | 1650 | 1700 | 4500 | 4860 | 4980 |
| f2, Schwefel 1.2 | 2380 | 2370 | 1960 | 13,000 | 12,800 | 8870 |
| f3, rotated ellipsoid | 6500 | 6630 | 4380 | 42,700 | 43,900 | 28,700 |
| f5, Schwefel 2.6, optimum on the bounds | 5850 | 12,000 | 6470 | 65,900 | 137,000 | 102,000 |
| f6, Rosenbrock | 10,800 | 10,600 | 6990 | 60,000 | 70,100 | 49,800 |
| f9, Rastrigin | 57,500 (0.76) | 72,300 (0.68) | 62,800 (0.70) | 285,000 (0.36) | (0) | (0) |
| f10, rotated Rastrigin | 59,800 (0.92) | 73,400 (0.70) | 67,400 (0.60) | 290,000 (0.12) | (0) | (0) |
| f11, Weierstrass | 63,100 (0.24) | 55,600 (0.42) | 36,700 (0.46) | 199,000 (0.04) | (0) | (0) |
| f12, Schwefel 2.13 | 28,800 (0.88) | 29,500 (0.98) | 23,200 (0.92) | 75,400 (0.32) | (0) | (0) |

**Where the bounds do not matter, VAMOS repeats the published numbers** with the parameters of 2005 (f1, f2, f3 and f6), and those of the tutorial, which it uses, need about a third fewer evaluations on f2, f3 and f6.

**The other functions depend on how the bounds are treated**, which the paper describes in one sentence, and Hansen's page of the competition [acknowledges an inconsistency with them](https://cma-es.github.io/cec2005) in those experiments:

- **f9 to f12 with 30 variables.** These functions have good values outside their bounds too, and Liao et al. [6] report that leading algorithms give infeasible best solutions on most functions of this suite when nothing enforces the bounds. A copy of VAMOS that evaluates the points outside the bounds, where they fall, reaches the target in fractions like those of the paper: 0.32, 0.24, 0.28 and 0.48 of the runs. VAMOS itself never evaluates a point outside the bounds, and there none of its runs reaches the target.
- **f5.** With the penalty as it was first published in 2009, before Hansen's corrections, the parameters of 2005 give 5820 and 63,300 evaluations, those of the paper. The corrected penalty, which VAMOS uses, is slower on this function, but it was faster on 14 of the 18 cases with the optimum on the bounds that were compared, up to 3.9 times, and at most 18% slower on the other four.

## Where VAMOS makes a choice

- **The initial mean is evaluated**, as the first solution of the run. The papers do not evaluate it. It costs one evaluation, and a solution that you give is never lost.
- **An incomplete last generation** counts for the result, but the distribution does not adapt to it.
- **The step size of the restarts paper** is half the range, and that of the tutorial 0.3 of it. VAMOS takes the second; use `sigma=0.5` to compare with the first.
- **The square of the distances** has no further factor in the penalty of the bounds: the correction for variables of different scales, ξ in the paper, is 1, as Hansen's corrections recommend.

## References

[1] Hansen, N. (2016). [The CMA evolution strategy: a tutorial](https://arxiv.org/abs/1604.00772). arXiv:1604.00772.

[2] Auger, A., and Hansen, N. (2005). [A restart CMA evolution strategy with increasing population size](https://doi.org/10.1109/CEC.2005.1554902). *2005 IEEE Congress on Evolutionary Computation*, 1769–1776.

[3] Hansen, N., Niederberger, A. S. P., Guzzella, L., and Koumoutsakos, P. (2009). [A method for handling uncertainty in evolutionary optimization with an application to feedback control of combustion](https://doi.org/10.1109/TEVC.2008.924423). *IEEE Transactions on Evolutionary Computation*, 13(1), 180–197. The [corrections of 2011](https://www.cmap.polytechnique.fr/~nikolaus.hansen/TEC2009online.pdf) are at the end of the author's copy.

[4] Deb, K. (2000). [An efficient constraint handling method for genetic algorithms](https://doi.org/10.1016/S0045-7825(99)00389-8). *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.

[5] Suganthan, P. N., Hansen, N., Liang, J. J., Deb, K., Chen, Y.-P., Auger, A., and Tiwari, S. (2005). Problem definitions and evaluation criteria for the CEC 2005 special session on real-parameter optimization. Technical Report, Nanyang Technological University.

[6] Liao, T., Molina, D., Montes de Oca, M. A., and Stützle, T. (2014). [A note on bound constraints handling for the IEEE CEC'05 benchmark function suite](https://doi.org/10.1162/EVCO_a_00120). *Evolutionary Computation*, 22(2), 351–359.
