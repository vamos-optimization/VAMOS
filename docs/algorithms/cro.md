---
description: 'CRO, coral reefs optimization for one objective: solutions that fight for the squares of a reef, with the operators of VAMOS for real, integer, binary, permutation and mixed variables, its default parameters, its comparison with GA and DE, and what cannot be repeated of the published results.'
---

# CRO

**CRO**, *coral reefs optimization*, optimizes **one objective** with a population that lives in a **reef**: a set of squares, some of them empty. New solutions, the *larvae*, look for a place in it, and take a square only when it is **empty or holds a worse solution**. Salcedo-Sanz et al. proposed it in 2014 [1]. It takes the operators of VAMOS for **every encoding**: real, integer, binary, permutation and mixed variables.

**Development after 1.6.0.** CRO is [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective), at least until VAMOS 2.1: its parameters and its defaults may change. The paper does not say which crossover it uses, so the default operators are [a choice of VAMOS](#default-operators), and VAMOS [does not repeat its results](#published-results).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/cro.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **sphere** function with 30 variables, the default configuration, **100,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import CROConfig

result = optimize(
    "sphere",
    algorithm="cro",
    algorithm_config=CROConfig.default(n_var=30),
    max_evaluations=100_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 100000 (1, 30)
print(result.optimum_gap < 1e-6)  # True
print(len(result.data["population"]["F"]) <= 100)  # True
```

The result is the best solution, and `result.data["population"]` has the corals that were alive at the end: 100 or some fewer, because the worst ones die now and then. `optimize(problem, algorithm="cro", max_evaluations=100_000)` takes the default operators for the encoding of any problem with one objective.

## How it works

The reef starts with random solutions, the *corals*, in 70% of its squares. Each step:

1. **Makes one larva of each couple.** 90% of the corals, drawn at random, pair up, and each couple gives one larva by crossover (*broadcast spawning*).
2. **Makes one larva of each other coral**, by mutation (*brooding*). All the larvae are evaluated as one batch.
3. **Settles the larvae**, one after another. Each one tries up to 3 random squares, and takes the first one that is empty or whose coral is worse. A larva that finds none is lost.
4. **Copies the best 10% of the corals** (*budding*). The copies settle in the same way and take no evaluation.
5. **Kills the worst 10% of the corals**, with a small probability (*depredation*). Their squares become empty.

| Part | Paper | Configuration field | Default |
| --- | --- | --- | --- |
| squares of the reef | N × M | `pop_size` | 100 |
| share of the squares that starts with a coral | ρ0 | `occupancy` | 0.7 |
| corals that pair up | F<sub>b</sub> | `spawning_fraction` | 0.9 |
| squares that a larva tries | κ | `attempts` | 3 |
| corals that copy themselves | F<sub>a</sub> | `budding_fraction` | 0.1 |
| corals that die | F<sub>d</sub> | `depredation_fraction` | 0.1 |
| probability of depredation in a step | P<sub>d</sub> | `depredation_probability` | 0.1 |
| how that probability changes | | `depredation_schedule` | `"linear"`, from 0 up to its value, or `"constant"` |
| operators | | `crossover`, `mutation` and `repair` | [those of the encoding](#default-operators) |

This builder gives the default configuration for 30 real variables:

```python
from vamos.algorithms import CROConfig

config = (
    CROConfig.builder()
    .pop_size(100)
    .crossover("laplace", prob=1.0, a=0.0, b=0.5)
    .mutation("pm", prob=1 / 30, eta=20.0)
    .occupancy(0.7)
    .spawning_fraction(0.9)
    .attempts(3)
    .budding_fraction(0.1)
    .depredation_fraction(0.1)
    .depredation_probability(0.1)
    .depredation_schedule("linear")
    .build()
)
```

### What the paper leaves open

The parameters are those of the paper, except the attempts, which it does not give: 3 is the value of a later paper of the same authors [2]. The paper also leaves some rules open. VAMOS reads them this way:

- **The best coral never dies**, even if `depredation_fraction` is 1.
- **Couples form at random**, one of the two ways that the paper allows. A couple gives one larva, the first child of the crossover, and a coral that has no partner makes its larva by mutation. A crossover of three parents takes groups of three.
- **A larva draws its squares at random from the whole reef**, so it may try one twice, and the shape of the reef does not matter. An equally good larva does not take the square.
- **The probability of depredation grows with the evaluations**, from 0 to 0.1 at the end of the budget. The paper gives that growth as an example; `"constant"` keeps the probability fixed.

### Default operators

**The paper does not specify the crossover**, so the default one is a choice of VAMOS. A larva comes from the crossover **or** from the mutation, never from both, so by default every couple crosses.

**For real variables, it is Laplace's.** VAMOS compared four crossovers in 36 cases: 12 functions with 5, 10 and 30 variables, 2,000 evaluations per variable and 21 runs. The functions and the rule to choose were fixed before the runs. The differences with SBX are significant for Laplace's and BLX-α (Friedman's test and Holm's correction).

| Crossover | Mean rank, from 1 to 4 | Cases better than SBX | Cases worse than SBX |
| --- | ---: | ---: | ---: |
| `laplace`, scale 0.5 | 1.7 | 23 | 5 |
| `blx_alpha` | 2.0 | 18 | 3 |
| `arithmetic` | 3.0 | 9 | 4 |
| `sbx`, index 20 | 3.3 | | |

Laplace's lost to SBX on Schwefel's function 2.26 with every number of variables, and on two functions with 30 variables. On a function like those, try `.crossover("sbx", prob=1.0, eta=20.0)`.

The mutation is polynomial. The paper uses a Gaussian one, whose deviation is 1% of the range of each variable; with it, the median distance to the optimum on `rastrigin` is 150 after 100,000 evaluations, instead of 0.003. On `sphere` and `schwefel12` it is similar or better. To use it, write `.mutation("gaussian", prob=1.0, sigma=0.01)`.

The other encodings take uniform crossover and bit-flip mutation for binary variables, order crossover and swap mutation for permutations, SBX and polynomial mutation with a step of at least 1 for integers, and the operator of each type for mixed variables. Any other [operator of the encoding](../foundations/intermediate/operators/overview.md) works too. For real variables, [CRO-SL](crosl.md) uses several operators at once and adds a local search.

### Parameters that matter

This is the median distance to the optimum of 25 runs with 20,000 evaluations, when one parameter changes. The functions have 30 variables; for the tour and the assignment it is a percentage of the best known value.

| Change | `sphere` | `rosenbrock` | `rastrigin` | `schwefel226` | `tsp_kroa100` | `qap_tai20a` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.29 | 266 | 35 | 2850 | 143% | 5.1% |
| `spawning_fraction` 0.7 | 1.2 | 273 | 25 | 2200 | 148% | 5.8% |
| `spawning_fraction` 0.5 | 4.2 | 441 | 24 | 2120 | 165% | 5.9% |
| `budding_fraction` 0 | 76 | 13,200 | 74 | 3220 | 168% | 5.7% |
| `depredation_probability` 0 | 0.36 | 302 | 30 | 2810 | 136% | 5.3% |
| `depredation_probability` 1, `"constant"` | 0.13 | 187 | 30 | 2770 | 141% | 5.6% |
| `attempts` 1 | 0.57 | 381 | 30 | 3110 | 141% | 5.4% |
| `attempts` 10 | 0.28 | 329 | 31 | 2570 | 144% | 5.7% |
| `occupancy` 1 | 0.34 | 261 | 31 | 2830 | 140% | 5.1% |

**The two reproductions matter most.** Without budding the search is much slower. A lower `spawning_fraction` mutates more: it helps with many local optima and costs precision elsewhere. The empty squares of the start hardly matter.

### Constraints

A solution is better with less total violation or, at equal violation, with a lower objective. The rule decides the settlement, the budding and the depredation, and needs no penalty weight. `constraint_mode="none"` ignores the constraints.

## Budget

The first corals take 70 evaluations with the default reef, and the budget must cover them. The number of corals changes from step to step, and with it the evaluations of a step: a full reef of 100 squares takes 55. So the budget is a number of **evaluations**, `max_evaluations`, and not of generations; budgets are exact. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria).

You can drive CRO from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

With `engine="numba"`, the settlement of the larvae and the [operators that have a compiled version](../reference/algorithms.md#numba-engine-coverage) run compiled, and the results are the same, bit by bit. 60,000 evaluations of Rastrigin's function take 0.34 seconds with NumPy and 0.26 with Numba, after a compilation of 0.8 seconds the first time. `vamos tune --algorithm cro` searches the operators and the parameters of the reef in the tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective) for real variables; `cro_binary`, `cro_integer`, `cro_permutation` and `cro_mixed` are those of the other encodings. Studio does not offer CRO.

## Comparison with GA and DE

This is the median distance to the optimum of 25 runs with 100,000 evaluations and the default configuration of each algorithm. The functions have 30 variables; for the tours and the assignments it is a percentage of the best known value.

| Problem | CRO | [GA](ga.md) | [DE](de.md) |
| --- | ---: | ---: | ---: |
| `sphere` | **3e-15** | 0.0047 | 4e-8 |
| `schwefel12` | 111 | 244 | **24** |
| `rosenbrock` | 26 | 74 | 22 |
| `rastrigin` | 0.0030 | 0.0029 | 186 |
| `ackley` | **2e-7** | 0.016 | 5e-5 |
| `griewank` | 0.017 | 0.013 | 1e-7 |
| `schwefel226` | 1900 | **592** | 6360 |
| `tsp_kroa100` | 76% | **65%** | |
| `tsp_krob100` | 77% | **61%** | |
| `qap_tai20a` | 5.3% | 5.3% | |
| `qap_tai30a` | 4.9% | 5.0% | |

The best value is in bold where its difference with the others is significant (Wilcoxon's rank-sum test with Holm's correction, 5%).

- **CRO wins** on `sphere` and `ackley`, and beats GA on `schwefel12` and DE on `rastrigin` and `schwefel226`.
- **CRO loses** to GA on `schwefel226` and on the two tours, and to DE on `schwefel12`.
- In the other cases, the difference is not significant.

GA crosses real variables with SBX by default, so the table compares the algorithms with their operators. **VAMOS has algorithms that get closer to the optimum:** [L-SHADE](lshade.md) reaches the optimum of `rosenbrock`, `rastrigin` and `schwefel226` with 300,000 evaluations, and [ILS](ils.md) ends 4% above the optimal tour of `tsp_kroa100` with 100,000.

## Published results

**VAMOS does not repeat the results of the paper**, which does not give the operators of its binary and permutation problems. These are some of them, with the reef and the evaluations of the paper and 30 runs. VAMOS used its default operators: uniform crossover and bit-flip mutation, or order crossover and swap mutation for the tour.

| Problem | Optimum | Paper, mean | CRO of VAMOS, mean | GA of VAMOS, mean |
| --- | ---: | ---: | ---: | ---: |
| Max Ones, 100 bits | 100 | 100 | 100 | 100 |
| Max Ones, 300 bits | 100 | 99.96 | 99.5 | 100 |
| Max Ones, 500 bits | 100 | 99.92 | 97.1 | 100 |
| 3-bit deceptive, 30 bits | 800 | 800 | 751 | 772 |
| 3-bit deceptive, 120 bits | 3200 | 3200 | 2937 | 2953 |
| Tour of Berlin52 | 7542 | 7752 | 10,256 | 9790 |

Max Ones is a percentage of the bits. Other operators and parameters get closer on the tour but do not reach the paper: with inversion mutation the mean is 8532, and 8196 if `spawning_fraction` is also 0.5. A second implementation, written separately from the text of the paper, gives the results of VAMOS on Max Ones. The comparison with the continuous functions of the paper was not run, because it gives two different budgets for them.

## References

[1] Salcedo-Sanz, S., Del Ser, J., Landa-Torres, I., Gil-López, S., & Portilla-Figueras, J. A. (2014). [The Coral Reefs Optimization Algorithm: A Novel Metaheuristic for Efficiently Solving Optimization Problems](https://doi.org/10.1155/2014/739768). *The Scientific World Journal*, 2014, 739768.

[2] Salcedo-Sanz, S., Camacho-Gómez, C., Molina, D., & Herrera, F. (2016). [A Coral Reefs Optimization Algorithm with Substrate Layers and Local Search for Large Scale Global Optimization](https://doi.org/10.1109/CEC.2016.7744242). *2016 IEEE Congress on Evolutionary Computation (CEC)*, 3574–3581.
