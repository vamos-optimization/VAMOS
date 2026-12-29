---
description: 'CRO-SL, coral reefs optimization with substrate layers for one objective of real variables: several operators at once in one population, with a local search and restarts, its default parameters, its comparison with CRO, DE and L-SHADE, and its comparison with the published results.'
---

# CRO-SL

**CRO-SL**, *coral reefs optimization with substrate layers*, optimizes **one objective of real variables** with **several operators at once**. It is [CRO](cro.md) with the squares of the reef shared out among several *substrates*, and **a coral makes its larva in the way of the substrate where it lives**: with the improvisation of harmony search, a mutation of differential evolution, a crossover or Gaussian noise. A **local search** improves the best larvae, and a **restart** renews a reef whose corals have become alike. Salcedo-Sanz et al. proposed it in 2016 [1] for problems with 1000 variables.

**Development after 1.6.0.** CRO-SL is [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective), at least until VAMOS 2.1: its parameters and its defaults may change. The paper leaves [several rules open](#what-the-paper-leaves-open), and VAMOS [repeats its results only in part](#published-results).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/crosl.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **sphere** function with 30 variables, the default configuration, **50,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import CROSLConfig

result = optimize(
    "sphere",
    algorithm="crosl",
    algorithm_config=CROSLConfig.default(n_var=30),
    max_evaluations=50_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 50000 (1, 30)
print(result.optimum_gap < 1e-6)  # True
print(len(result.data["population"]["F"]) <= 100)  # True
```

The result is the best solution, and `result.data["population"]` has the corals that were alive at the end. A problem with integer, binary, permutation or mixed variables is an error that names [CRO](cro.md), which takes every encoding.

## How it works

The reef starts with random solutions, the *corals*, in 70% of its squares, and each square belongs to a substrate. Each step:

1. **Makes one larva of each coral that spawns**, 97% of them, in the way of its substrate. A substrate with a crossover pairs up its corals, and each couple gives one larva.
2. **Makes one larva of each other coral**, by polynomial mutation (*brooding*). All the larvae are evaluated as one batch.
3. **Every 5 steps, searches around the best larva of each substrate** since the last search, if it is better than the worst coral. The solution found takes the place of its larva or, if the larva is not in the reef, that of the worst coral when it is better.
4. **Settles the larvae**, copies the best corals and kills some of the worst ones, as [CRO](cro.md#how-it-works) does.
5. **Restarts the reef** when the best objective has improved less than 0.001 in the last 5 steps and the objectives of the best and the worst corals differ in 2% or less. The best coral stays, and the others are new random solutions.

### Substrates

| Name | Larva | Parameters and their defaults |
| --- | --- | --- |
| `harmony` | Harmony search [2]: each variable takes the value of a random coral with probability `memory_rate`, and then moves up to `width` times its range with probability `adjust_rate`; otherwise, it takes a random value | `memory_rate=0.95`, `adjust_rate=0.1`, `width=0.01` |
| `differential` | The mutation of [DE](de.md): a random coral plus `f` times the difference between other two | `f=0.6` |
| `two_point` | The variables between two random cuts come from the second parent, and the others from the first | |
| `multi_point` | The same with `points` cuts: the parents take turns | `points=4` |
| `gaussian` | The coral plus Gaussian noise, whose deviation goes from `start` to `end` times the range during the run; each variable changes with probability `prob` | `start=0.2`, `end=0.02`, `prob=1.0` |
| a real [crossover](../foundations/intermediate/operators/overview.md) of VAMOS, such as `laplace` or `sbx` | The first child of the crossover | those of the operator |

The default ones are the six of the paper: these five, and a second `gaussian` whose deviation grows from 0.02 to 0.2. **Any list of substrates works**, also one with the same name twice:

```python
from vamos.algorithms import CROSLConfig

config = (
    CROSLConfig.builder()
    .pop_size(100)
    .substrate("harmony", memory_rate=0.95, adjust_rate=0.1, width=0.01)
    .substrate("differential", f=0.6)
    .substrate("two_point")
    .substrate("gaussian", start=0.2, end=0.02)
    .substrate("multi_point", points=4)
    .substrate("gaussian", start=0.02, end=0.2)
    .mutation("pm", prob=1 / 30, eta=20.0)
    .occupancy(0.7)
    .spawning_fraction(0.97)
    .attempts(3)
    .budding_fraction(0.1)
    .depredation_fraction(0.1)
    .depredation_probability(0.1)
    .depredation_schedule("linear")
    .local_search(interval=5, evaluations=None, step=0.1)
    .restart(steps=5, improvement=1e-3, diversity=0.02)
    .build()
)
```

**With one crossover as its only substrate, no local search and no restart, CRO-SL is CRO**, bit by bit: `.substrate("laplace", prob=1.0, a=0.0, b=0.5).local_search(None).restart(None)` with the other parameters of `CROConfig` gives the same run.

In a [configuration file](../guide/cli.md), the parameters go under the name of the algorithm. There `null` keeps the default, so **0 leaves out the local search or the restart**:

```yaml
version: "1"
defaults:
  problem: rosenbrock
  algorithm: crosl
  max_evaluations: 100000
  crosl:
    substrates:
      - harmony
      - {method: differential, f: 0.5}
      - {method: sbx, prob: 0.9, eta: 20}
    local_search_interval: 5
    restart_steps: 0
```

### Local search

It is MTS-LS1 [3], which changes one variable at a time. It subtracts a step from the variable; if the solution is not better, it adds half of the step instead. When a pass over all the variables improves nothing, the step halves. Each substrate has its own step, which starts at 0.1 times the range of each variable, and the next search goes on with the same step and from the next variable.

A search takes up to **two evaluations for each variable**, the 2000 of the paper for its 1000 variables. `.local_search(interval, evaluations, step)` changes it, and `.local_search(None)` leaves it out.

### What the paper leaves open

The paper gives the reef, the shares, the attempts, the probability of depredation, the local search, the restart and the names of the substrates. VAMOS decides the rest:

- **The reef has 100 squares** by default. The paper uses 240 for 1000 variables. VAMOS compared both in 36 cases: 12 functions with 5, 10 and 30 variables, 2,000 evaluations per variable and 21 runs, with the functions and the rule to choose fixed before the runs. With 100 squares the result is significantly better in 19 cases and worse in 2, both on a rotated Rastrigin's function. For many variables, try `.pop_size(240)`.
- **The Gaussian substrates change every variable.** The same comparison tried a probability of 1/n for each one, and it did not meet the rule.
- **The parameters of the other substrates**: those of `harmony` come from its first paper [2], except the width, and `multi_point` has four cuts. `differential` has no crossover, because the paper only names the mutation.
- **The second Gaussian deviation grows.** The paper says so, but prints the values of the one that falls.
- **The local search starts from the best larva of each substrate.** The paper says it twice, and once *the solution with the best improvement*. The first reading gives results closer to the published ones.
- **The first step of the local search** is 0.1 times the range of each variable. The paper gives a number, 20, for every function: 0.1 times the range on those in [-100, 100], but **2 times the range on Rastrigin's**, in [-5, 5], and 0.3 on Ackley's, in [-32, 32]. VAMOS depends on the range, so that a change of units does not change the run. `step=2.0` gives the paper's on Rastrigin's function, and there the result [is close to the published one](#published-results).
- **The squares go to the substrates in turn.** The larvae settle at random in the whole reef, so the shape of the substrates does not matter. A coral with no partner in its substrate makes its larva by mutation.

### Parameters that matter

This is the median distance to the optimum of 25 runs with 20,000 evaluations and 30 variables, when one part changes.

| Change | `sphere` | `schwefel12` | `rosenbrock` | `rastrigin` | `schwefel226` | `ackley` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 6e-4 | 731 | 9.1 | 13 | 592 | 0.0087 |
| `.local_search(None)` | 2.8 | 2900 | 509 | 22 | 141 | 2.5 |
| `interval` 1 | 0.0068 | 1410 | 24 | 12 | 930 | 0.047 |
| `interval` 20 | 0.65 | 1840 | 155 | 12 | 249 | 0.33 |
| `evaluations` 30, one for each variable | 0.032 | 1440 | 75 | 10 | 243 | 0.055 |
| `evaluations` 300, ten for each variable | 2e-8 | 546 | 4.1 | 17 | 1370 | 5e-5 |
| `step` 0.01 | 0.0011 | 413 | 85 | 27 | 500 | 4.8 |
| `step` 0.5 | 0.0029 | 944 | 27 | 22 | 744 | 0.015 |
| `pop_size` 240 | 1.6 | 2090 | 165 | 13 | 625 | 0.71 |
| `spawning_fraction` 0.7 | 7e-4 | 1170 | 5.7 | 9.4 | 713 | 0.011 |
| without `harmony` | 8e-5 | 727 | 4.5 | 28 | 3270 | 0.0028 |
| without `differential` | 0.0024 | 3830 | 39 | 11 | 261 | 0.013 |

**The local search matters most.** More evaluations in each search help on four functions, and hurt on `rastrigin` and `schwefel226`, which have many local optima. **Two substrates matter more than the others**: without `harmony` the results are worse on `rastrigin` and `schwefel226`, whose variables are independent, and without `differential` on `schwefel12` and `rosenbrock`, whose variables are not. To leave out the restart or one of the other four substrates changes less.

### Constraints

A solution is better with less total violation or, at equal violation, with a lower objective. The rule decides everything that CRO decides with it, the local search and the restart: while no coral is feasible, the violation takes the place of the objective. `constraint_mode="none"` ignores the constraints.

## Budget

The first corals take 70 evaluations with the default reef, and the budget must cover them. The evaluations of a step change with the number of corals and with the local search, so the budget is a number of **evaluations**, `max_evaluations`, and not of generations; budgets are exact. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria).

You can drive CRO-SL from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run. **During a local search the batches are small**, one solution for each substrate, up to 6 by default. If each evaluation is slow and you evaluate in parallel, a longer `interval` or `.local_search(None)` uses the processors better.

## Engines and tuning

With `engine="numba"`, the settlement of the larvae, the polynomial mutation and the crossovers of VAMOS that have a compiled version run compiled, and the results are the same, bit by bit. The five substrates of CRO-SL and the local search use NumPy. 60,000 evaluations of Rastrigin's function take 0.6 seconds with NumPy and 0.5 with Numba, after a compilation of 1.3 seconds the first time. `vamos tune --algorithm crosl` searches which substrates to use, their parameters, those of the reef, the local search and the restart in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective); Studio does not offer CRO-SL.

## Comparison with CRO, DE and L-SHADE

This is the median distance to the optimum of 25 runs with 100,000 evaluations, 30 variables and the default configuration of each algorithm.

| Function | CRO-SL | [CRO](cro.md) | [DE](de.md) | [L-SHADE](lshade.md) |
| --- | ---: | ---: | ---: | ---: |
| `sphere` | 7e-26 | 3e-15 | 4e-8 | 5e-26 |
| `schwefel12` | 0.0045 | 111 | 24 | 2e-11 |
| `rosenbrock` | **0.05** | 26 | 22 | 11 |
| `rastrigin` | 5.3 | 0.003 | 186 | 0.0055 |
| `ackley` | **7e-14** | 2e-7 | 5e-5 | 1e-13 |
| `griewank` | 0.01 | 0.017 | 1e-7 | 0 |
| `schwefel226` | 0.0066 | 1900 | 6360 | 0.0085 |

The value of CRO-SL is in bold where it is better than the other three. These are the significant differences (Wilcoxon's rank-sum test with Holm's correction, 5%):

- **With CRO**, it wins on five functions, loses on `rastrigin`, where it stops at a local optimum in almost every run, and ties on `griewank`.
- **With DE**, it wins on six, and ties on `griewank`.
- **With L-SHADE**, it wins on `rosenbrock` and `ackley`, loses on `schwefel12`, `rastrigin` and `griewank`, and ties on the other two.

**The median of `rosenbrock` changes much with the seeds**: with 25 others, CRO-SL gets 0.6 and CRO 11.

Without its local search, it is worse on five of the seven functions. The restart changes nothing significant but on `schwefel226`, where the run without it is better.

## Published results

**VAMOS repeats the results of the paper only in part.** The paper runs the 15 functions of 1000 variables of a benchmark for large problems [4], with 3 million evaluations, and VAMOS does not include them. This comparison has the five that need nothing but a shift of the optimum, written from their definitions with a random shift; the others need the files of the benchmark. VAMOS made 3 runs with a reef of 240 squares, as in the paper, which made 25.

| Function | Paper: best | Median | Worst | VAMOS: best | Median | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f<sub>1</sub>, ellipsoid | 9.6e5 | 1.3e6 | 4.4e6 | 6.2e5 | 2.7e6 | 2.4e7 |
| f<sub>2</sub>, Rastrigin | 836 | 1010 | 1080 | 3000 | 3230 | 3320 |
| f<sub>2</sub>, with the paper's step, `step=2.0` | | | | 1040 | 1060 | 1170 |
| f<sub>3</sub>, Ackley | 20.1 | 20.1 | 20.2 | 20.1 | 20.1 | 20.2 |
| f<sub>12</sub>, Rosenbrock | 1470 | 2320 | 9690 | 73 | 151 | 164 |
| f<sub>15</sub>, Schwefel 1.2 | 1.3e7 | 2.0e7 | 2.2e7 | 2.3e8 | 2.4e8 | 3.2e8 |

- **At the end of the run**, VAMOS is better on f<sub>12</sub> and equal on f<sub>3</sub>. On f<sub>1</sub>, its best run is better than any of the paper, and its median is twice as high. On f<sub>15</sub> it is 12 times higher.
- **On f<sub>2</sub>, the difference is the first step of the local search.** With the default of VAMOS the median is 3 times higher; with the step of the paper, 5% higher. A long step crosses the local optima of that function. On f<sub>3</sub> the paper's step gives the same result as the default. It does not help on every problem: with 30 variables and 100,000 evaluations, the median of `rastrigin` is 5.3 with the default, and 9 with a step of 0.5 or 1.
- **At 120,000 evaluations**, VAMOS is behind on all five. On f<sub>1</sub>, its median is 7.3e8 and that of the paper 3.4e7.

VAMOS follows the text of both papers, which give each search one step for all the variables. With a step for each variable, which neither paper describes, two trial runs gave results like those of the paper at 120,000 evaluations on f<sub>1</sub> and f<sub>12</sub>, but no better ones on f<sub>15</sub>. So on those functions the program of the authors may differ from the text.

## References

[1] Salcedo-Sanz, S., Camacho-Gómez, C., Molina, D., & Herrera, F. (2016). [A Coral Reefs Optimization Algorithm with Substrate Layers and Local Search for Large Scale Global Optimization](https://doi.org/10.1109/CEC.2016.7744242). *2016 IEEE Congress on Evolutionary Computation (CEC)*, 3574–3581.

[2] Geem, Z. W., Kim, J. H., & Loganathan, G. V. (2001). [A New Heuristic Optimization Algorithm: Harmony Search](https://doi.org/10.1177/003754970107600201). *Simulation*, 76(2), 60–68.

[3] Tseng, L.-Y., & Chen, C. (2008). [Multiple Trajectory Search for Large Scale Global Optimization](https://doi.org/10.1109/CEC.2008.4631210). *2008 IEEE Congress on Evolutionary Computation (CEC)*, 3052–3059.

[4] Li, X., Tang, K., Omidvar, M. N., Yang, Z., & Qin, K. (2013). *Benchmark Functions for the CEC'2013 Special Session and Competition on Large-Scale Global Optimization*. Technical report, RMIT University.
