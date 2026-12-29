---
description: 'PSO, the standard particle swarm of Bratton and Kennedy (2007) for one objective of real variables: ring and global topologies, constriction, what happens at the bounds, exact budgets, and its agreement with the published results.'
---

# PSO

**PSO**, *particle swarm optimization*, optimizes **one objective** of real variables with a swarm of **particles that fly** over the search space. Each particle remembers the best position it has found and is attracted by it and by the best one of its neighbours. This is the **standard** that Bratton and Kennedy defined in 2007 [1], with the **constriction factor** of Clerc and Kennedy [2] instead of the inertia weight. The PSO of 1995 [3] has neither, and is much worse in their results.

**Development after 1.6.0, [experimental](../project/stability-and-versioning.md#algorithms-for-one-objective) at least until VAMOS 2.1.** The algorithm and its default parameters are those of the standard. Its runs are [compared with the results that the paper publishes](#agreement-with-the-published-results). For several objectives, see [SMPSO](smpso.md).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/pso.md) · [Optimize one objective](../guide/single-objective.md)

## Run an example

Use the **Ackley** function with 30 variables, the default configuration, **100,000 evaluations**, **NumPy** and **seed 42**.

```python
from vamos import optimize
from vamos.algorithms import PSOConfig

result = optimize(
    "ackley",
    algorithm="pso",
    algorithm_config=PSOConfig.default(),
    max_evaluations=100_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"], result.X.shape)  # 100000 (1, 30)
print(result.data["generation"])  # 2027
print(result.data["population"]["F"].shape)  # (50, 1)
print(result.optimum_gap < 1e-6)  # True
```

The result is the best position of the swarm, about 1e-08 above the optimum, and `result.data["population"]` has the best one of each particle. `optimize("ackley", algorithm="pso", max_evaluations=100_000)` runs the same configuration.

## How it works

The particles start at random positions, with random velocities. Each generation changes the velocity `v` and the position `x` of every particle, one variable at a time:

```text
v = χ · ( v + c1 · r1 · (p − x) + c2 · r2 · (g − x) )
x = x + v
```

`p` is the best position of the particle, `g` the best one of its neighbourhood, and `r1` and `r2` are new random numbers between 0 and 1. The **constriction factor** χ comes from `c1` and `c2`, whose sum must be more than 4, and makes the swarm converge instead of exploding: 0.72984 for the standard values. The moved particles are evaluated as one batch, and then the best positions change.

| Paper | Configuration field | Default |
| --- | --- | --- |
| particles (at least 2) | `pop_size` | 50 |
| *lbest*, a ring where each particle has two neighbours, or *gbest*, the whole swarm | `topology` | `"ring"`, or `"global"` |
| attraction to the best position of the particle | `c1` | 2.05 |
| attraction to that of its neighbourhood | `c2` | 2.05 |
| largest velocity, as a fraction of the range of each variable | `vmax_fraction` | 0.5 |

```python
from vamos.algorithms import PSOConfig

config = PSOConfig.builder().pop_size(50).topology("ring").c1(2.05).c2(2.05).vmax_fraction(0.5).build()
```

**The topology is the main choice.** Good news crosses the ring slowly, so the swarm explores for longer; with `"global"`, every particle follows the best one, which converges in fewer evaluations and stops more often at a local optimum. Bratton and Kennedy recommend testing both.

### Bounds

**A particle outside the bounds is not evaluated.** It keeps its velocity and flies on until the attraction of the best positions, which are inside, brings it back. A generation therefore takes at most one evaluation per particle, and fewer when some are outside. It also works when the optimum is on a bound, although more particles are then outside, and the search is less precise when many variables are at their bounds.

With the best position on the bounds of tens of variables, such as a known solution given as the start, the particles pass some bound at almost every move, and the whole swarm could stay outside for ever. **After 100 moves in a row without any particle inside**, each one therefore lands on the bounds that it has passed, with no velocity in those variables, and the whole swarm is evaluated. The papers do not cover this case. Runs from a random start do not reach it: with 100 variables, the longest flight of 30 runs was 27 moves.

### Constraints

The best positions follow Deb's feasibility rule: less total violation first, then a lower objective. `constraint_mode="none"` ignores the constraints.

## Budget

The initial swarm takes `pop_size` evaluations, and the budget must cover them. Budgets are exact: in the last generation, only the first particles are evaluated when fewer evaluations remain. The evaluations of a generation vary, so `n_gen` gives no budget and PSO rejects it. A run can also stop at a [target or when it stagnates](../guide/single-objective.md#stop-at-the-first-of-several-criteria), which is useful here: a swarm that has converged does not start again.

The command line has `--population-size` particles, 100 when it is not given. You can drive PSO from outside with `initialize`, `ask` and `tell`: with the same evaluations, the loop gives the same result as a run.

## Engines and tuning

PSO is vectorized NumPy. With `engine="numba"`, the moves of the swarm run compiled, and the run is the same, bit by bit. 100,000 evaluations of Ackley's function take about 0.26 seconds with NumPy and 0.16 with Numba, after a compilation of about 1.4 seconds the first time. `vamos tune --algorithm pso` searches the topology, the weights and the largest speed in its tuning [space](../topics/tuning.md#spaces-of-the-algorithms-for-one-objective); Studio does not offer PSO.

**PSO is a baseline, not the first choice for a hard problem.** After 300,000 evaluations with 30 variables, the median distance to the optimum of 25 runs is 10 on `rosenbrock`, 53 on `rastrigin` and 4240 on `schwefel226`. [L-SHADE](lshade.md) reaches the three optima.

## Agreement with the published results

Bratton and Kennedy [1, Table III] give the mean error after 300,000 evaluations of 30 runs, on nine functions of 30 variables and five of 2 or 4, with its standard error in brackets. The swarm starts in a corner of the space that leaves the optimum out. VAMOS ran the same with seeds 1 to 30; a value below 1e-8 counts as 0, as in the paper:

| Function | Ring, paper | Ring, VAMOS | Global, paper | Global, VAMOS |
| --- | ---: | ---: | ---: | ---: |
| f1, sphere | 0 | 0 | 0 | 0 |
| f2, Schwefel 1.2 | 0.126 (0.018) | 0.121 (0.015) | 0 | 0 |
| f3, Rosenbrock | 12.7 (1.2) | 9.5 (3.5) | 8.2 (2.8) | 7.3 (2.9) |
| f4, Schwefel 2.26 | 3360 (34) | 3357 (30) | 3508 (33) | 3797 (55) |
| f5, Rastrigin | 144.8 (4.4) | 139.8 (5.1) | 140.5 (4.9) | 134.7 (7.9) |
| f6, Ackley | 17.6 (1.0) | 17.6 (1.1) | 17.7 (1.0) | 15.7 (1.3) |
| f7, Griewank | 0.0009 (0.0005) | 0 | 0.031 (0.006) | 0.015 (0.004) |
| f8, penalized 1 | 0 | 0 | 0.16 (0.05) | 0.23 (0.08) |
| f9, penalized 2 | 0 | 0 | 0.0040 (0.0016) | 0.0087 (0.0037) |
| f10, camel back | 0 | 0 | 0 | 0 |
| f11, Goldstein–Price | 0 | 0 | 0 | 0 |
| f12, Shekel 5 | 2.53 (0.47) | 5.05 (0.00) | 4.59 (0.28) | 5.05 (0.00) |
| f13, Shekel 7 | 1.06 (0.39) | 4.75 (0.29) | 4.47 (0.37) | 5.27 (0.00) |
| f14, Shekel 10 | 0.54 (0.30) | 4.11 (0.42) | 3.83 (0.47) | 5.36 (0.00) |

**The ring agrees on the first eleven functions.** The three of Shekel depend on the **initial velocities**, which the paper only calls random. Their variables go from 0 to 10, and VAMOS draws velocities from −5 to 5, so that moving the problem along an axis does not change a run. A copy of VAMOS that draws them from 0 to 10, as the positions, gives 2.53 (0.47), 1.76 (0.46) and 0.18 (0.18) with the ring, close to the paper. For the other functions, whose bounds are symmetric, both ways are the same. The global topology agrees too, except on f4 and on those of Shekel, where the paper is better with either choice of the velocities.

## Where the paper leaves a choice

- **The whole swarm moves at once.** The pseudocode of the paper updates the best positions after each particle. VAMOS does it after each generation, so that the particles are evaluated as a batch.
- **A particle is part of its neighbourhood**, and on a tie it prefers itself.
- **The largest velocity.** The paper recommends "a very generous" one, citing a study, and does not say which it used. Half the range is the value that repeats its results: without a limit, Rastrigin's function gives 170 instead of 145.
- **The start.** Bratton and Kennedy start the swarm in a part of the space only to compare algorithms, and say that applications do not need it. VAMOS starts it over the whole space; an `initializer` gives any other start.

## References

[1] Bratton, D., and Kennedy, J. (2007). [Defining a standard for particle swarm optimization](https://doi.org/10.1109/SIS.2007.368035). *2007 IEEE Swarm Intelligence Symposium*, 120–127.

[2] Clerc, M., and Kennedy, J. (2002). [The particle swarm — explosion, stability, and convergence in a multidimensional complex space](https://doi.org/10.1109/4235.985692). *IEEE Transactions on Evolutionary Computation*, 6(1), 58–73.

[3] Kennedy, J., and Eberhart, R. (1995). [Particle swarm optimization](https://doi.org/10.1109/ICNN.1995.488968). *Proceedings of ICNN'95 — International Conference on Neural Networks*, 4, 1942–1948.
