---
description: 'GDE3: the third version of Generalized Differential Evolution, with DE/rand/1/bin, constraint-domination, a population that grows and is pruned back by crowding distance, and its agreement with jMetal and Platypus.'
---

# GDE3

**GDE3**, the third evolution step of Generalized Differential Evolution [1], extends differential evolution (DE) to problems with several objectives and constraints. Each generation makes one **trial vector** per member of the population with DE/rand/1/bin, and each trial competes with its **target**, the member it was made for, by **constraint-domination**: the trial replaces a target it weakly constraint-dominates, the target stays when it wins, and when both are feasible and neither dominates the other, **both** go to the next generation. A population that grew this way, to between NP and 2 NP vectors, is **pruned** back to NP by non-dominated sorting and crowding distance, one vector at a time. With one objective and no constraints, GDE3 is the original DE.

**Development after 1.5.2.** GDE3 follows the paper [1]: its DE/rand/1/bin (Eq. 2), its algorithm (Eq. 3), the constraint-domination of its Section 2 and its selection rules; the choices it leaves open are [listed below](#where-the-paper-leaves-a-choice). jMetal and Platypus implement GDE3 too; VAMOS's runs are [compared with theirs](#agreement-with-jmetal-and-platypus).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/gde3.md) · [Results and archives](../reference/algorithms.md#results-and-cardinality)

## Run an example

Use **ZDT1** with 30 variables, the default configuration (NP = **100**, CR = **0.5** and F = **0.5**, jMetal's), **25,000 evaluations**, **NumPy** and **seed 42**.

```python
import numpy as np

from vamos import make_problem_selection, optimize
from vamos.algorithms import GDE3Config

problem = make_problem_selection("zdt1").instantiate()
config = GDE3Config.default()
result = optimize(
    problem,
    algorithm="gde3",
    algorithm_config=config,
    max_evaluations=25_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 25000
print(result.data["generation"])  # 249
print(result.F.shape)  # (100, 2)
print(round(float(np.max(result.F[:, 1] - (1 - np.sqrt(result.F[:, 0])))), 4))  # 0.0006
print(round(float(result.F[:, 0].min()), 4), round(float(result.F[:, 0].max()), 4))  # 0.0 1.0
```

The 100 vectors of the final population are mutually non-dominated, none more than 0.0006 above ZDT1's front `f2 = 1 - sqrt(f1)`, and they cover `f1` from 0 to 1. The initial population takes 100 evaluations and each generation 100 more, so 25,000 evaluations are the initial population and 249 generations. `result.data["population"]` is the final population.

## How it works

**The loop (Eq. 3).** GDE3 evaluates NP random vectors in the bounds, `x_lo + rand[0, 1] (x_hi - x_lo)`. Each generation then:

1. makes a trial vector `u_i` for every target `x_i` of the current population with **DE/rand/1/bin** (Eq. 2): three indices `r1`, `r2` and `r3`, drawn at random, mutually different and different from `i`, and a variable `j_rand`; the trial takes `x_r3 + F (x_r1 - x_r2)` in each variable `j` with `rand_j < CR` or `j = j_rand`, and `x_i`'s value in the others. All the trials come from the population of the generation and are evaluated as one batch;
2. **selects** between each trial and its target, by the rules below;
3. **prunes** a population that grew back to NP.

**The selection.** In the paper's words:

- **Both infeasible:** the trial is selected if it weakly dominates the target in constraint violation space; otherwise the target is.
- **One feasible:** the feasible vector is selected.
- **Both feasible:** the trial is selected if it weakly dominates the target in objective space, so a trial with the same objective values replaces it; the target is selected if it dominates the trial; if neither dominates the other, **both** are selected. The trial joins the population after the NP targets.

**Constraint-domination.** A problem minimizes `f_1 .. f_M` subject to `g_1 .. g_K <= 0`. `a` constraint-dominates `b` when `a` is feasible and `b` is not; when both are infeasible and `a` dominates `b` in constraint violation space, the space of the violations `max(g_k, 0)` of each constraint; or when both are feasible and `a` dominates `b` in objective space. Between two infeasible vectors this is not Deb's rule, which compares the sums of the violations: a vector that violates one constraint less and another more than a second vector neither dominates it nor is dominated by it. With one constraint, the two rules agree.

**The pruning.** The population after a generation holds NP + m vectors, m of them trials that joined it, so between NP and 2 NP. Eq. 3 then removes them one at a time: each time, a vector that constraint-dominates no other and has the smallest crowding distance among the vectors that do not constraint-dominate it, with the crowding distances measured again after each removal (the improved pruning of Kukkonen and Deb, the paper's reference [19]). VAMOS sorts the population into fronts by non-dominated sorting under constraint-domination, as NSGA-II does: the fronts that fit are kept, the fronts after the one that overflows are removed, and the front that overflows loses its least crowded member one at a time, the crowding distances of the members it still has recomputed after each removal. The crowding distance is NSGA-II's, in objective space.

| Paper | Configuration field | Default |
| --- | --- | --- |
| population size NP (at least 4) | `pop_size` | 100, jMetal's |
| crossover rate CR, in [0, 1] | `cr` | 0.5, jMetal's |
| scale factor F, positive | `f` | 0.5, jMetal's |
| (not described) | `repair` | `"auto"`: clipping to the bounds, as jMetal and Platypus |

```python
from vamos.algorithms import GDE3Config

config = GDE3Config.builder().pop_size(100).cr(0.5).f(0.5).build()
```

The paper gives no single setting: it tunes CR and F for each problem "by trying out a couple of different control parameter values" and uses NP = 100 with CR = 0.9 and F = 0.1 on CTP1 and CTP2 (50 generations), with CR = 0.9 and F = 0.5 on a spring design problem (100 generations) and with CR = 0.2 and F = 0.2 on the bi-objective Min-Ex problem (500 generations), and NP = 500 with CR = 0.2 and F = 0.2 on DTLZ1 and DTLZ4 (150 and 50 generations). The defaults are those of jMetal's GDE3 runner, which its `DifferentialEvolutionCrossover` also uses. GDE3 evolves real variables only; it has no mutation operator.

**The result.** With `result_mode="non_dominated"` (the default), `result.X` and `result.F` are the vectors of the final population that no other constraint-dominates: the feasible ones that no feasible one dominates or, when none is feasible, the ones that no other dominates in constraint violation space. `result_mode="population"` returns the whole population. With an [external archive](../reference/algorithms.md#results-and-cardinality), which receives every evaluated trial vector, the result is the archive unless `result_mode="population"`.

## Budget

The initial population takes NP evaluations, or 2 NP with the opposition-based initializer, and the budget must cover them. Each generation takes NP evaluations. Budgets are exact: when fewer than NP evaluations remain, the generation draws its NP trials as usual and evaluates those of the first targets, in population order; the other targets stay. The `n_gen` criterion counts generations of NP evaluations, the initial population included, as for every algorithm, so the paper's `G_max` generations after the initial population are `("n_gen", G_max + 1)`: `("n_gen", 250)` with NP = 100 is 25,000 evaluations. An `("hv", ...)` target is measured on the result's vectors, a live callback gets a generation, and its `should_stop` and a `("max_time", ...)` limit are checked, after each generation.

## Engines

The engine changes the speed of a run, not its result: the NumPy, Numba and MooCore engines give the same runs, which a test checks on an unconstrained and two constrained problems. With `engine="numba"`, the crowding-distance pruning of the front that overflows runs compiled; DE/rand/1/bin, the selection and the non-dominated sorting under constraint-domination are vectorized NumPy on every engine. On ZDT1 with 30 variables and 25,000 evaluations, a run takes 0.53 seconds with NumPy and 0.32 with Numba, and on DTLZ2 1.0 and 0.65 (the best of three runs, one at a time). With NumPy, the pruning takes most of a run: the crowding truncation about half of it and the non-dominated sorting a third. A compiled GDE3 step was not needed.

## Tuning

GDE3's [tuning space](../topics/tuning.md#parameter-spaces-as-grammars) `gde3` samples CR (`de_crossover_rate`, from 0 to 1) and F (`de_scale_factor`, from 0.1 to 1), the initializer, the repair and the external archive; its defaults are `GDE3Config.default()`'s. `pop_size`, NP, is a run setting. `vamos tune --algorithm gde3` tunes it, and Studio offers GDE3 for real variables.

## Where the paper leaves a choice

- **The pruning.** Eq. 3 states each removal as a condition on the vector removed; the text describes it as NSGA-II's sorting "based on non-dominance and crowdedness" with the improved crowding of [19], which VAMOS implements: non-dominated sorting under constraint-domination, then the crowding distance of the front that overflows, recomputed after each removal. A tie between crowding distances removes the first vector in population order: the targets in their order, then the trials that joined, in the order of their targets. Copies of a vector are not treated apart: each has the crowding distance of its place in the sorted front.
- **The crowding distance of an infeasible front** is measured in objective space, as for a feasible one, as in NSGA-II and in jMetal's and Platypus's GDE3. A front is either all feasible or all infeasible, since a feasible vector constraint-dominates every infeasible one.
- **Boundary handling** is not described in the paper. A trial's variable outside its bounds is clipped to the bound (`repair="auto"`), as jMetal and Platypus do; `repair` takes VAMOS's other real repairs.
- **A NaN constraint value** is an infinite violation of that constraint, so the vector is infeasible.
- **The draws.** The donors `r1`, `r2` and `r3` of each target are uniform among the ordered triples of the other indices; the run draws, for the whole population, `r1`, `r2`, `r3`, `j_rand`, then the uniforms `rand_j`, and the repair after them when it draws. `rand_j < CR` is strict, as in the paper, so CR = 0 takes only `j_rand` from the mutant.
- **The last generation** of a budget that is not a multiple of NP evaluates the trials of the first targets (see [Budget](#budget)).
- **The evaluations** of a vector are always complete: the paper's option of skipping the objectives of a vector whose constraints already decide the selection is not implemented, so each trial costs one evaluation.
- **The result** is the final population's first front under constraint-domination (see above).

## Agreement with jMetal and Platypus

jMetal and Platypus both implement GDE3; VAMOS's runs were compared with theirs on ZDT1, ZDT2 and ZDT3 with 30 variables, ZDT4 and ZDT6 with 10, DTLZ1 and DTLZ2 with three objectives (7 and 12 variables), and the constrained CF2 and CF6 of CEC 2009 with 10 variables (one and two constraints). Every framework ran DE/rand/1/bin with NP = 100, CR = 0.5 and F = 0.5, clipping to the bounds, 25,000 evaluations and seeds 1 to 30:

- **VAMOS:** `GDE3Config.builder().pop_size(100).cr(0.5).f(0.5).build()` and the NumPy engine.
- **jMetal** 8.0-SNAPSHOT: `GDE3` with `DifferentialEvolutionCrossover(0.5, 0.5, RAND_1_BIN)` and `DifferentialEvolutionSelection`, as its `GDE3Runner`.
- **Platypus** 1.4.1: `GDE3(problem, population_size=100, variator=DifferentialEvolution(crossover_rate=0.5, step_size=0.5))`. Its ZDT4 declares every variable in [0, 1], so its runs used the bounds of VAMOS and jMetal, [-5, 5] for the last nine.

The three frameworks' problems give the same objective values, to a relative 7e-16, and the same feasible points. Each framework's result is reduced to its feasible vectors that no other dominates (Platypus returns its whole population, jMetal and VAMOS their non-dominated vectors), and its IGD+ is measured against VAMOS's reference front of the problem, with the objectives normalized by the front's ideal and nadir points; the two-sided Mann-Whitney test compares VAMOS's 30 values with each framework's.

| Problem | VAMOS IGD+, mean (std) | median | jMetal IGD+, mean (std) | median | Platypus IGD+, mean (std) | median | `p`, VAMOS vs jMetal | `p`, VAMOS vs Platypus |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZDT1 | 2.43e-3 (2.3e-5) | 2.42e-3 | 2.93e-3 (1.3e-4) | 2.93e-3 | 2.43e-3 (2.1e-5) | 2.42e-3 | 3e-11 | 0.76 |
| ZDT2 | 2.42e-3 (2.3e-5) | 2.42e-3 | 2.89e-3 (9.0e-5) | 2.87e-3 | 2.43e-3 (3.2e-5) | 2.42e-3 | 3e-11 | 0.36 |
| ZDT3 | 1.25e-3 (2.0e-5) | 1.26e-3 | 1.47e-3 (6.0e-5) | 1.46e-3 | 1.25e-3 (1.5e-5) | 1.25e-3 | 3e-11 | 0.25 |
| ZDT4 | 3.87 (0.95) | 3.69 | 3.82 (0.90) | 3.79 | 3.48 (0.87) | 3.45 | 0.97 | 0.15 |
| ZDT6 | 2.54e-3 (1.4e-5) | 2.54e-3 | 3.98e-3 (2.3e-4) | 3.98e-3 | 2.52e-3 (1.2e-5) | 2.52e-3 | 3e-11 | 3e-9 |
| DTLZ1 | 4.03e-2 (2.0e-3) | 4.06e-2 | 4.40e-2 (1.8e-3) | 4.36e-2 | 4.09e-2 (2.0e-3) | 4.05e-2 | 2e-8 | 0.33 |
| DTLZ2 | 3.46e-2 (1.8e-3) | 3.46e-2 | 3.93e-2 (1.5e-3) | 3.94e-2 | 3.56e-2 (1.4e-3) | 3.57e-2 | 5e-10 | 0.02 |
| CF2 | 6.38e-2 (1.5e-2) | 6.98e-2 | 6.27e-2 (1.6e-2) | 7.03e-2 | 6.53e-2 (1.3e-2) | 7.06e-2 | 0.84 | 0.73 |
| CF6 | 6.70e-2 (9.5e-3) | 6.60e-2 | 6.45e-2 (7.7e-3) | 6.34e-2 | 7.17e-2 (1.4e-2) | 6.98e-2 | 0.46 | 0.25 |

- **VAMOS and Platypus agree** on ZDT1, ZDT2, ZDT3, DTLZ1, CF2 and CF6 (`p` from 0.25 to 0.76). On DTLZ2 VAMOS is slightly closer to the front (3.46e-2 and 3.56e-2, `p` = 0.02), and on ZDT6 Platypus is (2.52e-3 and 2.54e-3, `p` = 3e-9).
- **jMetal is behind both** on ZDT1, ZDT2, ZDT3, ZDT6, DTLZ1 and DTLZ2 (`p` < 1e-7 against VAMOS); on CF2 and CF6 the three do not differ (`p` > 0.25).
- **None of the three reaches ZDT4's front** with CR = 0.5 and F = 0.5: every run ends on a local front, with 3 to 6 non-dominated vectors and a hypervolume of 0. The paper tunes CR and F for each problem.
- **The hypervolume** (normalized objectives, reference point 1.1) gives the same picture: VAMOS and Platypus agree (`p` > 0.3) except on DTLZ2 (VAMOS ahead, `p` = 0.03) and ZDT6 (Platypus ahead, 0.6114 and 0.6113, `p` = 2e-8), and jMetal is behind both on the same six problems.

The frameworks differ in their code where the paper is explicit. jMetal prunes with NSGA-II's ranking and crowding selection, which computes the crowding distances once per front instead of after each removal, the improvement of the paper's reference [19] that VAMOS and Platypus implement; a likely reason for its larger IGD+ on the unconstrained problems. jMetal and Platypus compare constraints by the total violation (Deb's rule) instead of each constraint's, and keep both vectors when the trial and its target have the same objective values, where the paper keeps the trial: on ZDT6, whose clipping sets x2 to x10 to their bound 0 so that different trials have the same objective values, jMetal's populations hold copies and only 77 of their 100 vectors are distinct, against 99 for VAMOS and 100 for Platypus, whose crowding distance gives a copy 0 so that copies go first. The two constraint rules give results that do not differ on CF6, whose two constraints make them disagree between some infeasible vectors. **Speed:** one run at a time, the median of seeds 1 to 5, a run took 0.25 to 1.0 seconds with VAMOS (NumPy), 0.1 to 0.2 with jMetal and 3 to 12 with Platypus; every framework repeated its fronts exactly from the seed.

## References

[1] Kukkonen, S., and Lampinen, J. (2005). [GDE3: The third evolution step of generalized differential evolution](https://doi.org/10.1109/CEC.2005.1554717). *2005 IEEE Congress on Evolutionary Computation*, vol. 1, 443–450.
