---
description: 'PAES: the Pareto Archived Evolution Strategy, a (1+1) evolution strategy with an archive of non-dominated solutions and an adaptive grid, its acceptance rules and its agreement with jMetal and Platypus.'
---

# PAES

The **Pareto Archived Evolution Strategy** [1, 2] is a (1+1) evolution strategy for multi-objective problems: it keeps **one current solution** and an **archive** of non-dominated solutions, and each step mutates a copy of the current solution. When neither the current solution nor the mutant dominates the other, the archive decides: it rejects a mutant that one of its members dominates, and otherwise an **adaptive grid** over the objective space tells which of the two lies in the less crowded region. The result is the archive. Knowles and Corne proposed PAES as the simplest non-trivial baseline for Pareto optimization, against which more involved algorithms can be compared.

**Development after 1.5.2.** PAES follows the 1999 paper [1]: its Figure 1 (the main loop), its Figure 2 (the archiving and acceptance logic) and the text on the grid and its parameters; the choices it leaves open are [listed below](#where-the-paper-leaves-a-choice). jMetal and Platypus implement PAES too; VAMOS's runs are [compared with theirs](#agreement-with-jmetal-and-platypus).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/paes.md) · [Results and archives](../reference/algorithms.md#results-and-cardinality)

## Run an example

Use **ZDT1** with 30 variables, the default configuration (an archive of **100** solutions, a grid of **5** bisections per objective, polynomial mutation with probability `1/n` and distribution index 20), **25,000 evaluations**, **NumPy** and **seed 42**.

```python
import numpy as np

from vamos import make_problem_selection, optimize
from vamos.algorithms import PAESConfig

problem = make_problem_selection("zdt1").instantiate()
config = PAESConfig.default(n_var=problem.n_var)
result = optimize(
    problem,
    algorithm="paes",
    algorithm_config=config,
    max_evaluations=25_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 25000
print(result.data["generation"])  # 249
print(result.F.shape)  # (100, 2)
gap = result.F[:, 1] - (1 - np.sqrt(result.F[:, 0]))
print(bool(gap.max() < 0.02))  # True
print(bool(result.F[:, 0].max() - result.F[:, 0].min() > 0.9))  # True
```

The archive filled: `result.F` holds its 100 solutions, mutually non-dominated, all within 0.02 of ZDT1's front `f2 = 1 - sqrt(f1)` (about 0.006 above it) and spread over more than 0.9 of the range of `f1`. The example prints these properties rather than the values themselves: NumPy's floating-point functions, such as the power function of the polynomial mutation, may differ in their last bit from one machine to another, and over 25,000 steps of a single current solution such a bit sends the run along another path of the same quality. `result.data["current"]` is the final current solution, and `result.data["population"]` the archive. A generation is `pop_size` mutants, so 24,999 mutants after the initial solution make 249 full generations and a shorter last one.

## How it works

**The loop.** PAES evaluates a random initial solution, which starts the archive and is the current solution `c`. Each step mutates a copy of `c` into `m`, evaluates it and compares the two (Figure 1):

- **`c` dominates `m`:** `m` is discarded.
- **`m` dominates `c`:** `m` becomes the current solution and is offered to the archive ("acceptance is simple if one solution dominates the other").
- **Neither dominates:** the archive decides (Figure 2).

**The archive's decision.** In this order:

- **A member dominates `m`, or has its objective values:** `m` is rejected. The archive holds no repeated objective vectors, as in the paper.
- **`m` dominates members:** they leave the archive, `m` joins it and becomes the current solution.
- **The archive is not full:** `m` joins it.
- **The archive is full:** `m` joins it only if its grid cell holds fewer members than the most crowded cell ("so long as its own grid-location count is lower"), and then replaces a member of the most crowded cell; otherwise `m` is rejected.
- **`m` joined:** it becomes the current solution when its cell holds fewer archive members than the cell of `c`; otherwise `c` stays.

The archive therefore always holds at most `pop_size` mutually non-dominated solutions, the paper's `refpop`.

**The adaptive grid.** Each objective's range over the archive is bisected `bisections` times, into `2 ** bisections` intervals, so the objective space has `2 ** (bisections * n_obj)` cells: the paper divides the space "five times so that it is divided into (2⁵)³ = 32768 cubes" with three objectives. The crowding of a point is the number of archive members in its cell. The grid adapts to the archive: its bounds are the smallest and largest value of each objective over the archive, recomputed for every decision. A value on the boundary between two intervals belongs to the lower one, as in jMetal's `AdaptiveGrid`. VAMOS keeps only the occupied cells, so the number of objectives does not limit `bisections`, which may be from 1 to 30.

**Constraints.** The paper has no constraints. VAMOS compares solutions by constrained dominance, as jMetal's PAES: the smaller overall violation (the sum of the positive constraint values) dominates, and equal violations fall back to Pareto dominance. The archive then holds the feasible solutions once there are any. A NaN constraint counts as an infinite violation. `constraint_mode="none"` ignores the constraints.

| Paper | Configuration field | Default |
| --- | --- | --- |
| archive size `refpop` | `pop_size` | 100, the paper's and jMetal's |
| subdivisions of the space | `bisections` | 5, the paper's and jMetal's |
| mutation | `mutation` | polynomial, probability `1/n`, distribution index 20, as jMetal's PAES |

```python
from vamos.algorithms import PAESConfig

config = PAESConfig.builder().pop_size(100).bisections(5).mutation("pm", prob="1/n", eta=20.0).build()
```

PAES varies by mutation alone, so it runs every encoding of VAMOS: real variables take any real-coded mutation and repair (clipping by default); binary, integer and mixed variables take the mutation of the shared encoding table by default; and a permutation swaps two positions at every step, instead of the table's one step in ten, which would spend most of the evaluations on copies of the current solution. A mutation that leaves the solution unchanged still costs an evaluation, as in jMetal.

**The result.** `result.X` and `result.F` are the archive, at most `pop_size` solutions, in every result mode: the archive is PAES's population and its output. With an [external archive](../reference/algorithms.md#results-and-cardinality), which receives every evaluated mutant, the result is the external archive unless `result_mode="population"`.

## Budget

The initial solution takes one evaluation, whatever `pop_size` is, so any positive budget runs; with the opposition-based initializer, it takes two. Each step then takes one evaluation, and budgets are exact. The `n_gen` criterion counts generations of `pop_size` evaluations, as for every algorithm, so `("n_gen", 250)` with an archive of 100 is 25,000 evaluations. A generation is `pop_size` mutants after the initial solution: an `("hv", ...)` termination is checked, on the rows the result reports, and a live callback gets a generation at the end of each one, and the mutants of a generation that the budget cuts short as one more. A live callback's `should_stop` and a `("max_time", ...)` limit are checked after every step.

## Engines

The engine changes the speed of a run, not its result: the NumPy, Numba and MooCore engines give the same runs. With `engine="numba"`, PAES compiles its default mutation (polynomial, then clipping) and the numerical work of each step: the comparisons with the current solution and the archive, and the grid's crowding. Other mutations go through the variation pipeline. On ZDT1 with 30 variables and 25,000 evaluations, a run takes 0.6 seconds with Numba and 1.8 with NumPy (the best of three runs, one at a time); with Numba, most of that time is the evaluation of each mutant, one at a time.

## Tuning

PAES has one [tuning space](../topics/tuning.md#parameter-spaces-as-grammars) per encoding: `paes`, `paes_binary`, `paes_integer`, `paes_permutation` and `paes_mixed`. They sample `bisections` from 2 to 8, the mutations of the encoding with their parameters, the external archive and, for real variables, the initializer and the repair; their defaults are `PAESConfig.default()`'s. `pop_size`, the size of the archive, is a run setting. `vamos tune --algorithm paes` tunes the real-coded space, and Studio offers PAES for every encoding.

## Where the paper leaves a choice

- **A mutant that dominates the current solution** is offered to the archive by the rules of Figure 2: it joins a full archive only from a less crowded cell, unless it dominates a member. It becomes the current solution in any case.
- **Repeated objective vectors.** A mutant with the objective values (and the violation) of an archive member is rejected, as "repeated phenotypes are always removed from the archive list".
- **The grid's bounds** are those of the archive at each decision; to decide on a full archive, those of the archive and the mutant. The paper does not say when the grid adapts; jMetal and Platypus recompute it only when a solution falls outside it or a cell empties, so their bounds may be wider than the archive.
- **"Would candidate increase diversity"** is the text's rule: the mutant's cell holds fewer members, the mutant not counted, than the most crowded cell.
- **Which member leaves a full archive:** one of the members of the most crowded cells, drawn uniformly at random; the paper says "one of the archived solutions with the highest grid-location count".
- **"Less crowded than the current solution"** is strict, counted after the mutant joined the archive. A current solution outside the grid, which can happen once it has left the archive, lies in no member's cell, so the mutant does not replace it this way.
- **Constraints, NaN constraint values and the mutation** of other encodings are VAMOS's choices, described above.

## Agreement with jMetal and Platypus

jMetal and Platypus both implement PAES; VAMOS's runs were compared with theirs on ZDT1, ZDT2 and ZDT3 with 30 variables, ZDT4 and ZDT6 with 10, and DTLZ1 and DTLZ2 with three objectives (7 and 12 variables). Every framework ran an archive of 100, a grid of 32 intervals per objective (5 bisections; Platypus's `divisions=32`), polynomial mutation with probability `1/n` and distribution index 20 with clipping, 25,000 evaluations and seeds 1 to 30:

- **VAMOS:** `PAESConfig.default(pop_size=100, n_var=n)` and the NumPy engine.
- **jMetal** 8.0-SNAPSHOT: `new PAES<>(problem, 25000, 100, 5, new PolynomialMutation(1.0 / n, 20.0))`.
- **Platypus** 1.4.1: `PAES(problem, divisions=32, capacity=100, variator=PM(1/n, 20))`. Its ZDT4 declares every variable in [0, 1], so its runs used the bounds of VAMOS and jMetal, [-5, 5] for the last nine.

The three frameworks' problems give the same objective values, to a relative 7e-16. The IGD+ of each final archive is measured against VAMOS's reference front of the problem (jMetal's), with the objectives normalized by the front's ideal and nadir points; the two-sided Mann-Whitney test compares VAMOS's 30 values with each framework's.

| Problem | VAMOS IGD+, mean (std) | median | jMetal IGD+, mean (std) | median | Platypus IGD+, mean (std) | median | `p`, VAMOS vs jMetal | `p`, VAMOS vs Platypus |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZDT1 | 5.20e-3 (3.84e-3) | 3.84e-3 | 2.82e-2 (5.63e-2) | 5.03e-3 | 2.16e-2 (1.01e-2) | 1.92e-2 | 0.003 | 2e-10 |
| ZDT2 | 8.24e-3 (2.03e-2) | 3.89e-3 | 3.44e-2 (3.71e-2) | 1.92e-2 | 2.74e-2 (1.24e-2) | 2.14e-2 | 3e-7 | 1e-9 |
| ZDT3 | 3.36e-2 (3.43e-2) | 1.47e-2 | 8.43e-2 (7.52e-2) | 7.82e-2 | 5.30e-2 (4.36e-2) | 6.17e-2 | 0.016 | 0.034 |
| ZDT4 | 1.13e-2 (9.59e-3) | 8.93e-3 | 4.05e-2 (3.11e-2) | 3.05e-2 | 5.18e-2 (1.09e-1) | 1.93e-2 | 4e-8 | 1e-6 |
| ZDT6 | 1.52e-2 (6.11e-2) | 4.07e-3 | 8.56e-3 (1.98e-2) | 4.08e-3 | 1.25e-2 (2.81e-2) | 5.49e-3 | 0.40 | 2e-9 |
| DTLZ1 | 1.16e-1 (5.24e-2) | 1.00e-1 | 1.89e-1 (8.05e-2) | 1.76e-1 | 1.70e-1 (1.26e-1) | 1.24e-1 | 2e-4 | 0.12 |
| DTLZ2 | 2.29e-1 (5.45e-2) | 2.33e-1 | 2.90e-1 (5.78e-2) | 2.96e-1 | 2.07e-1 (3.99e-2) | 2.02e-1 | 1e-4 | 0.068 |

- **VAMOS's archives are the closest to the front on ZDT1 to ZDT4 and DTLZ1,** by mean and median, with `p < 0.05` against both frameworks on ZDT1 to ZDT4; on DTLZ1, against jMetal only. On ZDT1, jMetal's median is close to VAMOS's, and a few poor runs raise its mean.
- **On ZDT6, VAMOS and jMetal agree** (medians 4.07e-3 and 4.08e-3, `p` = 0.40); one run of VAMOS (0.338) raises its mean.
- **On DTLZ2, Platypus is ahead** of VAMOS (`p` = 0.068), and jMetal behind both.
- **The hypervolume** (normalized objectives, reference point 1.1) puts VAMOS first on the same five problems, with `p < 0.05` against both frameworks on ZDT1 to ZDT4, and Platypus first on DTLZ2; on ZDT6, jMetal's mean is slightly higher than VAMOS's (0.602 and 0.596, `p` = 0.20).
- **Every archive is non-dominated and nearly full** (99 to 100 solutions on average), but Platypus's hold repeated objective vectors: 33 to 79 distinct ones on the ZDT problems and DTLZ1. VAMOS's and jMetal's hold none.

The frameworks differ where the paper leaves a choice and in some details of their code. jMetal adds the mutant to a full archive and then removes a solution of the most crowded cell, which may be the mutant; and it compares the crowding of the mutant and the current solution through densities that it computes only when the archive overflows, so until the archive first fills it keeps the current solution whenever neither dominates the other. Platypus keeps repeated objective vectors, does not lower the counts of the cells whose members a mutant dominates, and puts a value on an interval boundary in the upper interval. **Speed:** one run at a time on a shared machine, so the times are only indicative, a run of jMetal took 0.1 to 0.3 seconds and one of Platypus 5 to 27. VAMOS's took 4 to 15 seconds with NumPy before its step was compiled; with Numba it now takes 0.6 seconds on ZDT1 and 1.1 on DTLZ2 (see [Engines](#engines)), and the runs are the same.

## References

[1] Knowles, J. D., and Corne, D. W. (1999). The Pareto archived evolution strategy: a new baseline algorithm for Pareto multiobjective optimisation. *Proceedings of the 1999 Congress on Evolutionary Computation (CEC'99)*, 98–105.

[2] Knowles, J. D., and Corne, D. W. (2000). [Approximating the nondominated front using the Pareto archived evolution strategy](https://doi.org/10.1162/106365600568167). *Evolutionary Computation*, 8(2), 149–172.
