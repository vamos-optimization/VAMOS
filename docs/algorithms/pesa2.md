---
description: 'PESA-II: region-based selection in the Pareto Envelope-based Selection Algorithm, an archive of non-dominated solutions with an adaptive grid whose occupied hyperboxes are the units of selection, and its agreement with jMetal and Platypus.'
---

# PESA-II

**PESA-II** [1] is the Pareto Envelope-based Selection Algorithm, PESA [2], with **region-based selection**. It keeps an **archive** of non-dominated solutions, the external population, and at each generation makes an **internal population** of new candidates from parents chosen in the archive. An **adaptive grid** divides the objective space into hyperboxes: instead of an individual, the unit of selection is an occupied hyperbox, and a hyperbox with fewer archive members is preferred, so the search moves toward the sparsely covered parts of the front. The same grid decides which member leaves an over-full archive. The result is the archive.

**Development after 1.5.2.** PESA-II follows its two papers: PESA-II's section 2.2 for region-based selection [1], and PESA's section 2 for the rest of the loop, the archive incorporation and the archive update [2]. The choices they leave open are [listed below](#where-the-papers-leave-a-choice). jMetal and Platypus implement PESA-II too; VAMOS's runs are [compared with theirs](#agreement-with-jmetal-and-platypus).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/pesa2.md) · [Results and archives](../reference/algorithms.md#results-and-cardinality)

## Run an example

Use **ZDT1** with 30 variables, the default configuration (an archive of **100** solutions, an internal population of **10**, a grid of **5** bisections per objective, SBX with probability 0.7 and distribution index 20, polynomial mutation with probability `1/n` and index 20), **25,000 evaluations**, **NumPy** and **seed 42**.

```python
import numpy as np

from vamos import make_problem_selection, optimize
from vamos.algorithms import PESA2Config

problem = make_problem_selection("zdt1").instantiate()
config = PESA2Config.default(n_var=problem.n_var)
result = optimize(
    problem,
    algorithm="pesa2",
    algorithm_config=config,
    max_evaluations=25_000,
    engine="numpy",
    seed=42,
)
print(result.data["evaluations"])  # 25000
print(result.data["generation"])  # 2499
print(result.F.shape)  # (100, 2)
gap = result.F[:, 1] - (1 - np.sqrt(result.F[:, 0]))
print(bool(gap.max() < 0.05))  # True
print(bool(result.F[:, 0].max() - result.F[:, 0].min() > 0.9))  # True
print(bool(np.unique(result.F, axis=0).shape[0] < 100))  # True
```

The archive filled: `result.F` holds its 100 solutions, mutually non-dominated, all within 0.05 of ZDT1's front `f2 = 1 - sqrt(f1)` (about 0.016 above it) and spread over more than 0.9 of the range of `f1`. Some of them repeat an objective vector (90 distinct ones in this run): a candidate that repeats an archive member is not dominated by it, so it may enter, as PESA's rule reads. `result.data["population"]` is the archive and `result.data["internal_population"]` the last internal population. A generation is one internal population, so the 24,990 evaluations after the initial internal population of 10 make 2,499 generations. The example prints properties rather than the values themselves: NumPy's floating-point functions, such as the power function of the polynomial mutation, may differ in their last bit from one machine to another, and the run then follows another path of the same quality.

## How it works

**The loop** is PESA's [2, section 2]:

1. Generate and evaluate an initial internal population of `internal_population_size` solutions (the paper's `P_I`); the archive (`P_E` = `pop_size` solutions at most) starts empty.
2. Incorporate the internal population into the archive.
3. Unless the run ends, discard the internal population and make `P_I` new candidates: "with probability `p_C`, select two parents from EP, produce a single child via crossover, and mutate the child. With probability (1 − `p_C`), select one parent and mutate it to produce a child." Return to step 2.

**Region-based selection** [1, section 2.2] chooses each parent. The occupied hyperboxes of the grid over the archive are the units of selection, and a hyperbox's selective fitness is the number of archive members in it. A binary tournament draws two occupied hyperboxes uniformly at random, the one with fewer members wins, and the parent is a member of the winner drawn uniformly at random. With two occupied hyperboxes, "the chance of choosing the least-occupied box ... is 1 − (1/2)² = 0.75": the two draws are independent and may pick the same hyperbox. Two different hyperboxes with as many members each win with probability 1/2, as PESA's tournaments break their ties at random.

**The archive incorporation** [2, section 2]. The candidates of an internal population are offered to the archive one by one, in their order:

- **A candidate that another candidate of the internal population dominates** does not enter: "a candidate may enter the archive if it is non-dominated within IP".
- **A candidate that an archive member dominates** does not enter. A candidate with a member's objective values is not dominated by it, so it may enter like any other: "a candidate may enter the archive if ... is not dominated by any current member of the archive".
- **A candidate that enters** removes the members it dominates.
- **An over-full archive**, of `pop_size + 1` members, loses one member: "the choice is made by first finding the maximal squeeze factor in the population, and removing an arbitrary chromosome which has this squeeze factor". The squeeze factor of a member is the number of members in its hyperbox, so the member that leaves is drawn uniformly at random from the members of the most crowded hyperboxes, the candidate included: a candidate in the most crowded hyperbox may leave at once.

The archive therefore always holds at most `pop_size` mutually non-dominated solutions, which may repeat objective vectors; a repeat shares its member's hyperbox, which it makes more crowded.

**The adaptive grid** is [PAES's](paes.md#how-it-works): each objective's range over the archive is bisected `bisections` times, into `2 ** bisections` intervals, so the papers' 32 × 32 grid is 5 bisections with two objectives. Its bounds are the smallest and largest value of each objective over the archive, recomputed for every selection and, for the removal, over the over-full archive. A value on the boundary between two intervals belongs to the lower one, as in jMetal's `AdaptiveGrid`. VAMOS keeps only the occupied hyperboxes, so the number of objectives does not limit `bisections`, which may be from 1 to 30.

**Constraints.** The papers have no constraints. VAMOS compares solutions by constrained dominance, as jMetal's and Platypus's archives: the smaller overall violation (the sum of the positive constraint values) dominates, and equal violations fall back to Pareto dominance. The archive then holds the feasible solutions once there are any. A NaN constraint counts as an infinite violation. `constraint_mode="none"` ignores the constraints.

| Papers | Configuration field | Default |
| --- | --- | --- |
| archive size `P_E` | `pop_size` | 100, the papers' |
| internal population size `P_I` | `internal_population_size` | 10, the papers' |
| hyper-grid | `bisections` | 5, the papers' 32 × 32 grid |
| crossover rate `p_C` | the crossover's `prob` | 0.7, the papers' |
| crossover | `crossover` | SBX with distribution index 20 for real variables, jMetal's; the papers' uniform crossover for binary ones |
| mutation | `mutation` | polynomial, probability `1/n`, distribution index 20, for real variables, jMetal's; the papers' bit flip `1/L` for binary ones |

```python
from vamos.algorithms import PESA2Config

config = (
    PESA2Config.builder()
    .pop_size(100)
    .internal_population_size(10)
    .bisections(5)
    .crossover("sbx", prob=0.7, eta=20.0)
    .mutation("pm", prob="1/n", eta=20.0)
    .build()
)
```

**The variation.** The crossover's probability is the papers' `p_C`. Each candidate is the first child of a crossover of parents chosen by region-based selection, then mutated; a pair that the crossover does not recombine gives a copy of its first parent, which the mutation varies, so the candidate is a mutated parent, as the papers' second case. Every encoding of VAMOS runs: real variables take any real-coded crossover, mutation and repair (clipping by default); binary variables, the papers' uniform crossover and bit flip `1/n` by default; integer, permutation and mixed variables, the operators of the shared encoding table, each crossover with probability 0.7.

**The result.** `result.X` and `result.F` are the archive, at most `pop_size` solutions, in every result mode: the archive is PESA-II's population and its output. With an [external archive](../reference/algorithms.md#results-and-cardinality), which receives every evaluated candidate, the result is the external archive unless `result_mode="population"`.

## Budget

The initial internal population takes `internal_population_size` evaluations, 10 by default, whatever `pop_size` is, so the budget must cover it; with the opposition-based initializer, it takes twice as many. A generation is one internal population: an `("hv", ...)` termination is checked, and a live callback's `should_stop` and a `("max_time", ...)` limit are honoured, after each one, and the live callback gets the archive. Budgets are exact: when fewer evaluations are left than `internal_population_size`, the last internal population is that much smaller. The `n_gen` criterion counts generations of `pop_size` evaluations, as for every algorithm, so `("n_gen", 250)` with an archive of 100 is 25,000 evaluations, 2,499 internal populations after the initial one.

## Engines

The engine changes the speed of a run, not its result: the NumPy, Numba and MooCore engines give the same runs. With `engine="numba"`, PESA-II compiles the comparisons of each candidate with the archive and the grid that chooses the member that leaves an over-full archive; the variation goes through the variation pipeline, with Numba's compiled operators when they reproduce NumPy's, and region-based selection is vectorized NumPy. With Numba, a run takes about half the time it takes with NumPy: on ZDT1 with 30 variables and 25,000 evaluations, 2.6 seconds and 4.2; on DTLZ2 with three objectives, 2.9 and 5.6 (the best of three runs, one at a time, on a shared machine, so the times are only indicative).

## Tuning

PESA-II has one [tuning space](../topics/tuning.md#parameter-spaces-as-grammars) per encoding: `pesa2`, `pesa2_binary`, `pesa2_integer`, `pesa2_permutation` and `pesa2_mixed`. They sample `bisections` from 2 to 8, `internal_population_size` from 2 to 50, at most `pop_size`, the crossovers and mutations of the encoding with their rates and parameters (the crossover probability from 0.5 to 1), the external archive and, for real variables, the initializer and the repair; their defaults are `PESA2Config.default()`'s. `pop_size`, the size of the archive, is a run setting. `vamos tune --algorithm pesa2` tunes the real-coded space, and Studio offers PESA-II for every encoding.

## Where the papers leave a choice

- **The two hyperboxes of a tournament** are drawn independently, so they may be the same one. PESA-II's paper speaks of "binary tournament selection without replacement", but its analysis, 1 − (1/2)² = 0.75 for two occupied hyperboxes, is that of two independent draws; jMetal and Platypus draw them so too. Two different hyperboxes with as many members each win with probability 1/2.
- **Two parents may be the same member**, as the draws are independent; the crossover of a member with itself gives copies of it, which the mutation varies.
- **Which child of a crossover** with two children is the candidate: the first, as jMetal. VAMOS's SBX gives each child either value of a variable it recombines with probability 1/2, so the first child has the distribution of the second.
- **The grid's normalisation.** The papers' grid "divides (normalised) phenotype space" without saying how. VAMOS spans the archive's range of each objective at every decision, and the over-full archive's for the removal; jMetal and Platypus recompute the bounds only when a solution falls outside them or a hyperbox empties, so theirs may be wider than the archive.
- **The squeeze factor.** PESA counts "the total number of other chromosomes in the archive which inhabit the same box", but its Figure 1 counts the member itself; the two differ by one for every member, so they order the members alike. VAMOS counts the members of the hyperbox.
- **The order of the candidates** offered to the archive "one by one" is the order in which they were made.
- **Which member leaves an over-full archive:** one of the members of the most crowded hyperboxes, drawn uniformly at random, which the paper calls "an arbitrary chromosome which has this squeeze factor".
- **Repeated objective vectors.** The papers say nothing of them, so VAMOS follows PESA's rule as it reads: a candidate with the objective values (and the violation) of an archive member is "not dominated by any current member" and may enter, as in jMetal and Platypus; in an over-full archive the squeeze factor then decides as for any member. PAES's archive, unlike PESA's, removes "repeated phenotypes", and VAMOS's PAES keeps rejecting them.
- **Constraints, NaN constraint values, the crossover and mutation of each encoding,** and how the bit-flip rate `1/L` becomes polynomial mutation `1/n` for real variables, are VAMOS's choices, described above.

## Agreement with jMetal and Platypus

jMetal and Platypus both implement PESA-II; VAMOS's runs were compared with theirs on ZDT1, ZDT2 and ZDT3 with 30 variables, ZDT4 and ZDT6 with 10, and DTLZ1 and DTLZ2 with three objectives (7 and 12 variables). Every framework ran an archive of 100, an internal population of 10, a grid of 32 intervals per objective (5 bisections; Platypus's `divisions=32`), SBX with probability 0.7 and distribution index 20, polynomial mutation with probability `1/n` and index 20, 25,000 evaluations and seeds 1 to 30:

- **VAMOS:** `PESA2Config.default(pop_size=100, n_var=n)` and the NumPy engine.
- **jMetal** 8.0-SNAPSHOT: `PESA2(problem, 25000, 10, 100, 5, new SBXCrossover(0.7, 20.0), new PolynomialMutation(1.0 / n, 20.0), evaluator)`. Its counter adds the population size, 10, at each generation, but each generation evaluates one child per pair of parents, 5; a budget of 25,000 would stop it after about 12,500 evaluations, so the comparison counted its evaluations and stopped it at 25,000.
- **Platypus** 1.4.1: `PESA2(problem, population_size=10, divisions=32, capacity=100, variator=GAOperator(SBX(0.7, 20.0), PM(1/n, 20.0)))`. Its ZDT4 declares every variable in [0, 1], so its runs used the bounds of VAMOS and jMetal, [-5, 5] for the last nine.

The problems are those of the [PAES comparison](paes.md#agreement-with-jmetal-and-platypus), whose objective values agree to a relative 7e-16. The IGD+ of each final archive is measured against VAMOS's reference front of the problem (jMetal's), with the objectives normalized by the front's ideal and nadir points; the two-sided Mann-Whitney test compares VAMOS's 30 values with each framework's.

| Problem | VAMOS IGD+, mean (std) | median | jMetal IGD+, mean (std) | median | Platypus IGD+, mean (std) | median | `p`, VAMOS vs jMetal | `p`, VAMOS vs Platypus |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZDT1 | 4.81e-3 (3.38e-4) | 4.77e-3 | 5.36e-3 (6.38e-4) | 5.29e-3 | 5.80e-3 (1.28e-3) | 5.56e-3 | 1e-4 | 1e-6 |
| ZDT2 | 4.97e-3 (7.08e-4) | 4.73e-3 | 5.15e-3 (1.21e-3) | 4.81e-3 | 6.53e-3 (4.93e-3) | 5.23e-3 | 0.71 | 0.002 |
| ZDT3 | 1.96e-2 (3.25e-2) | 2.94e-3 | 1.63e-2 (2.10e-2) | 3.00e-3 | 2.04e-2 (3.15e-2) | 3.92e-3 | 0.80 | 0.58 |
| ZDT4 | 8.82e-3 (3.82e-3) | 7.53e-3 | 7.54e-3 (1.40e-3) | 7.41e-3 | 8.84e-3 (2.32e-3) | 8.22e-3 | 0.33 | 0.19 |
| ZDT6 | 6.38e-3 (4.53e-4) | 6.29e-3 | 5.37e-3 (4.89e-4) | 5.24e-3 | 6.12e-3 (5.23e-4) | 6.04e-3 | 8e-9 | 0.044 |
| DTLZ1 | 1.79e-1 (3.32e-1) | 6.04e-2 | 2.68e-1 (2.37e-1) | 2.81e-1 | 2.85e-1 (4.33e-1) | 6.75e-2 | 0.002 | 0.47 |
| DTLZ2 | 7.63e-2 (1.94e-2) | 7.67e-2 | 4.82e-1 (2.38e-2) | 4.90e-1 | 5.68e-2 (1.44e-2) | 5.29e-2 | 3e-11 | 6e-5 |

- **On ZDT1, VAMOS's archives are the closest to the front**, by mean and median, with `p < 0.001` against both frameworks.
- **On ZDT2, ZDT3 and ZDT4, VAMOS and jMetal agree** (`p` = 0.71, 0.80 and 0.33); Platypus is behind on ZDT2 (`p` = 0.002) and level on ZDT3 and ZDT4. On ZDT3 the medians are close to 3e-3, and a few poor runs of each framework raise the means.
- **On ZDT6, jMetal is ahead** of VAMOS (5.37e-3 and 6.38e-3, `p` = 8e-9), and Platypus slightly (6.12e-3, `p` = 0.044).
- **On DTLZ1, VAMOS and Platypus agree** (medians 6.0e-2 and 6.8e-2, `p` = 0.47), and jMetal is behind (`p` = 0.002); in a few runs of each framework the archive stays far from the front.
- **On DTLZ2, Platypus is ahead of VAMOS** (`p` = 6e-5), and jMetal's archives gather in a corner of the front, its third objective near 1. With three objectives and 32 intervals per objective, nearly every one of VAMOS's 100 members ends in a hyperbox of its own, so the squeeze factors are equal and PESA's rule removes an arbitrary member of the over-full archive, an extreme one as likely as any other, which thins the corners. Platypus instead rejects a candidate whose hyperbox, counting the candidate, is as crowded as the most crowded one, so its full archive then changes only by dominance.
- **The hypervolume** (normalized objectives, reference point 1.1) orders them alike: VAMOS's is the highest on ZDT1 (`p < 0.001` against both) and DTLZ1 (`p` = 0.004 against jMetal, level with Platypus), the three are level on ZDT2 to ZDT4, jMetal and Platypus are ahead on ZDT6 (0.605 and 0.604, and VAMOS's 0.603), and Platypus is the highest on DTLZ2 (0.669, and VAMOS's 0.630).
- **Every archive is non-dominated and nearly full** (97.6 to 100 solutions on average), and all three frameworks keep repeated objective vectors, as PESA's rule lets them in: on the ZDT problems, VAMOS's archives hold 80 to 92 distinct ones, jMetal's 84 to 93 and Platypus's 66 to 89; on DTLZ2, 99 to 100. Rejecting the repeats, as PAES's archive does, gives VAMOS a lower IGD+ on ZDT1, ZDT2 and ZDT6 (`p < 0.001`, with the same settings and seeds) and no significant difference on the other four (`p` ≥ 0.12).

The frameworks differ where the papers leave a choice and in their code. jMetal and Platypus offer every candidate to the archive, without PESA's test "non-dominated within IP", and they recompute the grid's bounds only when a solution falls outside them or a hyperbox empties. jMetal makes one child per pair of parents, as VAMOS, but only 5 per generation of 10 parents; it rejects a candidate in its single most populated hyperbox and otherwise removes that hyperbox's first member; and its parent is the first member of the winning hyperbox after a random position of the archive, rather than a uniform draw. Platypus keeps both children of each crossover, draws the hyperboxes of a generation's tournaments from the grid at its start, as VAMOS, and puts a value on an interval boundary in the upper interval. **Speed:** one run at a time, the best of three, on a shared machine whose load varied, so the times are only indicative, a run of jMetal took 0.2 to 1.1 seconds, one of Platypus 6.5 to 14, and one of VAMOS 2.5 to 5.6 with NumPy and 1.6 to 2.9 with Numba, which gave the same archives.

## References

[1] Corne, D. W., Jerram, N. R., Knowles, J. D., and Oates, M. J. (2001). PESA-II: region-based selection in evolutionary multiobjective optimization. *Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2001)*, 283–290. Morgan Kaufmann.

[2] Corne, D. W., Knowles, J. D., and Oates, M. J. (2000). [The Pareto envelope-based selection algorithm for multiobjective optimization](https://doi.org/10.1007/3-540-45356-3_82). *Parallel Problem Solving from Nature – PPSN VI*, Lecture Notes in Computer Science 1917, 839–848. Springer.
