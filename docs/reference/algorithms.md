---
description: Compare VAMOS algorithms, decision encodings, constraint support, archives, and computation backends.
---

# Algorithms and backends

Choose a built-in algorithm through its public identifier in `optimize()`. Start with the [NSGA-II guide](../algorithms/nsgaii.md) for a complete executable example and an explanation of the result. The configuration pages below document exact interfaces; they are not performance rankings.

## Algorithm catalogue

| Algorithm | Identifier | Teaching guide | Configuration reference |
| --- | --- | --- | --- |
| NSGA-II | `nsgaii` | [Run and understand NSGA-II](../algorithms/nsgaii.md) | [NSGAIIConfig](api/algorithms/nsgaii.md) |
| NSGA-III | `nsgaiii` | [Reference directions and DTLZ2](../algorithms/nsgaiii.md) | [NSGAIIIConfig](api/algorithms/nsgaiii.md) |
| MOEA/D | `moead` | [Decomposition and ZDT1](../algorithms/moead.md) | [MOEADConfig](api/algorithms/moead.md) |
| SMS-EMOA | `smsemoa` | [Run and interpret SMSEMOA](../algorithms/smsemoa.md) | [SMSEMOAConfig](api/algorithms/smsemoa.md) |
| SPEA2 | `spea2` | [Run and interpret SPEA2](../algorithms/spea2.md) | [SPEA2Config](api/algorithms/spea2.md) |
| IBEA | `ibea` | [Run and interpret IBEA](../algorithms/ibea.md) | [IBEAConfig](api/algorithms/ibea.md) |
| SMPSO | `smpso` | [Run and interpret SMPSO](../algorithms/smpso.md) | [SMPSOConfig](api/algorithms/smpso.md) |
| AGE-MOEA | `agemoea` | [Run and interpret AGEMOEA](../algorithms/agemoea.md) | [AGEMOEAConfig](api/algorithms/agemoea.md) |
| RVEA | `rvea` | [Run and interpret RVEA](../algorithms/rvea.md) | [RVEAConfig](api/algorithms/rvea.md) |
| CCMO | `ccmo` | [Two populations for constrained problems](../algorithms/ccmo.md) | [CCMOConfig](api/algorithms/ccmo.md) |
| C-TAEA | `ctaea` | [Two archives for constrained problems](../algorithms/ctaea.md) | [CTAEAConfig](api/algorithms/ctaea.md) |
| ToP | `top` | [Two phases for constrained problems](../algorithms/top.md) | [ToPConfig](api/algorithms/top.md) |
| CMOEA-MS | `cmoeams` | [Two stages for constrained problems](../algorithms/cmoeams.md) | [CMOEAMSConfig](api/algorithms/cmoeams.md) |
| PPS | `pps` | [Push and pull search for constrained problems](../algorithms/pps.md) | [PPSConfig](api/algorithms/pps.md) |
| PAES | `paes` | [An archived (1+1) evolution strategy](../algorithms/paes.md) | [PAESConfig](api/algorithms/paes.md) |
| GDE3 | `gde3` | [Generalized differential evolution](../algorithms/gde3.md) | [GDE3Config](api/algorithms/gde3.md) |
| PESA-II | `pesa2` | [Region-based selection from an archive with an adaptive grid](../algorithms/pesa2.md) | [PESA2Config](api/algorithms/pesa2.md) |
| DE | `de` | [Differential evolution for one objective](../algorithms/de.md) | [DEConfig](api/algorithms/de.md) |
| SHADE | `shade` | [Adaptive differential evolution for one objective](../algorithms/shade.md) | [SHADEConfig](api/algorithms/shade.md) |
| L-SHADE | `lshade` | [SHADE with a population that shrinks](../algorithms/lshade.md) | [LSHADEConfig](api/algorithms/lshade.md) |
| CMA-ES | `cmaes` | [Evolution strategy with covariance matrix adaptation, for one objective](../algorithms/cmaes.md) | [CMAESConfig](api/algorithms/cmaes.md) |
| PSO | `pso` | [Particle swarm optimization for one objective](../algorithms/pso.md) | [PSOConfig](api/algorithms/pso.md) |
| GA | `ga` | [Genetic algorithm for one objective and every encoding](../algorithms/ga.md) | [GAConfig](api/algorithms/ga.md) |
| CRO | `cro` | [Coral reefs optimization for one objective and every encoding](../algorithms/cro.md) | [CROConfig](api/algorithms/cro.md) |
| CRO-SL | `crosl` | [Coral reefs optimization with substrates and local search, for one objective of real variables](../algorithms/crosl.md) | [CROSLConfig](api/algorithms/crosl.md) |
| ILS | `ils` | [Iterated local search for one objective](../algorithms/ils.md) | [ILSConfig](api/algorithms/ils.md) |
| SA | `sa` | [Simulated annealing for one objective](../algorithms/sa.md) | [SAConfig](api/algorithms/sa.md) |
| VNS | `vns` | [Variable neighbourhood search for one objective](../algorithms/vns.md) | [VNSConfig](api/algorithms/vns.md) |
| Tabu search | `tabu` | [Tabu search for one objective](../algorithms/tabu.md) | [TabuConfig](api/algorithms/tabu.md) |

To query the installed registry, use `available_algorithms()` from `vamos.algorithms`; see [discovery](api/discovery.md). **All nine built-in identifiers of VAMOS 1.1.0 and their public configuration classes are Stable** under the [1.x stability policy](../project/stability-and-versioning.md). **VAMOS 1.2.0:** `ccmo`, `ctaea`, `top`, `cmoeams`, `CCMOConfig`, `CTAEAConfig`, `ToPConfig` and `CMOEAMSConfig` are new and not yet covered by the 1.0 compatibility baseline. **VAMOS 1.5.3:** `pps`, `paes`, `gde3`, `pesa2`, `PPSConfig`, `PAESConfig`, `GDE3Config` and `PESA2Config` are new and not covered by it either. **Development after 1.6.0:** `de`, `shade`, `lshade`, `ils`, `sa`, `vns`, `tabu`, `cmaes`, `pso`, `ga`, `cro` and `crosl`, with `DEConfig`, `SHADEConfig`, `LSHADEConfig`, `ILSConfig`, `SAConfig`, `VNSConfig`, `TabuConfig`, `CMAESConfig`, `PSOConfig`, `GAConfig`, `CROConfig` and `CROSLConfig`, take problems with **one objective** only; they are not covered by it either. Stable API status is a compatibility commitment, not evidence that every combination of algorithm, operator and problem has been validated.

## Capability matrix

This table describes the **VAMOS 1.6.0 package**. Changes since 1.0.0 are listed below. “R / B / I / P / M” means real, binary, integer, permutation and mixed encodings. An encoding requires compatible variation operators and, for mixed problems, the problem's variable specification; a real-coded default configuration does not convert a discrete problem.

| Algorithm | Encodings | Constraint-aware survival in 1.6.0 | Archive | Backends | API status |
| --- | --- | --- | --- | --- | --- |
| NSGA-II | R / B / I / P / M | Feasibility-based | Optional external result archive | NumPy / Numba / MooCore | Stable |
| NSGA-III | R / B / I / P / M | Feasibility-first with reference-direction niching ([details](#constraint-handling-in-110)) | Optional external result archive | NumPy / Numba / MooCore | Stable |
| MOEA/D | R / B / I / P / M | Feasibility-based replacement | Optional external result archive | NumPy / Numba / MooCore | Stable |
| SMS-EMOA | R / B / I / P / M | Feasibility-based | Optional external result archive | NumPy / Numba / MooCore | Stable |
| SPEA2 | R / B / I / P / M | Feasibility-based | Internal environmental archive; optional external result archive | NumPy / Numba / MooCore | Stable |
| IBEA | R / B / I / P / M | Feasibility-based | Optional external result archive | NumPy / Numba / MooCore | Stable |
| SMPSO | R / M | Feasibility-based leaders/personal-best selection | Internal leaders archive; optional external result archive | NumPy / Numba / MooCore | Stable |
| AGE-MOEA | R / B / I / P / M | Feasibility-based when enabled | Optional external result archive | NumPy / Numba / MooCore | Stable |
| RVEA | R / B / I / P / M | Feasibility-based when enabled | Optional external result archive | NumPy / Numba / MooCore | Stable |
| CCMO | R / B / I / P / M (DE variation: R) | Violation-first SPEA2 selection in population 1; population 2 ignores constraints | Optional external result archive | NumPy / Numba / MooCore | New in 1.2.0 |
| C-TAEA | R / B / I / P / M (two-parent crossovers) | Convergence archive driven by feasibility; diversity archive ignores constraints | Optional external result archive | NumPy / Numba / MooCore | New in 1.2.0 |
| ToP | R (differential evolution) | Feasibility rule on the mean objective in phase 1; constrained-domination NSGA-II in phase 2 | Optional external result archive | NumPy / Numba / MooCore | New in 1.2.0 |
| CMOEA-MS | R / B / I / P / M (two-parent crossovers; DE variation: R) | SPEA2 fitness on [density, normalized violation] in stage A; violation first in stage B | Optional external result archive | NumPy / Numba / MooCore | New in 1.2.0 |
| PPS | R (differential evolution) | None in the push stage; epsilon-level replacement shrinking to the feasibility rule in the pull stage | Output set of feasible solutions; optional external result archive | NumPy / Numba / MooCore | VAMOS 1.5.3 |
| PAES | R / B / I / P / M (mutation only) | Constrained dominance, the violation before the objectives, against the current solution and the archive | Archive of `pop_size` non-dominated solutions with an adaptive grid (the result); optional external result archive | NumPy / Numba / MooCore | VAMOS 1.5.3 |
| GDE3 | R (differential evolution) | Constraint-domination: feasibility first, then Pareto dominance on each constraint's violation or on the objectives | Optional external result archive | NumPy / Numba / MooCore | VAMOS 1.5.3 |
| PESA-II | R / B / I / P / M (crossover and mutation) | Constrained dominance, the violation before the objectives, within the internal population and against the archive | Archive of `pop_size` non-dominated solutions with an adaptive grid (the result); optional external result archive | NumPy / Numba / MooCore | VAMOS 1.5.3 |
| DE (one objective) | R (differential evolution) | Feasibility rule: the total violation, then the objective | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| SHADE (one objective) | R (differential evolution) | Feasibility rule: the total violation, then the objective | Its own archive of replaced vectors, for the variation | NumPy / Numba / MooCore | Development after 1.6.0 |
| L-SHADE (one objective) | R (differential evolution) | Feasibility rule: the total violation, then the objective | Its own archive of replaced vectors, for the variation | NumPy / Numba / MooCore | Development after 1.6.0 |
| CMA-ES (one objective) | R (samples of a normal distribution) | Feasibility rule: the total violation, then the objective | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| PSO (one objective) | R (moves of a swarm) | Feasibility rule: the total violation, then the objective | None; the best position of each particle | NumPy / Numba / MooCore | Development after 1.6.0 |
| GA (one objective) | R / B / I / P / M (crossover and mutation) | Feasibility rule: the total violation, then the objective | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| CRO (one objective) | R / B / I / P / M (crossover and mutation) | Feasibility rule: the total violation, then the objective | None; the squares of the reef, some of them empty | NumPy / Numba / MooCore | Development after 1.6.0 |
| CRO-SL (one objective) | R (one way to make a solution for each part of the reef) | Feasibility rule: the total violation, then the objective | None; the squares of the reef, some of them empty | NumPy / Numba / MooCore | Development after 1.6.0 |
| ILS (one objective) | B / P (moves of a neighbourhood) | Feasibility rule, in the descent and in the acceptance | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| SA (one objective) | B / P (moves of a neighbourhood) | No move raises the total violation; the acceptance rule compares the objective when the violation does not change | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| VNS (one objective) | B / P (moves of a neighbourhood) | Feasibility rule, in the descent and in the decision to move | None | NumPy / Numba / MooCore | Development after 1.6.0 |
| Tabu search (one objective) | B / P (moves of a neighbourhood) | Feasibility rule, to choose a move and for the aspiration | None; a memory of the latest changes | NumPy / Numba / MooCore | Development after 1.6.0 |

**Evidence and scope.** The encoding families are exercised by repository operator-combination tests and encoding integration tests. Historical real-coded, unconstrained ZDT1 smoke runs were checked for all nine algorithms on each of the three backends against the installed 1.0.0 package. That is not a validation of the full encoding × constraints × archive × backend Cartesian product, nor a convergence or speed benchmark. Custom operators and untested combinations require a representative check before a large study. SMPSO rejects standalone binary, integer and permutation encodings; its mixed path requires mixed-variable mutation.

**VAMOS 1.2.0:** every `XConfig.default()` takes an optional `encoding`, and `optimize(problem, algorithm=...)` passes the problem's encoding to it. Discrete and mixed problems then get the operators of the shared encoding table: uniform crossover and bit-flip mutation for binary, OX and swap for permutations, SBX (probability 0.9) and polynomial mutation for integers, and the mixed operators for mixed problems. In VAMOS 1.1.0 only NSGA-II and MOEA/D did this, so 22 of the 33 supported combinations of the nine algorithms with `bin_knapsack`, `tsp6`, `int_alloc` and `mixed_design` failed with an error about `sbx` or `pm`; integer runs of IBEA, AGE-MOEA and RVEA, which worked, now use the table's SBX(0.9, 20) instead of their real-coded crossover. Every `default()` also accepts `pop_size=None` (100, or the lattice size for MOEA/D, NSGA-III and RVEA), and `builder().pop_size()` rejects anything but a positive integer.

**VAMOS 1.3.0:** three crossovers no longer bias the search or
collapse its diversity. The integer SBX (`sbx` on integer variables, and
`int_crossover="sbx"` in mixed problems) rounds each child to the nearest
integer. jMetal and jMetalPy truncate it with `int()`, which pulls the children
towards zero: parents 3 and 4 got children with mean 3.25 instead of 3.5. The
integer arithmetic crossover (`arithmetic`, also `blend`) and the real part of
the mixed crossover, which is the default for mixed problems, draw a random
weight `lam` for each mated pair and give the complementary children
`lam * p1 + (1 - lam) * p2` and `(1 - lam) * p1 + lam * p2`. In VAMOS 1.2.1
and earlier both children were the parents' mean, which halved the variance of those
variables at every mating; `real_crossover="mean"` still asks for the mean.
`blx_alpha_beta` defaults to `alpha = beta = 0.5`, jMetal's values. It extends
the parents' interval by `alpha` below the smaller value and by `beta` above the
larger one, not towards the better parent as in the published operator, so the
former defaults of 0.75 and 0.25 drove an unselected population towards the
lower bounds.

**Development after 1.6.0:** the order crossover (`ox`, also `order` and `oxd`),
the default one of every permutation problem and of the permutation segments of
mixed ones, is the one with two cuts that Larrañaga et al. (1999, section 4.3.3)
describe. They credit it to Davis (1985), but the crossover of that paper has a
single cut and keeps the start of one parent. Each child keeps a segment of one
parent in place and takes the other items from the other parent, starting for
both after the segment. With the segment 4567 of 123456789 and the other parent
937826514, the child is 382456719. VAMOS 1.6.0 and earlier read the other parent
from its first position, which gave 821456793 with the same segment, and the
segment never reached the last position. The items of the other parent lost their
positions, so problems in which the position matters, such as assignments and
schedules, were searched worse. Every run with this crossover follows a different
trajectory now, and no option brings the former one back.

**Development after 1.6.0:** closed tours change too. In both rules the items
outside the segment follow each other around the tour as in the other parent, but
the former rule put the segment at another point of the tour. The child of two
equal parents is now that parent; with the former rule its segment usually moved,
which acted as a second mutation. With the default operators and 20 000
evaluations on `kroa100`, nine of the twelve algorithms that cross over permutations find
better fronts than in VAMOS 1.6.0, RVEA shows no clear change, and MOEA/D and PESA-II
find worse ones. These two cross over solutions that are close to each other, and
now lose the variety that the moved segment gave them. If you use MOEA/D or PESA-II on tours, choose
the `inversion` mutation instead of the default, `swap`:

| Median hypervolume, 21 runs | 1.6.0, `swap` | Now, `swap` | Now, `inversion` |
| --- | --- | --- | --- |
| MOEA/D, `kroa100` | 0.725 | 0.592 | 0.751 |
| MOEA/D, `kroc100` | 0.517 | 0.322 | 0.603 |
| PESA-II, `kroa100` | 0.786 | 0.487 | 0.749 |
| PESA-II, `kroc100` | 0.718 | 0.195 | 0.623 |

The population is 100 and the mutation probability 0.1, the default. The hypervolume
of each problem is normalized with the range of all its fronts. In a configuration file, the
mutation is `mutation: {method: inversion, prob: 0.1}` in the `moead` or `pesa2`
block of `defaults`. In Python, replace the mutation of the default configuration:

```python
from dataclasses import replace

from vamos import optimize
from vamos.algorithms import MOEADConfig

config = MOEADConfig.default(pop_size=100, n_var=100, n_obj=2, encoding="permutation")
config = replace(config, mutation=("inversion", {"prob": 0.1}))
result = optimize("kroa100", algorithm="moead", algorithm_config=config, max_evaluations=20_000, seed=1)
```

**VAMOS 1.2.0:** the default real-coded crossover of every algorithm that uses SBX is SBX with probability 0.9, as in Deb et al. (2002), jMetal and pymoo, in `XConfig.default()`, in the CLI and in `build_algorithm`. Each algorithm keeps its distribution index: 20, 30 for NSGA-III and RVEA, and 15 for AGE-MOEA. VAMOS 1.1.0 used probability 1.0 in NSGA-II, NSGA-III, SMS-EMOA, SPEA2, IBEA and RVEA, so their default runs follow a different trajectory now; `.crossover("sbx", prob=1.0, eta=...)` reproduces the earlier setting. MOEA/D (differential evolution by default) and SMPSO are unchanged.

**Development after 1.6.0:** a crossover that states no `prob` has probability
0.9 in every algorithm and encoding. With binary, integer, permutation and mixed
variables, VAMOS 1.6.0 and earlier used 1.0 in NSGA-II, IBEA, AGE-MOEA, RVEA,
PESA-II, CCMO, C-TAEA and CMOEA-MS, and 0.9 in MOEA/D, NSGA-III, SMS-EMOA and
SPEA2. Two kinds of run follow a different trajectory now:

- The default permutation configuration, `crossover("ox")`, of NSGA-II, IBEA,
  AGE-MOEA, RVEA, CCMO, C-TAEA and CMOEA-MS, which is also what `optimize` uses
  for a permutation problem without a configuration. The command line already
  used 0.9.
- Any configuration of the first eight algorithms with a crossover for those
  variables and no `prob`, such as `.crossover("uniform")`.

State the probability to repeat them: `.crossover("ox", prob=1.0)`. A stated
probability means the same as before, and so do the defaults that state one,
such as PESA-II's 0.7. The tuning spaces `nsgaii_permutation`,
`ibea_permutation` and `agemoea_permutation` default to 0.9 as well.

Constraints use `G <= 0`, with positive residuals representing violation. Consult the [constraint reference](constraints.md) for residual construction; an accepted `constraint_mode` field alone does not establish constraint enforcement. NSGA-III now uses the same feasibility-first contract in both survival and parent selection.

### Constraint handling in 1.1.0

VAMOS 1.1.0 includes the following constraint corrections.

- `constraint_mode` accepts only `"feasibility"` (the default) and `"none"`.
  Every built-in algorithm treated any other value, including `"penalty"` and
  `"epsilon"`, exactly like `"feasibility"`; such values are now rejected with
  `ValueError` instead of being accepted without effect.
- NSGA-III applies feasibility-first survival: when more solutions are feasible
  than survive, reference-direction niching selects among the feasible ones;
  otherwise every feasible solution survives and the least violated infeasible
  ones fill the population. Its parent tournament ranks feasible solutions
  first as well.
- IBEA penalized infeasible solutions in the wrong direction, so its
  environmental selection removed feasible solutions before infeasible ones.
  It now removes infeasible solutions first, in decreasing order of violation.
- With `result_mode="non_dominated"`, every algorithm returns the
  non-dominated feasible solutions whenever the final population contains a
  feasible one, and the least violated solutions otherwise. NSGA-II, NSGA-III,
  MOEA/D, SMS-EMOA, IBEA and SPEA2 used to return non-dominated solutions
  regardless of feasibility; AGE-MOEA, RVEA and SMPSO already did this.
- SPEA2 runs with `constraint_mode="none"` on constrained problems; it used to
  fail after the first generation.

Runs of constrained problems with these algorithms therefore differ from 1.0.2
runs with the same seed. Unconstrained runs are unchanged.

### SPEA2 environmental selection

**VAMOS 1.2.0:** SPEA2's environmental selection and mating follow
Zitzler, Laumanns and Thiele (2001) and jMetal.

- When the non-dominated solutions exceed the archive, the truncation operator
  repeatedly removes the solution whose distances to the others, sorted in
  ascending order, are lexicographically smallest. VAMOS 1.1.0 compared only the
  distance to the k-th nearest neighbour and broke ties by row order, so it
  could remove an extreme solution of a crowded pair.
- When they fall short, the dominated solutions with the best fitness
  `F = R + 1 / (sigma_k + 2)` fill the archive. VAMOS 1.1.0 added whole raw
  fitness levels and truncated the last one by distance.
- The mating tournament compares the raw fitness and the k-th nearest-neighbour
  distance that each archive member had among the previous archive and the
  offspring, not values recomputed over the new archive.
- With `result_mode="non_dominated"` and no external archive, the result keeps
  only the non-dominated members of the archive, feasible ones first. VAMOS
  1.1.0 returned the whole archive, dominated solutions included.

`k_neighbors` defaults to 1, as in jMetal; the paper uses the square root of
the population plus archive size. The `knn` pruning of external archives uses
the same truncation operator.

With jMetal's settings (population and archive 100, SBX 0.9, 30 000
evaluations, 10 seeds), the hypervolume goes from 0.7259 to 0.7326 on DTLZ2 and
from 0.6665 to 0.6832 on C2-DTLZ2, against 0.7354 and 0.6837 for jMetal 7.9's
SPEA2; ZDT1 does not change significantly. The remaining DTLZ2 gap comes from
jMetal's mating tournament, which compares by dominance alone and picks at random
between non-dominated solutions, whereas VAMOS compares the paper's fitness.
SPEA2 results from VAMOS 1.1.0 and earlier differ with the same seed.

### IBEA indicator corrections in 1.1.0

- With `indicator="hypervolume"`, IBEA used the hypervolume-difference
  indicator with the opposite orientation. It removed the solutions with the
  largest exclusive hypervolume first and kept dominated ones. It now uses
  `I_HD` as defined by Zitzler and Künzli (2004) and as in jMetal, with the
  adaptive scaling of their IBEA: objectives are normalized over the population
  and the indicator is divided by its largest magnitude. Its final fronts match
  jMetal 7.9's IBEA on ZDT1, DTLZ2 and DTLZ1 within seed variation.
  Hypervolume-based IBEA results from VAMOS 1.0.2 and earlier are not valid;
  rerun them.
- An exponential indicator contribution that exceeded the float64 range
  counted as zero, so a solution dominated by a wide margin looked like the
  best one. When a contribution would overflow, selection works in the log
  domain: each fitness is recomputed from the remaining solutions after every
  removal, and feasibility ranks still come first. Overflow therefore no
  longer changes the removal order; solutions whose fitness differs by less
  than floating-point resolution are ordered as in runs without overflow, and
  as in jMetal and jMetalPy. The epsilon indicator remains unscaled, as in
  jMetalPy, and runs without overflow are unchanged.

**VAMOS 1.2.0:** IBEA accepts the `indicator` values `"eps"`,
`"epsilon"`, `"additive_epsilon"` and `"hypervolume"`, in any letter case, and
rejects any other value with `ConfigurationError`. VAMOS 1.1.0 ran every other
value with the epsilon indicator without warning, `"hv"` and `"HV"` included,
so runs configured with `"hv"` used the epsilon indicator.

### AGE-MOEA survival score

**VAMOS 1.2.0:** AGE-MOEA follows its author's PlatEMO code in two
places.

- The binary mating tournament compares rank, then the survival score: the
  diversity and proximity score on the first front and the inverse distance to
  the ideal point on later fronts. VAMOS 1.1.0 used NSGA-II crowding distance
  instead.
- The front that is truncated to fill the population is scored by proximity to
  the ideal point and cut by that score. VAMOS 1.1.0, like pymoo 0.6.2, left it
  unscored and kept its last rows, which are usually offspring.

The rest follows pymoo, with PlatEMO's distance normalization. Unlike PlatEMO,
later fronts are measured from the ideal point in the same translated and
normalized coordinates as the first front, so the selection does not depend on
where the objectives' origin lies; objectives are not rounded to 6 decimals
before non-dominated sorting, the geometry exponent is capped at 20 and the
default variation is SBX (probability 0.9, eta 15) with polynomial mutation.

Over 30 seeds with population 100, the hypervolume goes from 0.8496 to 0.8545
on ZDT1, from 0.7426 to 0.7443 on DTLZ2 and from 0.1880 to 0.1892 on DTLZ1,
within seed variation of jMetal 7.9's AGE-MOEA (0.8545, 0.7446 and 0.1890).
AGE-MOEA results from VAMOS 1.1.0 and earlier differ with the same seed.

### AGE-MOEA-II

**VAMOS 1.5.0:** `AGEMOEAConfig.builder().variant("agemoea_ii")` runs
AGE-MOEA-II (Panichella, GECCO 2022). Its survival differs from AGE-MOEA's in two
steps of the first-front score, which are those that jMetal's
`AGEMOEA2EnvironmentalSelection`, written by the author, overrides:

- the exponent `p` of the front is the one whose Minkowski norm of the
  non-extreme point nearest to the ideal point is 1, found by Newton-Raphson
  from `p = 1` (precision 0.001, at most 100 steps), instead of a closed form
  from the point nearest to the diagonal;
- the diversity uses geodesic distances on the estimated `L_p` manifold: both
  points and their midpoint are projected on it, and the distance is the
  length of the path through the projected midpoint.

Everything else, the extreme points, the normalization, the scores of later
fronts and the mating tournament, is AGE-MOEA's above, with that `p`. The
exponents and distances agree with jMetal's on every case of
`tests/engine/data/agemoea2_jmetal_values.json`, and so do the survival scores
on the fronts where AGE-MOEA's shared steps agree with jMetal's. They do not
agree where AGE-MOEA's extreme points or its tie-breaking (on exactly linear
fronts) depart from jMetal, as described above for AGE-MOEA. As in AGE-MOEA,
`p` is capped at 20, which pymoo's AGE-MOEA-II also does and jMetal does not; a
point at the ideal point is not projected. pymoo takes the straight Euclidean
distance when `0.95 < p < 1.05`; VAMOS, like jMetal, always goes through the
midpoint, and both coincide when `p = 1`.

The tuning spaces of AGE-MOEA choose it with `replacement: agemoea_ii`, the
name of Evolver's parameter (`agemoeaII` in Evolver).

### Where the variants depart from their references

These are declared VAMOS choices, not defects; report them when comparing with
published results or with another framework.

- **NSGA-III parents:** **VAMOS 1.5.0:** no longer a departure.
  They are drawn at random by default, as Deb and Jain (2014) and pymoo do
  (under constraints, by a binary tournament on the violation, as Jain and
  Deb's constrained NSGA-III), and `selection("tournament")` is jMetal's
  NSGA-III tournament on rank. VAMOS 1.4.0 and earlier always chose them by a
  binary tournament on non-dominated rank and crowding distance, as NSGA-II,
  whatever the configured selection, so NSGA-III results of those versions
  are not results of the published algorithm. See
  [NSGA-III](../algorithms/nsgaiii.md#variants-and-their-effect).
- **NSGA-III nadir estimate:** when an intercept of the extreme-point
  hyperplane lies beyond the worst point found so far, VAMOS uses the worst
  point of the first front for every objective, as pymoo up to 0.4 did; pymoo
  0.6 replaces only those objectives by the worst point.
- **SMS-EMOA contributions** are exact, with no Monte Carlo or HypE
  approximation, so each step's cost grows exponentially with the number of
  objectives. See [SMS-EMOA](../algorithms/smsemoa.md#interpret-the-result-and-its-limits).
- **MOEA/D** defaults to MOEA/D-DE as jMetal configures it, differential
  evolution with Tchebycheff aggregation, and
  `MOEADConfig.default(variant="sbx")` gives jMetal's MOEA/D with SBX and PBI.
  **Development after 1.6.0:** VAMOS 1.x paired MOEA/D-DE's operators with PBI
  when no variant was named. See [MOEA/D](../algorithms/moead.md#what-the-configuration-means).
- **RVEA's survival** follows pymoo: with two objectives the angle penalty
  uses M = 1, half of the published `M (t / t_max)^alpha theta / gamma`, the
  objectives are translated by the ideal point accumulated across
  generations, and the vectors adapt to the nadir point minus that ideal.
  **VAMOS 1.5.0:** `RVEAConfig.builder().variant("platemo")`
  runs the authors' code in PlatEMO (`RVEA/EnvironmentalSelection.m`), as
  jMetal does: M is the number of objectives, two included, the objectives
  are translated by the minimum of each generation's candidates, and the
  vectors adapt to the population's range. The default stays `"pymoo"`. See
  [RVEA](../algorithms/rvea.md#interpret-the-result-and-its-limits).

**VAMOS 1.3.0:** three real-coded mutations scale their steps by
the range of each variable.

- `non_uniform` is Michalewicz's mutation, as in jMetal: a mutated variable
  moves towards one of its bounds, chosen at random, by
  `y * (1 - r ** ((1 - t / T) ** b))`, where `y` is the distance to that bound.
  The operator does not know the run's progress `t / T`, so it uses 0: the step
  is `y * (1 - r)`, and `perturbation` (`b`) has no effect. The tuning spaces
  no longer offer `nonuniform_perturbation`. In VAMOS 1.2.0 the step was
  `(1 - r ** b)` times the whole range, with a random sign, so 25% to 41% of the
  mutated genes left their bounds and the repair moved them onto the bound.
- `gaussian` and `cauchy` read `sigma` and `gamma` as fractions of each
  variable's range, as pymoo does, and `gaussian` defaults to `sigma = 0.1`.
  In VAMOS 1.2.0 both were in the variables' units, so the same value was
  negligible on a range of 1000 and large on a range of 0.01, and `gaussian`
  had no default. On variables with a range of 1, such as those of DTLZ and
  most of ZDT, they behave as before.

### Choose an initial experiment

| Need | Starting point | Check before increasing the budget |
| --- | --- | --- |
| General population-based Pareto search | [NSGA-II tutorial](../algorithms/nsgaii.md) | Encoding, operators and feasibility convention |
| Scalar subproblems that cooperate through neighbours | [MOEA/D tutorial](../algorithms/moead.md) | Objective scales, aggregation and exact weight/population count |
| Reference-direction coverage for several objectives | [NSGA-III tutorial](../algorithms/nsgaiii.md) | Exact direction/population count; unconstrained problem |
| Hypervolume-based environmental selection | SMS-EMOA | Objective count, reference point and indicator cost |
| Strength/density-based archive search | SPEA2 | Internal archive size versus separate result archive |
| Indicator-based fitness | IBEA | Indicator choice, scaling and its parameters |
| Particle-swarm search | SMPSO | Real/mixed representation and leaders archive; release notes below |
| Alternative many-objective diversity mechanisms | AGE-MOEA or RVEA | Geometry/reference vectors and explicit constraint mode |
| Constrained problems whose feasible regions are hard to reach | [CCMO](../algorithms/ccmo.md) | Budget of at least `2 * pop_size`; GA or DE variation |
| Constrained problems where infeasible regions guide the search to the feasible front | [C-TAEA](../algorithms/ctaea.md) | Population set by its weight vectors (91 for 100 and three objectives, or `pop_size` with `weight_vectors`); budget of at least that size |
| Constrained problems whose feasible regions are small or far from the unconstrained front | [ToP](../algorithms/top.md) | Real variables; budget of at least `pop_size`; phase 1 can take up to 90% of the budget |
| Constrained problems where the objectives and the constraints must be balanced | [CMOEA-MS](../algorithms/cmoeams.md) | Budget of at least `pop_size`; GA or DE variation; `feasible_ratio_threshold` (lambda) switches the stage |
| A simple baseline: local search from one solution, one evaluation at a time | [PAES](../algorithms/paes.md) | Any encoding; mutation only; `pop_size` is the archive, the most solutions the result holds |
| An archive that steers the search toward the sparsely covered regions of the front | [PESA-II](../algorithms/pesa2.md) | Any encoding; `pop_size` is the archive and `internal_population_size` (10) the candidates of each generation; budget of at least the internal population |
| Constrained problems whose infeasible regions block the way to the front | [PPS](../algorithms/pps.md) | Real variables; weight vectors for `pop_size`; enough generations to switch before `Tc` |
| One objective, real variables | [DE](../algorithms/de.md) | One objective only; `pop_size >= 4`; CR, F and the strategy suited to the problem; see [Optimize one objective](../guide/single-objective.md) |
| One objective, real variables, without choosing CR and F | [L-SHADE](../algorithms/lshade.md) or [SHADE](../algorithms/shade.md) | One objective only; `pop_size >= 4`; L-SHADE needs a known budget of evaluations, of at least its initial population, 18 vectors per variable by default |
| One objective, real variables that depend on each other or have very different scales | [CMA-ES](../algorithms/cmaes.md) | One objective only; `pop_size >= 2`; up to a few hundred variables |
| One objective, real variables, as a baseline of particle swarms | [PSO](../algorithms/pso.md) | One objective only; `pop_size >= 2`, 50 in the standard |
| One objective, integer or mixed variables, or a comparison of operators | [GA](../algorithms/ga.md) | One objective only; any encoding; `pop_size` of at least the size of the tournament, 2 by default |
| The same, with fewer parents per child: a population with free places that better solutions take | [CRO](../algorithms/cro.md) | One objective only; any encoding; `pop_size` is the reef, with free squares; experimental |
| One objective, real variables: several operators at once in one population, with a local search | [CRO-SL](../algorithms/crosl.md) | One objective only; `pop_size` is the reef, with free squares; experimental |
| One objective, permutations or binary variables | [ILS](../algorithms/ils.md) or [VNS](../algorithms/vns.md) | One objective only; no population; a neighbourhood whose moves the problem evaluates quickly |
| The same, with a small neighbourhood, such as the swaps of an assignment | [Tabu search](../algorithms/tabu.md) | One objective only; no population; every iteration evaluates the whole neighbourhood |
| The same, with a budget of about a thousand times the size of the neighbourhood | [SA](../algorithms/sa.md) | One objective only; no population; a budget long enough for the solution to freeze, or a shorter schedule |
| Differential evolution for real variables, with or without constraints | [GDE3](../algorithms/gde3.md) | Real variables; `pop_size >= 4`; CR and F suited to the problem (the defaults are jMetal's, 0.5 and 0.5) |

These are starting points for a study, not objective-count cut-offs or performance rankings. Compare algorithms using explicit budgets, repeated seeds and the same problem formulation.

<span id="algorithms-internal"></span>

## Results and cardinality

Use an explicit result mode when output cardinality matters. `population` returns the final population (or swarm); `non_dominated` selects a non-dominated result source. The latter need not have `pop_size` rows. NSGA-III's configuration builder defaults to `population`; the other builders default to `non_dominated`. The encoding-aware automatic setup and explicit builders need not select the same result mode, so report the resolved configuration.

**VAMOS 1.2.0:** without an explicit `algorithm_config`, `optimize`, studies and `vamos tune` run SMPSO in `non_dominated` mode, so its result is the leaders archive, as `SMPSOConfig.default()` already chose. VAMOS 1.1.0 and earlier forced `population` there and returned the final swarm, which is not elitist: on ZDT1 with 10 000 evaluations, 91 of its 200 rows were dominated.

**Development after 1.6.0:** `optimize`, studies and `vamos` run PPS in `non_dominated` mode too, so its result is the output of its paper, the non-dominated solutions of the feasible set that it keeps apart from its population. In VAMOS 1.6.0 and earlier `optimize` and studies returned the final population, which stays in `result.data["population"]` ([PPS](../algorithms/pps.md#how-it-works)).

For algorithms with a supported external result archive, enabling it makes that archive the default result source unless `population` is requested explicitly. Inspect `result.data["population"]` and `result.data["archive"]` separately. An internal SPEA2 environmental archive or SMPSO leaders archive influences search; an external result archive serves a different purpose. See [stopping and archives](../experiment/stopping_and_archive.md).

**VAMOS 1.3.0:** an unbounded external archive returns every non-dominated solution the run found, thousands on long runs, whereas jMetal's `BestSolutionsArchive` and Evolver return a subset as large as the population. `external_archive(capacity=None, final_selection=..., final_size=...)` makes the result report such a subset when the run ends:

```python
from vamos.algorithms import NSGAIIConfig

config = (
    NSGAIIConfig.builder()
    .pop_size(100)
    .crossover("sbx", prob=0.9, eta=20.0)
    .mutation("pm", prob="1/n", eta=20.0)
    .selection("tournament", size=2)
    .external_archive(capacity=None, final_selection="crowding", final_size=100)
    .build()
)
```

`final_selection` is `"none"` (the default: the whole archive, as before), `"farthest"`, `"crowding"`, `"hv_greedy"` or `"kmeans"`, the selections of `top_k(method=...)`; `kmeans` is seeded with the archive's `rng_seed`, which without a value derives from the run seed (see [Reproducibility](../experiment/stopping_and_archive.md#reproducibility)). `final_size` defaults to the population size. `result.X` and `result.F` hold the subset, the archive stays whole in `result.data["archive"]` (`archive_X`/`archive_F` for NSGA-III and IBEA, `external_archive` for SPEA2), and `result.data["archive_subset"]` records the selection, the size and the indices of the selected rows in the archive. A saved run stores the subset as its result and the whole archive under `archive/` (SPEA2: `external_archive/`, since its `archive/` is the environmental archive), and its resolved specification records `final_selection` and `final_size`, so a replay selects the same subset. The subset also applies to a bounded archive larger than `final_size`, not with `result_mode="population"`, and not to hypervolume termination or live callbacks, which see the whole archive during the run.

**Development after 1.6.0:** the external archive of every algorithm receives every evaluated solution, from the initial population on. In VAMOS 1.6.0 and earlier, MOEA/D, SPEA2, IBEA, AGE-MOEA, RVEA, CCMO, C-TAEA, ToP and CMOEA-MS offered it only the solutions that entered their population. Their archives could miss non-dominated solutions that the run had evaluated, and keep solutions that a missing one dominated. On ZDT1 with 10 000 evaluations, unbounded archives missed from 14 % (MOEA/D) to 67 % (RVEA) of those solutions, and none with ToP; on DTLZ2 with three objectives, from about 55 % (ToP) to 92 %. Runs of these algorithms with an external archive now return other solutions. The search and `result.data["population"]` do not change, but hypervolume termination, which reads the archive, can stop a run earlier.

**VAMOS 1.6.0:** `vamos.algorithms.select_subset(F, k, method, *, rng_seed=None, seed=None)` applies the same selection to any objective matrix. Given the archive's objective vectors, `final_size` and the run's seed (or the archive's `rng_seed`), it returns the indices that `result.data["archive_subset"]` records, so a live callback with `live_callback_mode="population_archive"` can show during the run the subset that the run will report (see [Archive subsets and vector files](api/archive-subsets-and-vectors.md)).

**VAMOS 1.5.0:** an unbounded external archive no longer filters itself once per generation. Once it holds feasible, finite rows, it keeps the rows each generation offers and merges them, with moocore's non-dominated filter when moocore is installed, only when something reads the archive (the result, a live callback in `population_archive` mode, hypervolume termination, SMPSO's leaders) or when the kept rows outnumber twice the archive. One merge gives the same rows, in the same order, as one update per generation, so results do not change; a run that reads its archive only at the end filters it once. Over the 200 000 evaluations of an NSGA-II run, the archive took 0.1 s instead of 5.0 s on CRE21 (7 000 rows), 0.16 s instead of 11.5 s on RCM08 and 0.28 s instead of 85 s on RCM25 (112 000 rows). Before the first feasible row, and after rows with non-finite feasible objectives, the archive is updated at once, as before.

**Development after 1.6.0:** with [`ask` and `tell`](#termination-criteria), an objective may be infinite, for example to mark an evaluation that failed; `optimize` and `run` refuse it. In VAMOS 1.6.0 and earlier, an infinite value with three or more objectives made the external archive and the `moocore` engine keep dominated solutions, a value of `-inf` could end the Python process, and SPEA2 stopped with an `IndexError`. SMS-EMOA needs finite objectives for its hypervolume and raises `ValueError`, as before.

NSGA-III and RVEA require a population compatible with the configured reference directions. MOEA/D requires one weight vector per population member. For a simplex lattice with `p` divisions and `m` objectives, use `comb(p + m - 1, m - 1)`; for three objectives and 12 divisions, that is **91**. Explicit incompatible cardinalities fail; they are not warning-only cases. Follow the tutorials before changing objective count or population size.

**VAMOS 1.2.0:** NSGA-III needs at least one individual per reference direction (N >= H) instead of exactly one, as Deb and Jain, jMetal and pymoo do; 100 individuals with 12 divisions and three objectives run with 91 directions, and fewer than 91 fail. Without `divisions`, NSGA-III uses the complete Das-Dennis lattice with the most directions that fit in `pop_size`; VAMOS 1.1.0 and earlier cut the next larger lattice to `pop_size` directions and lost the extreme direction of the first objective. With two objectives, NSGA-III and RVEA default to `pop_size - 1` divisions, or 99 without `pop_size`, instead of 6. RVEA and MOEA/D still need exactly one individual per vector; RVEA then keeps one survivor per occupied vector, so its population can end smaller than `pop_size` (see [RVEA](../algorithms/rvea.md)).

**VAMOS 1.2.0:** `optimize` and study planning check each built-in algorithm's smallest population and number of objectives before the run and raise `ConfigurationError` (or, when planning, `UnresolvedStudyTaskError` with `INVALID_POPULATION_SIZE` or `UNSUPPORTED_OBJECTIVE_COUNT`) that names the minimum. NSGA-II, IBEA, AGE-MOEA, MOEA/D, NSGA-III and RVEA need `pop_size >= 2` (for NSGA-II and IBEA the selection decides: a tournament needs as many individuals as its size, 2 by default, and random, Boltzmann, ranking and SUS selection one); SMS-EMOA, AGE-MOEA, NSGA-III and RVEA need at least two objectives; **VAMOS 1.5.3:** GDE3 needs `pop_size >= 4`, as its three DE vectors differ from each other and from the target. The table is `vamos.engine.algorithm.catalog.ALGORITHM_MINIMUMS`. **Development after 1.6.0:** `vamos.algorithms.objective_range(name)` returns the smallest and largest number of objectives of an algorithm (`maximum` is `None` when there is none), and both limits are checked before the run: DE, SHADE, L-SHADE, CMA-ES, PSO, GA, ILS, SA, VNS and tabu search take one objective only; the first three need `pop_size >= 4`, the next two `pop_size >= 2`, and GA as many as its tournament. The other four have no population, so `optimize` rejects `pop_size` for them, and a study applies its shared `pop_size` to its other algorithms. `vamos` checks the largest number of objectives too, and `--validate-config` with it. VAMOS 1.1.0 failed later with an error from the parent tournament or from moocore, and AGE-MOEA ran a single-objective problem.

**Development after 1.6.0:** the same checks cover the encodings that an algorithm runs. GDE3, PPS, ToP, DE, SHADE, L-SHADE, CMA-ES and PSO need real variables. SMPSO needs real or mixed variables, and a mixed problem without a permutation segment. ILS, SA, VNS and tabu search need permutation or binary variables. The other algorithms run every encoding. With another problem, `optimize` raises `ConfigurationError`, study planning raises `UnresolvedStudyTaskError` with `UNSUPPORTED_ENCODING`, and `vamos` stops with exit code 2 before the run. With several problems, those that the algorithm can run still do, and the others are reported as failed. The table is `vamos.engine.algorithm.catalog.SUPPORTED_ENCODINGS`. In VAMOS 1.6.0 and earlier, `vamos study plan` and `vamos study create` accepted such a pair; its tasks then failed with a `ValueError`, and the study did not say why.

**VAMOS 1.2.0:** with `pop_size`, `NSGAIIIConfig.default()` uses the complete lattice with the most directions that fit in it, for any number of objectives (four divisions, 70 directions, for 100 individuals and five objectives, which used to fail with six divisions and 210 directions); `RVEAConfig.default()` uses the lattice of exactly `pop_size` vectors and otherwise fails at once naming the nearest valid sizes, such as 91 or 105 for three objectives. Without `pop_size`, both still use 12 divisions for three objectives and 6 for four or more.

### Reference and weight vectors

**VAMOS 1.5.0:** MOEA/D, NSGA-III and RVEA take their vectors from the same kind of option, as jMetal and Evolver configure them from the same weight files, so that the three algorithms can start from the same vectors: MOEA/D's `weight_vectors`, NSGA-III's `reference_directions` and RVEA's new `reference_vectors`, a mapping (or builder method) with these keys:

| Key | Vectors |
| --- | --- |
| `path` | A file with one vector per line, its components separated by whitespace or commas, or a directory with jMetal's `W{n_obj}D_{pop_size}.dat` files, such as the jMetal files VAMOS ships in `vamos/resources/weights`. A path that does not exist raises `ConfigurationError` before any evaluation; so does a directory without the file, for NSGA-III and RVEA. |
| `divisions` | The complete Das-Dennis lattice of that many divisions, `comb(H + m - 1, m - 1)` vectors with `m` objectives. RVEA's `n_partitions` is the same lattice. |
| `divisions` and `inner_divisions` | Deb and Jain's two-layer lattice: the boundary lattice of `divisions` and the lattice of `inner_divisions` shrunk by half towards the centre of the simplex (`w / 2 + 1 / (2 m)`, as pymoo's multi-layer directions and PlatEMO's `UniformPoint`), boundary rows first. With eight objectives, `divisions=3` and `inner_divisions=2` give 120 + 36 = 156 vectors. A single lattice of few divisions has every vector on the boundary of the simplex when the objectives are many. |
| `method` and `seed` | **VAMOS 1.5.3:** `method="riesz_energy"` generates the Riesz s-energy set of Blank et al. (2021) with exactly one vector per individual, `pop_size` vectors, for any number of objectives from 2 and any population from the number of objectives to 5000 individuals; `seed`, a non-negative integer (0 when left out), seeds its random start. It excludes the other keys. |

`inner_divisions` needs `divisions` and excludes `path`, and an unknown key raises `ConfigurationError`. A plain string is a `path`. The inside layer must add directions: layers that share one (two objectives with `divisions=4` and `inner_divisions=2`, whose three inside directions are on the boundary lattice) raise `ConfigurationError`, as a repeated vector is a niche that never gets its own individual; Deb and Jain's usual settings never do: when `inner_divisions` is smaller than the number of objectives `m`, every inside direction has a coordinate `1 / (2 m)`, which a boundary layer of fewer than `2 m` divisions does not have. The file or lattice is the population: MOEA/D and RVEA need exactly one individual per vector, NSGA-III at least one. MOEA/D keeps its other rules: with one or two objectives its weights are uniform unless `inner_divisions` is given, a directory without the file gets the lattice of exactly `pop_size` vectors and saves it there with a `RuntimeWarning` (jMetalPy's behaviour), and without options it runs the populations that [`moead_populations`](api/algorithms/moead.md#populations-with-weight-vectors) lists. Files may depart from the simplex by jMetal's rounding (`1e-5`) and are not renormalized.

**VAMOS 1.6.0:** `vamos.algorithms.read_vector_file(path, n_obj)` reads and checks a file as a run reads its `path`, and `vamos.algorithms.packaged_vector_files(n_obj)` maps the number of vectors of each file that VAMOS ships for `n_obj` objectives to its path: `packaged_vector_files(3)[100]` is `W3D_100.dat` (see [Archive subsets and vector files](api/archive-subsets-and-vectors.md)).

The resolved spec of a run records where the vectors come from: MOEA/D always, in `algorithm.resolution.weight_vectors`, now also `{"source": "two_layer", "divisions": 3, "inner_divisions": 2, "vectors": 156}`; NSGA-III and RVEA when the configuration names a path, in `algorithm.resolution.reference_directions` (`{"source": "file", "file": "W3D_100.dat"}`) and `algorithm.resolution.reference_vectors` (with `"vectors"`, the population). Their lattices are already stated by the configuration, so a run without a path keeps the resolved spec, and the task id, of VAMOS 1.4.0, and runs and studies stored by 1.4.0 still verify and resume exactly. When a run starts, a `path` is bound to what the run reads: a directory becomes its `W{n_obj}D_{pop_size}.dat`, and `sha256` records the digest of the file's vectors (`sha256:` and the SHA-256 of their shape and float64 values, so a file rewritten with other separators keeps it). The resolved configuration holds both, the records come from it alone, so verification needs neither the file nor the machine it was on, and replay refuses, before any evaluation, a file whose vectors have changed instead of running another experiment. This binds MOEA/D's and NSGA-III's files too, which VAMOS 1.4.0 replayed with whatever the file held; a MOEA/D directory without the file, whose run generates the lattice, is not bound. A `sha256` given in a configuration pins the file in the same way. **VAMOS 1.5.3:** [PPS](../algorithms/pps.md) takes MOEA/D's `weight_vectors`, and its runs, studies and tuning record, bind and size them as MOEA/D's: `algorithm.resolution.weight_vectors` in the resolved spec, a weight file bound to its digest when a study is planned, and the largest population with weight vectors in `vamos tune`. [C-TAEA](../algorithms/ctaea.md#weight-vectors-from-a-file-or-a-lattice) takes the same keys in `weight_vectors`, which replace the vectors it generates from `pop_size`: exactly one per individual, so 100 with `W3D_100.dat` and three objectives, with every component raised to its floor of `1e-6`; it reads a file with two objectives too. Its runs and studies bind a file to its digest as MOEA/D's, and the resolved spec records it in `algorithm.resolution.weight_vectors` (`{"source": "file", "file": "W3D_100.dat", "vectors": 100}`) only when the configuration names a path, so a run without the option keeps its resolved spec and task id.

**VAMOS 1.5.3:** lattices exist only for the sizes `comb(H + m - 1, m - 1)` (91, 105, 120 with three objectives) and jMetal's files only for the sizes it ships, so NSGA-III and RVEA had no vectors for 100 individuals with three objectives, and no algorithm had them for most populations with five or more. `method="riesz_energy"` gives every population its own vectors. They are the Riesz s-energy set of [Blank, Deb, Dhebar, Bandaru and Seada (2021)](https://doi.org/10.1109/TEVC.2020.2992387), the `pop_size` points of the simplex that minimize `sum 1 / ||w_i - w_j|| ** s` with the paper's `s = m ** 2`: a gradient descent with Adam on the logarithm of the energy, projected onto the simplex, from the boundary of the largest lattice that fits and the farthest of many uniform random points (`vamos.engine.reference_directions.riesz_energy`). The `m` axes stay fixed, so the set holds the extreme vectors; every other vector moves. The same `m`, `pop_size` and `seed` give the same vectors bit for bit, and 100 vectors of three objectives take a fraction of a second. Their spacing is close to that of a lattice at its sizes and to that of pymoo's `get_reference_directions("energy", ...)`: 100 vectors of three objectives are at least 0.098 apart for seeds 0 to 4 (pymoo 0.101, jMetal's `W3D_100.dat` 0.101), and 126 of five objectives at least 0.277 (the lattice of five divisions 0.283).

```python
from vamos.algorithms import MOEADConfig

config = (
    MOEADConfig.builder()
    .pop_size(100)
    .neighbor_size(20)
    .delta(0.9)
    .replace_limit(2)
    .crossover("sbx", prob=0.9, eta=20.0)
    .mutation("pm", prob="1/n", eta=20.0)
    .aggregation("tchebycheff")
    .weight_vectors(method="riesz_energy", seed=1)
    .build()
)
```

PPS's `weight_vectors`, NSGA-III's `reference_directions` and RVEA's `reference_vectors` take the same `method` and `seed`, in their builder methods and in the mappings of studies and experiment files (`{"method": "riesz_energy", "seed": 1}`); NSGA-III then has one direction per individual. The resolved spec records the set in `algorithm.resolution` under the field's name, for the four algorithms: `{"source": "riesz_energy", "seed": 1, "vectors": 100, "sha256": "sha256:..."}`, with the digest of the vectors the run starts from; verification rebuilds the record, so a run whose vectors another version of VAMOS would generate differently does not verify as exact, and replay refuses it. Study planning accepts the method for two or more objectives and any population from the number of objectives to 5000 individuals, and rejects another problem or population before any task runs, as the run would reject it. Without `method`, every algorithm runs the vectors it ran before, and its configuration and resolved spec are unchanged.

**VAMOS 1.6.0:** nine of the 31 jMetal files that VAMOS ships in `vamos/resources/weights` are complete Das-Dennis lattices: `W3D_91.dat`, `W3D_120.dat` and `W3D_136.dat` (12, 14 and 15 divisions), `W4D_165.dat` and `W5D_495.dat` (8), `W10D_220.dat` and `W10D_715.dat` (3 and 4), and `W15D_120.dat` and `W15D_680.dat` (2 and 3). None is a two-layer lattice, and the other 22 are not lattices:

- `W8D_156.dat` and `W10D_275.dat` are the union of the lattices of 3 and 2 divisions, both on the boundary of the simplex. The lattice of 2 divisions is not shrunk towards the centre, so each axis is in both and the files repeat 8 and 10 of their vectors (148 and 265 are distinct), and no vector lies inside the simplex. They have the size of Deb and Jain's two-layer lattice of `divisions=3` and `inner_divisions=2`, which these options give, but not its vectors: that lattice repeats none and has 36 (eight objectives) or 55 (ten) vectors inside the simplex.
- The other 20, `W2D_300.dat` to `W2D_1000.dat`, `W3D_100.dat`, `W3D_300.dat`, `W3D_500.dat` to `W3D_1200.dat`, `W4D_100.dat` and `W5D_1000.dat` to `W5D_2500.dat`, are irregular sets: the distance from a vector to its nearest other vector varies, from 0.101 to 0.119 in `W3D_100.dat` and from 0.094 to 0.239 in `W5D_1000.dat`, where every vector of a lattice has the same one. `W3D_300.dat` and the two-objective files have the size of a lattice (23 divisions, and one division fewer than vectors with two objectives) but other vectors.

Reading a vector file that repeats vectors now gives a `RuntimeWarning` with the counts, such as `repeats 8 of its 156 vectors, 148 distinct`, and the file is read as before. A row repeats an earlier one when every component is within `1e-5` of it, the rounding within which a file's rows may depart from the simplex. The warning comes from the `path` of MOEA/D, PPS, NSGA-III, RVEA and C-TAEA, the only way a packaged file now runs. VAMOS 1.5.3 read such files silently, although it rejects a two-layer lattice that repeats a direction, and MOEA/D and PPS ran `W8D_156.dat` and `W10D_275.dat` without weight options for 156 individuals with eight objectives and 275 with ten.

**VAMOS 1.6.0:** the Riesz s-energy set is the vectors of every population that no Das-Dennis lattice has. MOEA/D and PPS without weight options, and RVEA's default configuration (`RVEAConfig.default(pop_size=...)`, as `optimize`, studies, Studio and the command line build it), run the lattice of exactly `pop_size` vectors when there is one, and otherwise the `pop_size` vectors of `method="riesz_energy"` with seed 0, the same for every run seed: `vamos.engine.reference_directions.riesz_energy(n_obj, pop_size, seed=0)`. They run any population from the number of objectives to 5000 individuals; outside that range a population without a lattice raises `ConfigurationError` when the run starts, `RVEAConfig.default()` raises at once, and study planning rejects the task with `REFERENCE_DIRECTION_POPULATION_MISMATCH`.

- **The packaged files run only when a configuration names them with `path`.** VAMOS 1.5.3 ran `W3D_100.dat`, `W4D_100.dat`, `W3D_500.dat` to `W3D_1200.dat`, `W5D_1000.dat` to `W5D_2500.dat`, `W8D_156.dat` and `W10D_275.dat` for MOEA/D and PPS without options, and other populations without a lattice failed; RVEA failed for every population without a lattice. The command line passed the directory of packaged files to every MOEA/D run, so it read `W3D_91.dat` where `optimize` generated the lattice, and saved a lattice it generated in that directory; it now builds the weights of `optimize`.
- **Unchanged:** two objectives (uniform weights), NSGA-III (the largest lattice that fits in `pop_size`), C-TAEA (its own vectors), the lattice sizes, and every explicit `path`, `divisions`, `inner_divisions` and `method`. RVEA's `n_partitions` and `divisions` must still match `pop_size`. An explicit choice always takes the place of the Riesz s-energy set: a study's `algorithm_configs` with RVEA's `n_partitions`, or MOEA/D's and PPS's `weight_vectors`, keeps that lattice, and one that does not fit the population fails as in VAMOS 1.5.3 (RVEA's when the study is planned, MOEA/D's and PPS's when the run starts). A `seed` without a `method` raises `ConfigurationError`; it is not the default set's seed.
- **Default populations.** MOEA/D without `pop_size` runs 100 individuals from four objectives up (`n_obj` with more than 100), with the Riesz s-energy set, instead of the lattice of 6 divisions (84, 210, 462, 1716 and 5005 individuals with 4, 5, 6, 8 and 10 objectives), so `optimize("dtlz2", algorithm="moead", n_obj=10, max_evaluations=1000)` runs instead of raising; it keeps 100 with two objectives and 91 with three. `PPSConfig.default()` keeps the paper's 300 subproblems with any number of objectives, where with four or more it took the largest population up to 300 with a lattice or a file (286 with four objectives, 156 with eight), and `optimize` runs PPS's quick default population as it is (130 instead of 120 for DTLZ2 with four objectives). [`moead_populations`](api/algorithms/moead.md#populations-with-weight-vectors) lists every population from `n_obj` to 5000 and the lattices above, `vamos tune` runs a sampled MOEA/D, PPS or RVEA population as it is (it ran 136 for a sampled 150 with three objectives), with RVEA's vectors chosen as `RVEAConfig.default()` chooses them, and Studio passes its population to MOEA/D, PPS and RVEA.
- **Records and replay.** The resolved configuration of such a run names the set, `{"path": null, "divisions": null, "method": "riesz_energy", "seed": 0}` in MOEA/D's and PPS's `weight_vectors` and RVEA's `reference_vectors`, as if the configuration had asked for it, and `algorithm.resolution` records `{"source": "riesz_energy", "seed": 0, "vectors": 100, "sha256": "sha256:..."}`. Verification and replay take the vectors from the stored configuration and never choose them again, so a later change of the rule cannot replay other vectors. A run or study task stored by VAMOS 1.5.3 whose `algorithm.resolution.weight_vectors` is `{"source": "packaged_file", ...}` did not name its file in the configuration: its reconstruction raises `ResolvedSpecMismatchError` naming the file, so verification reports it unavailable for replay, and replay, study execution and resume refuse it before any evaluation instead of running the Riesz set. Replay already requires the VAMOS version that created a run.

### The command line and `optimize`

**Development after 1.6.0:** a top-level `vamos` run and `vamos.optimize` start from the same
configuration. With the same problem, algorithm, population, budget and seed, and no algorithm configuration,
they give the same result, and each run records what it resolved. `tests/experiment/test_cli_api_parity.py`
checks it for every algorithm and encoding.

- **Result mode:** both return the final population, `result_mode="population"`, dominated and infeasible rows
  included. SMPSO returns its leaders archive, PPS the output of its paper, and an algorithm for one objective its
  best solution. For the non-dominated feasible solutions, write `result_mode: non_dominated` in the algorithm's
  block of a config file, or take `front()` of the loaded result. The hypervolume, the spread and the plot of the
  command line use only those solutions.
- **Operators:** both take these when a run names none. Some algorithms have their own for real variables, given
  in their pages.

| Variables | Crossover | Mutation |
| --- | --- | --- |
| Real | SBX (0.9, eta 20) | polynomial (`1/n`, eta 20) |
| Binary | uniform (0.9) | bit-flip (`1/n`) |
| Integer | SBX (0.9, eta 20) | polynomial (`1/n`, eta 20, `min_step` 1) |
| Permutation | OX (0.9) | swap (0.1 per solution) |
| Mixed | `mixed` (0.9) | `mixed` (`1/n`) |

- **Objectives:** both refuse AGE-MOEA, C-TAEA, NSGA-III, RVEA and SMS-EMOA with one objective.
- **Populations:** without a population, `optimize` derives one from the problem and the budget, and the command
  line runs 100 solutions. Give `pop_size` and `--population-size` to compare them.

In VAMOS 1.6.0 and earlier each path had its own defaults. The command line returned the non-dominated solutions
of AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, GDE3, IBEA, MOEA/D, PAES, PESA-II, PPS, RVEA, SMS-EMOA, SPEA2 and ToP,
crossed binary variables with HUX (0.9), and crossed integers with uniform crossover (0.9) and mutated them with
`reset` (`1/n`). `optimize` ran NSGA-II on permutations with a swap probability of `2/n`.
[Migrating to VAMOS 2.0](../project/migrating-to-2.0.md#default-operators) says how to repeat those runs.

**Development after 1.6.0: the default polynomial mutation of integers moves by at
least 1.** It rounds its step to an integer, and with eta 20 the step is nearly
always below one half when the variable has few values. In VAMOS 1.6.0 and
earlier, and today without the option `min_step`, a variable chosen for mutation
changes in this share of the cases:

| Values of the variable | 0 to 1 | 0 to 2 | 0 to 4 | 0 to 10 | 0 to 20 | 0 to 100 |
| --- | --- | --- | --- | --- | --- | --- |
| Polynomial, eta 20 | never | 0.2 % | 5 % | 30 % | 55 % | 88 % |

A value that the population loses then hardly ever comes back. With `min_step=1`,
which the default configurations of every algorithm set, a variable that rounding
would leave as it was moves by 1 in the direction of its mutation or, from a
bound, in the other one. So every chosen variable changes, and the larger steps
stay as they were. A configuration that names the mutation itself takes the
option only when it is given, `.mutation("polynomial", prob="1/n", eta=20.0, min_step=1)`,
so the configurations written for VAMOS 1.x keep their results. `min_step` is an
integer of at least 0; the mixed operator and the tuning spaces do not have it.

**VAMOS 1.3.0:** NSGA-III's SBX has distribution index 30 on the
command line too, as in Deb and Jain (2014), pymoo and the MOEA Framework, and
as `NSGAIIIConfig.default()` already had (jMetal's NSGA-III examples keep its
general SBX default, 20). VAMOS 1.2.1 and earlier used 20 on the command line.
Command-line NSGA-III runs on real-coded problems therefore follow a different
trajectory; `--nsga3-crossover-eta 20` reproduces the earlier setting.

### Termination criteria

**VAMOS 1.2.0:** every algorithm's `run(problem, termination=...)`
and `initialize`, and `optimize(termination=..., algorithm_config=...)`, accept
the same three criteria:
`("max_evaluations", n)`, the total number of evaluations;
`("n_gen", g)`, `g` generations of `pop_size` evaluations, the initial
population included, so `g * pop_size` evaluations; and
`("hv", {"target_value": t, "reference_point": r, "max_evaluations": n})`,
which stops once the hypervolume of the result source against `r` reaches `t`,
within `n` evaluations. Counts must be positive integers: `("max_evaluations",
150.9)` raises `ValueError`, while an integral float such as `1e4` is accepted.
Every result has `hv_reached`, whether the HV target stopped the run.
**Development after 1.6.0:** its alias `hv_converged`, which NSGA-III, SMS-EMOA,
IBEA, PAES and PESA-II kept, is gone, and `hv` rejects the key `allow_ref_expand`,
which had no effect. In VAMOS 1.1.0, AGE-MOEA and RVEA accepted `n_gen` but not `hv`, the other seven accepted
`hv` but not `n_gen`, `run()` truncated a fractional budget, and NSGA-III,
SMS-EMOA and IBEA reported only `hv_converged`, so the CLI never recorded that
their HV target was reached.

**Development after 1.6.0:** with constraints, only feasible solutions count
towards the target of `hv`, and of `--hv-threshold`, and without any the
hypervolume is 0, as in the [indicators of a study](../guide/studies.md). VAMOS 1.6.0
and earlier measured every solution that the result reports. An infeasible one
can dominate the whole front, so a run could stop in its first evaluations with
`hv_reached` true and nothing feasible, and an evaluation count taken from such a
run is not the effort to reach the target. Runs without constraints, or with
`constraint_mode="none"`, which ignores them, do not change.

**VAMOS 1.3.0:** `optimize(termination=("max_time", seconds))`
stops a run of any built-in algorithm once `seconds` of wall-clock time have
passed since it started, checked after each generation (MOEA/D after each
`pop_size` evaluations, SMS-EMOA after each step), so a run can overrun the
limit by one generation. `("max_time", {"seconds": s, "max_evaluations": n})`
also stops it after `n` evaluations, whichever comes first; without
`max_evaluations` there is no evaluation budget. Schedules that measure progress
against the budget, such as ToP's phases, CMOEA-MS's stages, L-SHADE's
population (development after 1.6.0), PPS's control generation and the
constraint-handling techniques that relax over the run, then barely advance, so
give them `max_evaluations`. A live callback still receives every generation, and
its `should_stop` still stops the run first. `result.meta["time_limit_reached"]`
says whether the time limit stopped the run, and `load_result` restores it from
the manifest. **A run limited by time is not
reproducible**, on another machine or on the same one: how many evaluations
fit in the time depends on the hardware and its load. Its resolved spec records
`vamos.termination:max_time@1` with `{"seconds": s, "max_evaluations": n}`
(`null` without a cap) and `determinism.declared: false`; its manifest's
`replayability` gives the reason `wall_clock_termination`, and
`outcome.termination_reason` is `max_time` or, when the cap stopped it,
`max_evaluations`. `verify_run` reports it as not exactly replayable and
`reproduce` refuses it; rerun `("max_evaluations", n)` with its
`outcome.evaluations` for a run with the same budget. Only `optimize` takes this
criterion; an algorithm's own `run()` and `initialize()` do not.

**Development after 1.6.0:** `optimize(termination=("any", {...}))` combines
criteria and stops at the first one met: `max_evaluations`, `n_gen`, `hv` and
`max_time`, with the values they take alone, and, for a problem with one
objective, `target` and `stagnation`
([Optimize one objective](../guide/single-objective.md#stop-at-the-first-of-several-criteria)).
`hv` needs no `max_evaluations` of its own there. The schedules that measure
progress against the budget use the smallest one given. `result.meta["stopped_by"]`
and the manifest's `outcome.termination_reason` name the criterion that stopped
the run. An algorithm's own `run()` and `initialize()` accept `any` with
`max_evaluations`, `n_gen` and `hv`. ILS, VNS, SA, tabu search, L-SHADE, CMA-ES and PSO
reject `n_gen`, alone and in combination, because their generations take
different numbers of evaluations.

**Development after 1.6.0:** `optimize` accepts an integral float, such as
`1e4`, in the three criteria and in the `max_evaluations` of `max_time`, and
records the integer. VAMOS 1.6.0 and earlier refused `("max_evaluations",
1e4)`; they ran `("n_gen", 10.0)`, but recorded `10.0`, so `reproduce` refused
the run.

**VAMOS 1.2.0:** all nine algorithms implement the same
step-by-step protocol: `initialize(problem, termination, seed)` evaluates the
initial population; repeat `ask()`, evaluate the returned decision vectors, and
`tell(...)` the objectives (and constraints) until `should_terminate()`; then
`result()` returns what `run()` would. With the same seed, the result equals
`run()`'s. `tell` returns `True` once the HV target is reached. In VAMOS 1.1.0,
NSGA-II and MOEA/D had no public `initialize`, `should_terminate` or `result`,
and `tell` of NSGA-III, SMS-EMOA and IBEA always returned `False`.

**Development after 1.6.0:** `tell` takes the same forms in every algorithm: the
array of objectives, a mapping with `"F"`, or an object with `F`, the last two
with `"G"` or `G` when the problem has constraints. `F` and `G` need one row per
decision vector of `ask()`; for a single one, flat values are enough. A result
with other shapes, or without a `G` that the algorithm needs, raises `ValueError`
and changes nothing, so `tell` can be called again with the right one. Without a
pending `ask()` it raises `RuntimeError`. In VAMOS 1.6.0 and earlier, MOEA/D took
only an object with both `F` and `G`. NSGA-III could take fewer rows than it had
asked for, MOEA/D more, and PAES any number of constraint values, without an
error. SMS-EMOA lost the pending solution when the result was malformed.

### Changes included in 1.0.1

- **SMPSO on mixed problems (development after 1.6.0):** the command line runs them with the `mixed` mutation, as `optimize` does; in VAMOS 1.6.0 and earlier `vamos --algorithm smpso --problem mixed_design` stopped with an error about `polynomial`. A mixed problem with a permutation segment (`perm_idx`) stops before the first evaluation with an error that says so: a particle moves by adding a velocity, which does not keep a permutation. Earlier versions evaluated the initial swarm and then failed on an invalid permutation. The other algorithms for mixed problems accept such a problem.
- **SMPSO:** `archive_size` controls search leaders, `.external_archive(...)` configures a separate result archive, and explicit `population` mode returns the final swarm. Version 1.0.0 returned the leaders archive without honoring these independent result controls.
- **AGE-MOEA and RVEA:** constraint-aware survival and constraint-aligned results are included when constraint handling is enabled. Version 1.0.0 did not enforce constraints in survival. `constraint_mode="none"` remains an explicit opt-out.
- **RVEA:** continue to use a numeric mutation probability such as `1.0 / problem.n_var`. Its variation setup still does not resolve the `"1/n"` shorthand in 1.0.1.
- **NSGA-III:** the constraint limitation above remains in 1.0.1.

These are implementation fixes under the existing stability policy. Record the package version and, for a source checkout, its commit. See the [1.0.1 release notes](../project/release-notes-1.0.1.md) before comparing or replaying older experiments.

## Optional baselines

- PyMOO NSGA-II (real and permutation), jMetalPy NSGA-II (real and permutation), PyGMO NSGA-II.
- Enabled via `--include-external`; install with `python -m pip install "vamos-optimization[research]==1.1.0"`. These third-party integrations are **Experimental**, outside the stable VAMOS algorithm contract.

**VAMOS 1.2.0:** these baselines are removed, with `--include-external`, `--external-problem-source` and the `research` extra. VAMOS depends on no other optimization framework.

## Backends

- NumPy (default): vectorized CPU kernels.
- Numba: JIT acceleration for supported kernels (set `VAMOS_USE_NUMBA_VARIATION=1` for permutation/binary/integer variation). **Development after 1.6.0:** `engine="numba"` alone compiles the permutation and integer operators [listed below](#numba-engine-coverage).
- MooCore: accelerated kernels via `moocore`. Install optional backends with `python -m pip install "vamos-optimization[compute]==1.6.0"`; see [installation](../guide/installation.md).

### Backend roles

| Backend | Status | Best use |
|---------|--------|----------|
| `numpy` | Stable | Exact reference backend and deterministic default. |
| `numba` | Optional backend | JIT implementations of supported kernels; includes compilation cost on first use. |
| `moocore` | Optional backend | Native non-dominated sorting/hypervolume operations where available; not every algorithm step is accelerated. |

**VAMOS 1.2.0:** the three backends follow the same trajectory for
every built-in algorithm with the same seed. The tests compare NumPy with Numba
and NumPy with MooCore.
- **Tournaments:** with a tournament size above two, the tournament keeps the
  best rank when crowding distances are NaN or -inf, and uses fractional ranks
  as given. VAMOS 1.1.0 could let a worse rank win in NumPy and truncated ranks
  to integers in both NumPy and Numba.
- **MooCore survival:** it returns arrays the caller owns; it returned views of
  buffers that the next survival overwrote. The undocumented
  `VAMOS_MOOCORE_HV_CONTRIB` variable, which switched it to
  hypervolume-contribution truncation, is removed.

### Automatic engine selection

VAMOS 1.1.0 expands the automatic Numba preference to all nine built-in
algorithms. Version 1.0.2 applied it only to NSGA-II and MOEA/D.

| Request | Effective engine |
| --- | --- |
| Omitted / `None` | NumPy, preserving the stable 1.x default |
| `"auto"`, any of the nine built-in algorithms | Numba if its dependency and backend load and JIT is enabled; otherwise NumPy |
| `"auto"`, external/plugin/unknown algorithm | NumPy; no compatibility claim for custom algorithms |
| `"numpy"`, `"numba"`, `"moocore"` | Exactly the requested engine; unavailable engines raise an error |

**VAMOS 1.2.0:** an algorithm class built directly without a
kernel, such as `NSGAII(config)`, also uses NumPy. VAMOS 1.1.0 used Numba there
whenever Numba was installed. The backends follow the same trajectory, so only
the speed changes; pass `kernel=NumbaKernel()` to keep the compiled kernels.

Pass `engine="auto"` to `optimize`, `engine="auto"` in `StudySpec`, or
`--engine auto` on the CLI. It does not install optional packages, benchmark the
workload, choose MooCore, compile kernels during selection, or consume random
draws. Missing or incompatible optional imports fall back before optimization;
the effective engine is recorded in result metadata and the canonical resolved
specification. Diagnostics for load failures are available through VAMOS logging.
`NUMBA_DISABLE_JIT=1` also selects NumPy in auto mode.

After selection, compilation or execution errors propagate; VAMOS does not
restart an optimization under another engine. Retrying could repeat objective
side effects or consume a different random stream. The NumPy single-pair SBX
and MOEA/D optional shortcuts also tolerate unloadable Numba installations.

An explicit `auto` request is retained in the requested configuration. Saved
runs and created studies freeze the **resolved** engine: exact replay, study
resume, and retry do not rerun auto selection. If that stored engine becomes
unavailable, they fail rather than silently substitute NumPy. A newly resolved
auto configuration can select differently in another environment; pin
`engine="numpy"` or `engine="numba"` and record the environment when that matters.
Existing 1.0 artifacts and schema versions are unchanged. Expanding the
environment-dependent auto heuristic does not change the stable omitted default
or promise cross-environment bitwise reproducibility.

**VAMOS 1.2.0:** the NumPy engine sorts two-objective populations
into fronts in O(N log N) by a sweep over the first objective, instead of
comparing every pair of rows, with the same ranks and fronts (ties and
duplicated rows included). Sorting 1000 rows takes about 0.4 ms instead of
33 ms. Three or more objectives still compare every pair, in O(M N²); for large
populations there, prefer `engine="auto"` or `engine="numba"`.

Numba is a throughput preference, not a guarantee of a faster first call.
Compare an empty JIT cache in a fresh process, a fresh process with a populated
disk cache, and repeated runs with warm JIT separately. The reproducible
[benchmark harness](https://github.com/vamos-optimization/VAMOS/tree/main/experiments/numba_acceleration)
supports `numpy`, `numba`, and `auto`; see also
[Measure backend performance](../tutorials/measure-performance.md).

### Numba engine coverage

`engine="numba"` replaces selected numerical steps with compiled kernels. Each
kernel is written to reproduce the NumPy reference: the same random draws in the
same order, the same tie-breaking and the same floating-point operations. The
repository's parity tests check that the built-in algorithms follow identical
trajectories under both engines for the same seed in the same environment;
cross-backend bitwise equality nevertheless remains outside the
[stability promise](../project/stability-and-versioning.md). Selecting an engine
never compiles problem evaluation.

| Algorithm | Compiled with `engine="numba"` | Stays in NumPy/Python |
| --- | --- | --- |
| NSGA-II | Non-dominated ranking and crowding, survival, tournament selection, SBX, polynomial mutation; the whole one-offspring steady-state step in its supported configuration (below) | Feasibility ordering, archives, steady-state front maintenance outside that configuration |
| NSGA-III | Ranking and crowding, tournament selection (**VAMOS 1.5.0:** where configured, and the violation tournament of random parents under constraints), SBX, polynomial mutation | Random parent draws, normalization, association to reference directions, niching (it shuffles with the run generator inside the loop) |
| MOEA/D | Differential-evolution children, SBX, polynomial mutation, neighbourhood replacement; the whole one-offspring step (see below) | Weight geometry; parent sampling and repair outside the compiled one-offspring step |
| SMS-EMOA | The steady-state step (VAMOS 1.2.0, see below): child variation and clipping, front insertion, two-objective hypervolume contributions, crowding, feasibility-first removal; tournament selection where configured | Parent sampling draws, hypervolume contributions for three or more objectives (MooCore when installed), archives |
| SPEA2 | SBX, polynomial mutation, lexicographic archive truncation | Strength/raw fitness and density (vectorized NumPy) |
| IBEA | Tournament selection, SBX, polynomial mutation, indicator-based removal | Indicator matrix |
| SMPSO | Turbulence mutation, leaders-archive crowding truncation | Velocity/position updates (vectorized NumPy), deduplication |
| AGE-MOEA | Non-dominated ranking, tournament selection, SBX, polynomial mutation, greedy survival scores | Front normalization and pairwise Minkowski distances |
| RVEA | SBX, polynomial mutation | Angle-penalized survival and reference-vector adaptation (vectorized NumPy) |
| PAES (VAMOS 1.5.3) | Its default mutation (polynomial, then clipping), the comparisons with the current solution and the archive, and the grid's crowding | Other mutations, through the variation pipeline; the updates of the archive |
| GDE3 (VAMOS 1.5.3) | The crowding-distance pruning of the front that overflows | DE/rand/1/bin, the selection and the non-dominated sorting under constraint-domination (vectorized NumPy) |
| PESA-II (VAMOS 1.5.3) | The comparisons of each candidate with the archive, and the grid that chooses the member that leaves an over-full archive | Region-based selection (vectorized NumPy); the variation, through the variation pipeline; the updates of the archive |
| DE (development after 1.6.0) | The donors, and the trial vectors with the default repair | The random numbers, the other repairs and the selection (vectorized NumPy) |
| SHADE and L-SHADE (development after 1.6.0) | The trial vectors, with the default repair | The random numbers, the memory, the other repairs, the selection and the archive (vectorized NumPy) |
| CMA-ES (development after 1.6.0) | Nothing | The samples, the adaptation of the distribution and the penalty of the bounds (vectorized NumPy and its linear algebra) |
| PSO (development after 1.6.0) | The moves of the swarm, and the best neighbour of each particle of the ring | The random numbers and the memory of the swarm (vectorized NumPy) |
| GA (development after 1.6.0) | Tournament selection, SBX, polynomial mutation; the permutation and integer operators below | The ranking and the replacement (vectorized NumPy); the operators without a compiled version |
| CRO (development after 1.6.0) | The settlement of the larvae; the same operators as GA | The budding and the depredation; the operators without a compiled version |
| CRO-SL (development after 1.6.0) | The settlement of the larvae, polynomial mutation, and the crossovers with a compiled version when they are substrates | The other substrates, the local search, the budding and the depredation |
| ILS and VNS (development after 1.6.0) | The whole descent, with the moves of a problem that evaluates them from what they change | The random change of a local optimum and the acceptance; the descent, when each neighbour is evaluated as a whole solution |
| Tabu search (development after 1.6.0) | The whole search between two changes of the tenure, with the moves of a problem that evaluates them from what they change | The random tenures; the choice of the moves, when each neighbour is evaluated as a whole solution |
| SA (development after 1.6.0) | The moves of a temperature and their acceptance, with the moves of a problem that evaluates them from what they change | The schedule and the random numbers; the moves, when each neighbour is evaluated as a whole solution |

**Development after 1.6.0:** `engine="numba"` compiles these operators, with the same children bit by bit, in GA, CRO,
NSGA-II, IBEA, AGE-MOEA, RVEA, PAES and PESA-II:

- For permutations, the crossovers `ox`, `pmx`, `cycle` and `position`, and the mutations `swap`, `insert`, `inversion`
  and `two_opt`.
- For integers, `sbx` and `polynomial`.

MOEA/D, NSGA-III, SMS-EMOA and SPEA2 run them in NumPy. The other operators for these encodings, and those for binary
and mixed variables, use NumPy with every engine.

**On some machines, such as Linux servers with AVX-512, the operators run in NumPy with `engine="numba"` too.** There,
the powers of Numba and NumPy can differ in the last digit. VAMOS checks it and, when they differ, keeps the NumPy
operators for every encoding: the results are the same, without the gain in time. The rest of each algorithm still runs
compiled.

**VAMOS 1.2.0:** steady-state NSGA-II (`.steady_state()`, one
offspring per step) runs each step as a few compiled calls under
`engine="numba"`: the binary tournament, SBX on the mating pair, clip repair,
polynomial mutation, the insertion of the evaluated child into the cached
fronts, crowding and the truncation back to the population size. Random values
are still drawn from the run generator in the NumPy order, and the truncated
front is still ordered with `np.argsort`, so the trajectory is the NumPy
engine's. This covers unconstrained runs with binary tournament selection, SBX,
polynomial mutation and the default clip repair. Constrained problems, other
selection, crossover, mutation or repair operators, genealogy tracking,
immigration, parent-selection filters and non-breeding indices keep the
NumPy/Python steady-state path, as does any step with non-finite objective
values. External archives and hypervolume termination behave the same on both
paths.

**VAMOS 1.2.0:** with `batch_size=1` (the default), MOEA/D under
`engine="numba"` compiles each whole step: parent selection, DE or SBX,
polynomial mutation, the clip repair, the ideal point and the neighbourhood
replacement. Python only draws the random numbers from the run generator, in the
order of the NumPy step, and evaluates the problem, so trajectories stay
identical. The compiled step covers real-coded runs with DE or SBX crossover,
polynomial mutation and the clip repair (the defaults), every aggregation,
constraints, external archives, live callbacks and HV termination. Genealogy
tracking, `batch_size > 1`, other operators or repairs, other array types, and
platforms where compiled variation stays disabled (see below) keep the
per-operator path described in the table.

**VAMOS 1.4.0:** the compiled MOEA/D step also covers
`subproblem_order="cyclic"` and the `augmented_tchebycheff` and
`inverse_weight_tchebycheff` aggregations. The DE schemes other than rand/1/bin,
the random DE base, the normalization of the objectives and the `inverted_pbi`
aggregation keep the per-operator path, whose neighbourhood update
is compiled, so both engines give the same results (see the
[MOEA/D configuration](api/algorithms/moead.md)).

Compiled SBX and polynomial mutation are enabled only after a one-time check
that compiled `pow` matches `np.power` bit for bit on the platform (some NumPy
builds use vendor SIMD power). Otherwise the Numba engine keeps the NumPy
operators. Compiled ranking, survival and archive truncation fall back to NumPy
for non-finite objective values.

**VAMOS 1.4.0:** the compiled power takes the same shortcuts as
`np.power` for a scalar exponent, which a run-time probe detects: the exponent 2
as `x * x` (NumPy 2) and, with NumPy 2.4, the exponent 0.5 as `sqrt(x)` and -1
as `1 / x`. With NumPy 2.4 the check failed on these exponents and the Numba
engine kept the NumPy operators; it now keeps its compiled variation, with the
same results.

**VAMOS 1.2.0:** under `engine="numba"`, SMS-EMOA runs each
steady-state step (one child) in two compiled calls for the child and one for
survival, instead of per-step NumPy and Python code. Parents and every
variation draw still come from the run generator in the reference order, and
the population, the cached ranks and crowding distances and the reference point
evolve bit for bit as in the NumPy reference. The step covers real encoding
with SBX, polynomial mutation and the clip repair (`repair="auto"`), random or
tournament parent selection, duplicate elimination, constraints, fixed or
adaptive reference points, external archives and live callbacks.
Two-objective contributions and constraint-violation sums are compiled only
after a one-time check against the installed reference (MooCore or the NumPy
fallback, and NumPy's summation order); three or more objectives keep the
reference contribution call. Other operators and repairs, genealogy tracking,
kernels that override the ranking or contribution hooks, a platform where
compiled `pow` differs from `np.power`, and non-finite objective values keep
the reference step. VAMOS 1.1.0 ran front insertion and contributions in Python
under every engine. **VAMOS 1.3.0:** jMetal's reference point rule
(`reference_point(rule="jmetal")`) also keeps the reference step, with the
same results under every engine.

Two compiled paths depend on whether Numba is installed rather than on the
engine: the MOEA/D neighbourhood update (disable with
`VAMOS_USE_NUMBA_MOEAD=0`) and SBX applied to a single mating pair (MOEA/D,
SMS-EMOA, steady-state NSGA-II). Both reproduce the NumPy results, so they
change speed, not trajectories. Compare engines in an environment without
Numba when you need a pure NumPy timing reference.

## Probability shorthand

- Operator probabilities accept either a numeric value or the string literal `"1/n"`.
- `"1/n"` resolves to `1.0 / n_var` in every algorithm's variation path. In VAMOS 1.1.0, AGE-MOEA and RVEA required the numeric equivalent; see below.
- Example: `NSGAIIConfig.builder().mutation("pm", prob="1/n", eta=20.0)`

**VAMOS 1.2.0:** every algorithm, AGE-MOEA and RVEA included,
resolves operator probabilities with one interpreter. It accepts a number in
[0, 1] or an expression `"k/n"`, which means `k / n_var` capped at 1; case and
spaces do not matter (`"1/N"`, `" 2 / n "`). Anything else, a number outside
[0, 1] included, raises `ValueError` when the algorithm builds its
operators. A mutation `prob_factor` sets `factor / n_var` and must be
positive. In VAMOS 1.1.0,
AGE-MOEA and RVEA failed on `"1/n"` after evaluating the initial population;
NSGA-II, IBEA and SMPSO rejected `"1/N"`; MOEA/D and the binary, integer and
permutation builders replaced an unreadable string such as `"0,5"` with
`1/n` and clipped numbers to [0, 1]; and `prob_factor` made NSGA-II fail.

**Development after 1.6.0:** the second child of the alternating-edges
crossover, `crossover("aex")`, follows the same rule as the first with the
parents swapped: it starts at the first item of the second parent and takes its
successor there first. In VAMOS 1.6.0 and earlier both children started from the
first parent, so they differed only where a random item was needed. Runs with
AEX follow a different trajectory.

**VAMOS 1.2.0:** the typed configurations check their values
whenever they are built (`builder().build()`, `from_dict()` or the
constructor) and raise `ConfigurationError`, a `ValueError`, before anything
is evaluated:

- operator probabilities (`prob`, `cr`) as above, `eta` finite and at least 0,
  `prob_factor` and `mutation_prob_factor` positive, and a tournament `size`
  that is a positive integer;
- population, archive, batch and partition sizes, `neighbor_size`,
  `replace_limit`, `k_neighbors` and `offspring_size` positive integers;
- IBEA's `kappa` finite and positive, MOEA/D's `delta` in [0, 1], RVEA's
  `alpha` at least 0 and `adapt_freq` in [0, 1], SMPSO's `inertia`, `c1` and
  `c2` at least 0 and `vmax_fraction` positive, `result_mode` either
  `non_dominated` or `population`, and a MOEA/D aggregation MOEA/D implements.

The MOEA/D builder also rejects a `neighbor_size` larger than `pop_size`.
`MOEADConfig.default()`, the CLI and the tuning space now use
`min(20, pop_size)` and `min(neighbor_size, pop_size)`, which is the
neighbourhood MOEA/D already used. `from_dict()` rejects unknown keys with a
suggestion (`pop_sise` → `pop_size`) instead of ignoring them, and restores the
operator pairs that JSON turns into lists, so
`from_dict(json.loads(cfg.to_json())) == cfg`. In VAMOS 1.1.0, SBX with
probability 1.7 or `eta=-5`, `kappa` at or below 0 (which inverts IBEA's
selection) and `delta=1.5` ran without warning, and a `result_mode` or
aggregation typo failed only after the initial population was evaluated.

**Development after 1.6.0:** a mutation without `prob`, such as
`.mutation("reset")`, and one with `prob_factor` run in every algorithm:

- On binary, integer, permutation and mixed problems, a mutation without `prob`
  uses `1/n`. For permutations it is `2/n` in the algorithms listed below, as in
  NSGA-II and IBEA, except in PAES, which always mutates. In VAMOS 1.6.0 and
  earlier, AGE-MOEA, RVEA, CCMO, C-TAEA, CMOEA-MS, PESA-II and PAES ran such a
  mutation with probability 0: it never changed a solution. To repeat one of
  those runs, set `prob=0.0`.
- On real problems, a mutation without `prob`, such as `.mutation("pm", eta=20)`,
  uses `1/n` too. In VAMOS 1.6.0 and earlier, AGE-MOEA, RVEA, CCMO, C-TAEA,
  CMOEA-MS, PESA-II, PAES, PPS and ToP used 0.1 whatever the number of variables,
  three times `1/n` with 30 of them, and the other algorithms `1/n`. Runs of those
  nine that state no probability therefore give other results now; set `prob=0.1`
  to repeat the earlier ones. Runs that state one, and those of every `default()`
  with the number of variables, which states `1/n`, do not change.
- `mutation("pm", prob_factor=2.0)` sets the probability to `2 / n_var`. In
  VAMOS 1.6.0 and earlier it did so only in NSGA-II, IBEA and SMPSO. The other
  algorithms failed when they built the operator, or, on discrete and mixed
  problems, ignored the factor.
- `prob=None` counts as a mutation without `prob` also in NSGA-II, IBEA and
  SMPSO, where it meant probability 1.

**VAMOS 1.3.0:** `mutation_prob_factor` reaches every algorithm
whose configuration has it: MOEA/D, NSGA-III, SMS-EMOA, SPEA2, AGE-MOEA and
RVEA now set the mutation probability to `factor / n_var` (at most 1), as
NSGA-II and IBEA did. In VAMOS 1.2.0 those six ran with the mutation's own
`prob`. The fields that still have no effect warn; see
[stable configuration](../project/stability-and-versioning.md#stable-configuration).

**Development after 1.6.0:** a misspelt option raises `ConfigurationError`,
with the options that exist, where VAMOS 1.6.0 ran the default without a
warning:

| Setting | What is checked now | Example that ran the default |
| --- | --- | --- |
| MOEA/D's `aggregation` | the names of the parameters of every aggregation; `theta` and `rho` finite and at least 0 | `aggregation("pbi", tetha=50)` ran `theta=5` |
| MOEA/D's `de` crossover | the options `cr`, `f`, `scheme` and `base`; `f` finite and at least 0 | `crossover("de", factor=0.9)` ran `f=0.5` |
| SMPSO's mutation | the options `prob`, `eta` and `prob_factor` | `mutation("pm", etta=5)` ran `eta=20` |
| `initializer`, in every algorithm | the name, its options and their values | `initializer("scatter", base_sise=5)` ran `base_size=20`; an unknown name ran `random` |
| `SMSEMOAConfig(reference_point=...)` | the names and values, as the builder did | `{"ofset": 0.1}` ran `offset=1.0` |

NumPy numbers count as numbers in all of them: `theta=np.int64(50)` and
`offset=np.float32(0.1)` ran the default too.

The binary, integer, permutation and mixed operators check their options as
well: `mutation("swap", probability=0.5)` ran the default probability. The
real-coded operators already rejected unknown options.

The names of the crossover, the mutation and the repair, and those of their
options, are checked when the configuration is built: by the builder, by
`from_dict()` and in an experiment file. In VAMOS 1.6.0 most of them failed only
in the run. The message lists the names that exist and suggests one, also for the
names of pymoo and jMetal, which are not aliases: `crossover("simulated_binary")`
suggests `sbx`, and `crossover("sbx", eta_c=15)` suggests `eta`.
`crossover("polynomial")` says that it is a mutation and which crossovers there are.

Capital letters make no difference in those three names: `crossover("SBX")` and
`mutation("PM")` are `crossover("sbx")` and `mutation("pm")` in every algorithm,
also in CRO-SL's `substrates`, and the configuration keeps the name in lower case.
In VAMOS 1.6.0 AGE-MOEA, CCMO, CMOEA-MS, C-TAEA, PAES, PESA-II, PPS, RVEA and ToP failed in
the run with a name in capitals, and no algorithm could use one in a study. The options of
the command line, such as `--nsgaii-crossover`, take the names in lower case.

A configuration does not know the encoding of the problem, so it accepts the
operators of every encoding, and the run rejects those of another one. NSGA-II,
IBEA, AGE-MOEA and RVEA build their operators after they evaluate the initial
population, and the other algorithms before.

The operators also check their values, where VAMOS 1.6.0 ran an impossible one
as another value or took steps without a meaning:

| Values | Domain | Examples that ran |
| --- | --- | --- |
| SBX's `prob_var`, `whole_arithmetic`'s `alpha`, the `uniform` mutation's `perturb`, and the probabilities of the mixed segments, such as `real_mutation_prob` | [0, 1] | `perturb=2` ran as 1; `real_mutation_prob=7` as 1, and `nan` as 0 |
| `alpha` and `beta` of the BLX crossovers, `laplace`'s `b`, `fuzzy`'s `d`, `de`'s `F`, `simplex`'s `epsilon`, and every `sigma`, `gamma`, `zeta`, `scale` and `perturbation` | finite, at least 0 | `blx_alpha` with `alpha=-1` |
| `levy_flight`'s `beta` | (0, 2] | `beta=5` |
| `power_law`'s `index`, `real_mutation_eta` and `int_mutation_eta` | finite, above 0 | `index=inf` mutated nothing |
| `creep`'s `step` and `int_mutation_step` | an integer of at least 1 | `step=0` mutated nothing |
| the integer polynomial mutation's `min_step`, new | an integer of at least 0 | |

A setting of a mixed segment is checked even when the segment runs another
operator. Numbers written as text, such as `alpha="0.5"`, are rejected too.

**Development after 1.6.0:** with integer variables, MOEA/D, NSGA-III, SMS-EMOA
and SPEA2 run the SBX crossover with its own `eta`. VAMOS 1.6.0 ran it with the
`eta` of the polynomial mutation when the mutation was `pm` or `polynomial`. A
run with the same `eta` in both, as in the default configurations, does not
change.

**Development after 1.6.0:** the `displacement` mutation of permutations moves any
segment, the last item included, and always to another place. In VAMOS 1.6.0 and
earlier the segment never held the last item, and it could go back to where it
was: with eight items, 19 % of the mutations changed nothing, and the last item
moved in 19 % of them against 31 % for the first. Runs with this mutation follow a
different trajectory now.

For a measured first-call/subsequent-call example, follow [Measure backend performance](../tutorials/measure-performance.md).

**Development after 1.6.0:** the `repair` field of every configuration takes the
name of the operator, as in `dataclasses.replace(config, repair="reflect")`, and
not only the pair `("reflect", {})` that the builders store. In VAMOS 1.6.0 and
earlier, IBEA, MOEA/D, NSGA-II, NSGA-III, SMS-EMOA and SPEA2 accepted the name in
the configuration and failed when the run started. The builders'
`.repair("reflect")` always worked.

**Development after 1.6.0:** only SMPSO runs without a repair, with
`repair="none"`. The command line offered `--nsgaii-repair none` to disable the
repair of NSGA-II, and that run always failed: the option no longer lists it, and
the message for `none` in a configuration says that the repair cannot be turned
off and which repairs there are.

## Comparative benchmarking

- Kernel-focused benchmarks: `python tools/benchmark_kernels.py --smoke --output artifacts/performance/kernel_smoke.json`
- VAMOS vs pymoo seeded comparisons: `python tools/benchmark_compare_pymoo.py --output artifacts/performance/pymoo_comparison.json --markdown artifacts/performance/pymoo_comparison.md`. **VAMOS 1.2.0:** install pymoo yourself first (`python -m pip install -c constraints/ci.txt pymoo` in a source checkout); no VAMOS extra installs it.

## Live visualization

The visualization surface is **Experimental**. Enable `--live-viz` to stream Pareto fronts during runs (`--live-viz-interval`, `--live-viz-max-points`). Saves a `live_pareto.png` at run end.

**Development after 1.6.0:** `--live-viz` saves the last frame as
`live_pareto.png` in the directory of each run, next to its `manifest.json`,
also without a screen (`MPLBACKEND=Agg`). VAMOS 1.6.0 and earlier saved nothing.
The last frame, here and in the `save_final_path` of `LiveParetoPlot`, is the
final population whatever the update interval. Before, an interval longer than 1
left the picture up to that many generations behind.

**VAMOS 1.2.0:** the live window plots the current population,
dominated and infeasible solutions included, and its title says so. It rescales
its axes at every update, labels them with the plotted objectives, and samples
the populations larger than `--live-viz-max-points` with a seeded generator
instead of the global `random` state. VAMOS 1.1.0 and earlier kept the axes of
the first generation, so a converging population soon moved out of view.
