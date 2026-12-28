---
description: 'C-TAEA: a convergence archive and a diversity archive for constrained multi-objective problems, its weight vectors (generated, or from a file such as jMetal''s W3D_100.dat), its exact budget rule and its agreement with jMetal''s port and the published results.'
---

# C-TAEA

The **two-archive evolutionary algorithm for constrained multi-objective optimization** keeps two archives of the same size, one solution per weight vector [1]. The convergence archive (CA) is driven by feasibility and convergence, and it is the result. The diversity archive (DA) ignores the constraints and keeps solutions in the subregions where the CA has few, so that the search can cross infeasible regions towards the parts of the front the CA has not reached. Each offspring has one parent from each archive or both from one, chosen from how many non-dominated solutions each archive holds.

**New in VAMOS 1.2.0.** C-TAEA follows jMetal's port (pull request [jMetal/jMetal#524](https://github.com/jMetal/jMetal/pull/524)), which follows PlatEMO's implementation where it differs from the paper, and its weight vectors, archive updates, mating proportions and tournament are checked against that port's own classes.

**Development after 1.6.0:** the [ideal point of the Tchebycheff function](#the-ideal-point) is the paper's, no longer the port's, and three more rules change so that C-TAEA [crosses infeasible barriers](#crossing-an-infeasible-barrier) such as that of C1-DTLZ3. Every run of C-TAEA gives other results than in VAMOS 1.6.0 and earlier. When the ranges of your objectives differ a lot, use the new option [`normalize=True`](#objectives-of-different-ranges).

[All algorithms](../reference/algorithms.md) · [Configuration reference](../reference/api/algorithms/ctaea.md) · [Constraints](../reference/constraints.md)

## Run an example

Use **C1-DTLZ1** with three objectives and 7 variables (one constraint), the paper's configuration (100 requested weight vectors, which give **91**, SBX with probability 1.0 and distribution index 20, polynomial mutation with probability `1/n` and distribution index 20), **300 generations of 91 evaluations**, **NumPy** and **seed 42**.

```python
import numpy as np

from vamos import make_problem_selection, optimize
from vamos.algorithms import CTAEAConfig

problem = make_problem_selection("c1dtlz1", n_var=7, n_obj=3).instantiate()
config = CTAEAConfig.default(n_var=problem.n_var)
result = optimize(
    problem,
    algorithm="ctaea",
    algorithm_config=config,
    max_evaluations=91 * 300,
    engine="numpy",
    seed=42,
)
archive = result.data["population"]
diversity = result.data["diversity_archive"]
print(result.data["evaluations"])  # 27300
print(result.data["weights"].shape)  # (91, 3)
print(archive["F"].shape)  # (91, 3)
print(bool(np.all(archive["G"] <= 0)))  # True
print(bool(np.any(diversity["G"] > 0)))  # True
```

`result.data["population"]` is the whole CA, which is the result of PlatEMO's implementation and of jMetal, and `result.X` and `result.F` hold its feasible non-dominated solutions (all 91 here). `result.data["diversity_archive"]` is the DA: part of its 91 solutions is infeasible, because it ignores the constraints. How many changes with the computer: the last bit of an operation can differ, and over 300 generations that leads to another run. The same seed gives the same results only [in the same environment](../guide/getting-started.md). `result.data["weights"]` holds the weight vectors, which a stored run keeps as its reference directions.

## How it works

**Weight vectors.** `pop_size` is the requested number of weight vectors N. They are the Das–Dennis lattice with the most divisions (at least one) that gives at most N vectors; when it has fewer divisions than objectives, an inner layer, shrunk halfway towards the centre of the simplex, adds the lattice with the most divisions that keeps the total at most N, and every component is raised to at least `1e-6`. Their number, which may be smaller than N (91 for 100 and three objectives, 100 for 100 and two), is the size of both archives and of each generation; with fewer requested vectors than objectives, it is the number of objectives. Each weight vector defines a subregion, and a solution belongs to the one whose vector has the largest cosine similarity with its objectives. The `weight_vectors` option gives the vectors instead, one per individual (see [weight vectors from a file or a lattice](#weight-vectors-from-a-file-or-a-lattice)).

**Convergence archive.** The candidates are the CA and the offspring:

- if as many as the archive size are feasible, they are the new CA;
- if more are, the fronts of their non-dominated sorting are added until the archive is full, and then one solution at a time is removed until it fits: in the most crowded subregion, among the solutions at the smallest distance from another one, the one with the largest Tchebycheff value. With [`normalize=True`](#objectives-of-different-ranges), the subregions of this step are those of the objectives normalized with the ideal and nadir points of the solutions left;
- if fewer are, all of them are kept, and the infeasible ones are sorted by non-dominated sorting on their violation and their Tchebycheff value; the fronts are added until the archive is full, and the solutions of the last front with the largest violation are left out.

**Diversity archive.** The candidates are the DA and the offspring, and the constraints play no part. In iteration `itr = 1, 2, ...`, each subregion in turn with fewer than `itr` solutions of the CA receives candidates of its own until it has `itr` counting the CA's, each time the non-dominated one with the smallest Tchebycheff value; the iterations stop when the DA is full or no candidate is left. **Development after 1.6.0:** the candidates of a subregion are compared once, not again for each one taken. The archive is the same, and 10,000 evaluations on Osyczka2 take 1.5 s instead of 21 s.

**Mating selection.** The first parent of every offspring of a generation comes from the CA when the share of non-dominated solutions of `CA + DA` that belong to the CA is larger than that of the DA, and from the DA otherwise. The second parent comes from the CA with a probability equal to the CA's part of those non-dominated solutions, and from the DA otherwise. Each parent wins a binary tournament in its archive: a feasible solution beats an infeasible one; of two feasible ones, the first wins unless the second dominates it; of two infeasible ones, a third solution drawn at random wins.

**Variation.** Each generation creates one offspring per weight vector: the first child of a two-parent crossover, mutated. The crossover receives the second parent first (see [where VAMOS departs](#where-vamos-departs-from-jmetals-port)). The `ctaea` [tuning space](../topics/tuning.md#constrained-spaces) samples the requested population size and the crossover among SBX, BLX-alpha and arithmetic, with VAMOS's real-coded mutations; `vamos tune --algorithm ctaea` tunes it. Every encoding runs with its two-parent crossovers; a crossover that needs more parents, such as `pcx` or `de`, is rejected.

```python
from vamos.algorithms import CTAEAConfig

config = CTAEAConfig.builder().pop_size(100).crossover("sbx", prob=1.0, eta=20.0).mutation("pm", prob="1/n", eta=20.0).build()
```

### The ideal point

The Tchebycheff value of a solution is its largest distance to the ideal point `z`, `|f_i − z_i|`, divided by the component of the weight vector of its subregion. **Development after 1.6.0:** `z` is the paper's, the minimum of each objective in the set of solutions that is associated with the subregions (its equation 8):

- in the truncation of the CA, the fronts added, computed once before the first solution is removed;
- in the DA, the current DA and the offspring;
- for the infeasible solutions that complete the CA, those infeasible solutions. The paper does not name that set, and this has not changed.

VAMOS 1.6.0 and earlier, as jMetal's port, took the minimum of the few solutions compared each time, often two, in the truncation and in the DA. Their values then said little about how close each one was to its weight vector. The authors' C code does a third thing: it keeps the minimum of everything evaluated in the run. Measured in jMetal on nine problems with 31 seeds, the paper's rule and the authors' give results of the same quality (Mann–Whitney with Holm's correction).

These are the medians before and after this change alone, without those of the next section, with 100 requested solutions and the default operators. Both indicators use the objectives scaled to the range of the packaged front; the hypervolume, with reference point 1.1, is a fraction of the front's:

| Problem | Evaluations | Seeds | Hypervolume, 1.6.0 | Paper's ideal point | Mann–Whitney p | IGD+, 1.6.0 | Paper's ideal point | Mann–Whitney p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DTLZ2, 3 objectives | 15,015 | 51 | 0.907 | 0.928 | 3e-18 | 2.90e-2 | 2.35e-2 | 3e-18 |
| C2-DTLZ2, 3 objectives | 15,015 | 51 | 0.917 | 0.920 | 0.01 | 2.57e-2 | 2.33e-2 | 2e-17 |
| C3-DTLZ4, 3 objectives | 68,250 | 30 | 0.959 | 0.967 | 3e-11 | 2.96e-2 | 2.43e-2 | 3e-11 |
| C1-DTLZ1, 3 objectives | 45,500 | 30 | 0.954 | 0.950 | 0.88 | 3.27e-2 | 3.03e-2 | 3e-6 |
| Srinivas | 10,000 | 51 | 0.9914 | 0.9920 | 0.003 | 3.15e-3 | 3.18e-3 | 0.73 |
| MW3 | 30,000 | 30 | 0.9883 | 0.9883 | 0.91 | 3.40e-3 | 3.20e-3 | 0.27 |
| ZDT1 | 10,000 | 200 | 0.885 | 0.875 | 2e-5 | 5.68e-2 | 6.24e-2 | 1e-5 |
| ZDT1 | 25,000 | 31 | 0.9929 | 0.9921 | 2e-7 | 3.29e-3 | 3.61e-3 | 1e-7 |
| ZDT1 | 30,000 | 51 | 0.9940 | 0.9936 | 5e-10 | 2.82e-3 | 3.01e-3 | 1e-11 |
| ZDT2 | 10,000 | 31 | 0.577 | 0.535 | 0.31 | 1.40e-1 | 1.60e-1 | 0.39 |
| ZDT2 | 25,000 | 31 | 0.9841 | 0.9829 | 0.05 | 4.24e-3 | 4.45e-3 | 0.42 |
| ZDT6 | 10,000 | 31 | 0 | 0 | 1 | 1.14 | 1.20 | 0.74 |
| ZDT6 | 25,000 | 31 | 0.618 | 0.624 | 0.83 | 1.47e-1 | 1.44e-1 | 0.91 |

The problems with three objectives improve. On two objectives without constraints, the convergence is slower: ZDT1 is behind at every budget measured, by 1 % of the hypervolume at 10,000 evaluations and by 0.1 % at 25,000. The medians of ZDT2 are also lower, by 7 % and 0.1 %, but its runs differ too much from each other for 31 seeds to confirm it. ZDT6, which has not converged at either budget, shows no difference.

### Crossing an infeasible barrier

C1-DTLZ3 has an infeasible band in front of its feasible front. The DA, which ignores the constraints, is there to cross it, but VAMOS 1.6.0 and earlier never did: in 31 runs of 91,000 evaluations with three objectives, every final CA was at the outer edge of the band. **Development after 1.6.0:** three rules of jMetal's port, which kept it there, change, and the 31 runs reach the front:

- **Subregions in the truncation of the CA:** those of the objectives as they are. The port normalizes them first with the ideal and nadir points of the solutions left. A few feasible solutions far from the front move that nadir point, and the solutions close to it then share a few subregions and are removed. The paper normalizes too (its equations 7 and 8), and with its rule C-TAEA does not cross the band either; the authors' own code does not normalize.
- **Second parent:** from the CA with a probability `nd_CA / (nd_CA + nd_DA)`, where both numbers are the non-dominated solutions of each archive in `CA + DA`, the shares that choose the first parent (the paper's Algorithm 4). The port takes the share of the CA sorted alone. Its median over the generations of a run is 1 on C1-DTLZ3, C2-DTLZ2 and MW3, so there the DA gave few second parents.
- **Equal solutions:** two solutions with the same objectives are at distance zero, so one of them is removed first in the truncation (the paper's equation 9). The port ignores that distance.

The change improves most of the problems measured, but not all of them. These are the medians of the IGD over 31 seeds, with 100 requested solutions and the default operators. "Before" has the port's three rules and the paper's ideal point. The IGD uses the objectives scaled to the range of the front, and the last column says which side Mann–Whitney's test favours at 5 %:

| Problem | Evaluations | Before | Now | `normalize=True` | Now against before |
| --- | --- | --- | --- | --- | --- |
| C1-DTLZ3, 3 objectives | 91,000 | 8.03 | 0.056 | 8.03 | better |
| DTLZ1, 3 objectives | 36,400 | 0.063 | 0.042 | 0.060 | better |
| Osyczka2 | 20,000 | 0.042 | 0.016 | 0.038 | better |
| CRE22 | 20,000 | 0.072 | 0.039 | 0.059 | better |
| DC1-DTLZ3, 3 objectives | 91,000 | 0.0278 | 0.0251 | 0.0377 | better |
| DC2-DTLZ1, 3 objectives | 45,500 | 0.0437 | 0.0413 | 0.0444 | better |
| DC2-DTLZ3, 3 objectives | 91,000 | 0.0650 | 0.0589 | 0.0666 | better |
| C1-DTLZ1, 3 objectives | 45,500 | 0.0415 | 0.0410 | 0.0416 | better |
| MW3 | 60,000 | 0.0057 | 0.0052 | 0.0056 | better |
| MW7 | 60,000 | 0.0048 | 0.0046 | 0.0052 | better |
| ZDT1 | 25,000 | 0.0045 | 0.0043 | 0.0045 | better |
| ZDT2 | 25,000 | 0.0050 | 0.0045 | 0.0046 | better |
| DTLZ2, 3 objectives | 22,750 | 0.0548 | 0.0547 | 0.0548 | no difference |
| C2-DTLZ2, 3 objectives | 22,750 | 0.0473 | 0.0477 | 0.0470 | worse, with a better hypervolume (0.933 against 0.927) |
| DC3-DTLZ3, 3 objectives | 91,000 | 0.0281 | 0.0292 | 0.0275 | worse |
| C3-DTLZ4, 3 objectives | 68,250 | 0.0467 | 0.0490 | 0.0490 | worse |

Four problems lose more than that table shows. The IGD here is on the objectives as they are, with 10 variables and 200,000 evaluations on MW11 and the LIR-CMOP problems. The p-value compares now with before, with Fisher's test for the runs and Mann–Whitney's for the medians:

| Problem | Seeds | Measure | Before | Now | p | `normalize=True` |
| --- | --- | --- | --- | --- | --- | --- |
| C3-DTLZ4 | 231 | Runs that end on one edge of the front | 1 | 8 | 0.04 | 0 |
| C3-DTLZ4 | 231 | IGD, median | 0.0933 | 0.0982 | 7e-76 | 0.0979 |
| LIR-CMOP4 | 31 | Runs without a feasible solution | 1 | 5 | 0.2 | 5 |
| LIR-CMOP4 | 31 | Feasible solutions in the final CA, median | 100 | 5 | 1e-9 | 5 |
| LIR-CMOP4 | 31 | IGD, median | 0.201 | 0.355 | 2e-3 | 0.355 |
| MW11 | 31 | IGD, median | 0.0124 | 0.0176 | 3e-11 | 0.0191 |
| LIR-CMOP11 | 31 | IGD, median | 0.031 | 0.069 | 0.07 | 0.029 |
| LIR-CMOP11 | 31 | Hypervolume, median | 0.973 | 0.944 | 5e-3 | 0.973 |

- **`normalize=True` avoids** the runs of C3-DTLZ4 that end on an edge and the loss of LIR-CMOP11, but not those of LIR-CMOP4 and MW11.
- **The losses of LIR-CMOP4 and MW11, and that of the median of C3-DTLZ4, come from the rule of the second parent.** With the port's rule for it and the other two new ones, those medians are 0.199, 0.0113 and 0.0935.
- **That rule stays** because it is the paper's, and because C1-DTLZ3 needs it: without it, 8 of the 31 runs cross the band. The authors' own code loses the same on LIR-CMOP4: 10 of its 60 runs end without a feasible solution, against 2 of 60 for jMetal's port with its former rules (all of them on jMetal's version of the problem).

### Objectives of different ranges

Without normalization, the subregions of the truncation depend on the scale of each objective. When the ranges of the objectives differ a lot, most solutions fall in a few subregions, and the CA keeps a small part of the front. `normalize=True` (**development after 1.6.0**, off by default) normalizes the objectives in that step, as VAMOS 1.6.0 did:

```python
from vamos import optimize
from vamos.algorithms import CTAEAConfig

config = CTAEAConfig.builder().pop_size(100).crossover("sbx", prob=1.0, eta=20.0).mutation("pm", prob="1/n", eta=20.0).normalize().build()
result = optimize("cre22", algorithm="ctaea", algorithm_config=config, max_evaluations=10_000, seed=1)
print(result.F.shape[1])  # 2
```

On C2-DTLZ2 with its objectives multiplied by 1, 10 and 100, the median IGD over 31 seeds is 0.237 without the option and 0.051 with it. With equal ranges it is 0.048 without the option.

The option is not better in general:

- **It does not cross the band of C1-DTLZ3** (2 of 31 runs do), so do not use it when the feasible front may lie behind an infeasible region.
- **Different ranges are not always a reason to use it.** The ranges of CRE22 and Osyczka2 differ too, and both do better without it. Compare the two on your problem, or scale the objectives in the problem itself.

## Weight vectors from a file or a lattice

**VAMOS 1.5.3.** The generated vectors make C-TAEA's population smaller than `pop_size` for most sizes with three or more objectives (91 for 100 and three objectives), so a comparison in which every algorithm runs the same population cannot give C-TAEA 100 individuals. `weight_vectors` gives the vectors instead, with the keys of MOEA/D's, NSGA-III's and RVEA's [vector options](../reference/algorithms.md#reference-and-weight-vectors): `path`, a file with one vector per line or a directory with jMetal's `W{n_obj}D_{pop_size}.dat` files, such as the ones VAMOS ships; `divisions`, the complete Das–Dennis lattice; or `divisions` and `inner_divisions`, the two-layer lattice. C-TAEA then runs one individual per vector, so there must be exactly `pop_size` of them. With jMetal's `W3D_100.dat`, 100 individuals run on three objectives:

```python
from importlib import resources

from vamos import make_problem_selection, optimize
from vamos.algorithms import CTAEAConfig

weights = str(resources.files("vamos.resources") / "weights")  # a directory of jMetal's W<m>D_<n>.dat files
problem = make_problem_selection("c1dtlz1", n_var=7, n_obj=3).instantiate()
config = (
    CTAEAConfig.builder()
    .pop_size(100)
    .crossover("sbx", prob=1.0, eta=20.0)
    .mutation("pm", prob="1/n", eta=20.0)
    .weight_vectors(path=weights)
    .build()
)
result = optimize(problem, algorithm="ctaea", algorithm_config=config, max_evaluations=100 * 5, engine="numpy", seed=42)
resolution = result.meta["run_artifact_resolved_spec"]["algorithm"]["resolution"]
print(result.data["evaluations"])  # 500
print(result.data["weights"].shape)  # (100, 3)
print(result.data["population"]["F"].shape)  # (100, 3)
print(result.data["weights"].min())  # 1e-06
print(resolution["weight_vectors"])  # {'source': 'file', 'file': 'W3D_100.dat', 'vectors': 100}
```

- **The floor.** As with the generated vectors, every component is raised to at least `1e-6`: jMetal's files have components equal to 0 (39 in 36 of the 100 rows of `W3D_100.dat`), with which the Tchebycheff values of the archive updates would divide by zero. `result.data["weights"]` holds the vectors as C-TAEA runs them, with the floor; the rows are otherwise used as the file has them, not renormalized.
- **Lattices.** A lattice is computed as C-TAEA's generated vectors are, so `divisions=12` with `pop_size=91` and three objectives runs the run of `pop_size=91` without the option, bit for bit. Layers that repeat directions raise `ConfigurationError`, as for the other algorithms.
- **Errors.** A number of vectors other than `pop_size`, a path that does not exist, a directory without `W{n_obj}D_{pop_size}.dat` and a file whose vectors no longer have the recorded `sha256` raise `ConfigurationError` when the run starts, before any evaluation.
- **Records.** As for MOEA/D, a run binds a path to the file it read and the digest of its vectors, in `algorithm.config.weight_vectors` of its resolved specification (a directory becomes its `W{n_obj}D_{pop_size}.dat`), and records the file in `algorithm.resolution.weight_vectors`; replay refuses a file whose vectors have changed, and verification needs neither. Study planning binds the file in the same way, whether `algorithm_configs["ctaea"]["weight_vectors"]` is a mapping or a path; `None`, or a mapping with neither `path` nor `divisions`, plans the task without the option. C-TAEA reads a file with two objectives too, where MOEA/D's weights are uniform.
- **Order and repeated rows.** The archives index the subregions by the rows of the file and assume no lattice, no layer and no order; the order only decides ties, which go to the first vector. A row that repeats an earlier one is a subregion that never receives a solution, because association gives the tie to the first: jMetal's `W8D_156.dat` and `W10D_275.dat` repeat the axes, so 148 and 265 of their subregions can be occupied, while both archives keep 156 and 275 solutions. **VAMOS 1.6.0:** reading a file that repeats vectors gives a `RuntimeWarning` with the counts.

Without `weight_vectors`, C-TAEA generates its vectors as before: the same vectors, the same results for the same seed and the same configuration (`to_dict()` leaves the field out), resolved specification and study task id.

## Budget

The initial population has one solution per weight vector, so `max_evaluations` must be at least that number: 91 for `pop_size=100` and three objectives, `pop_size` with `weight_vectors`. `optimize`, study planning and the `vamos` command line compute it from `pop_size` and the problem's objectives and reject a smaller budget before the run; a budget between it and `pop_size` is accepted. Each generation then costs one evaluation per weight vector. Budgets are exact: when fewer evaluations are left than weight vectors, the last generation creates the offspring of a full generation and evaluates only the first ones, in the order of the weight vectors, and both archives are updated with them. jMetal checks the budget after each generation, so it can exceed it by up to the number of weight vectors minus one. The `n_gen` criterion counts generations of one evaluation per weight vector, the initial population included: `("n_gen", 500)` is 45,500 evaluations with 91 vectors.

## Agreement with jMetal's port and the published results

The figures of this section were measured with VAMOS 1.6.0, whose [ideal point](#the-ideal-point), subregions, second parent and distance between equal solutions were those of jMetal's port. They show that the rest of the algorithm agrees with the port. The table of [the previous section](#crossing-an-infeasible-barrier) has C1-DTLZ1, C3-DTLZ4 and MW3 with the current rules.

**jMetal's integration test.** IGD+ of the whole CA against jMetal's reference fronts, with the paper's configuration and 100 requested weight vectors, over 30 seeds. jMetal's own C-TAEA (jMetal 7.10 with the pull request's classes) was run 30 times with the same configuration; the last column is the median of the pull request's calibration runs.

| Problem | Evaluations | VAMOS, median (range) | jMetal, median (range) | Mann–Whitney p | jMetal PR #524 |
| --- | --- | --- | --- | --- | --- |
| C1-DTLZ1, 3 objectives, 7 variables | 91 × 500 | 1.66e-2 (1.61e-2 to 1.97e-2) | 1.66e-2 (1.60e-2 to 2.12e-2) | 0.97 | 0.017 |
| C3-DTLZ4, 3 objectives, 12 variables | 91 × 750 | 5.60e-2 (5.39e-2 to 6.31e-2) | 5.64e-2 (5.24e-2 to 6.19e-2) | 0.89 | 0.055 |
| MW3, 15 variables | 100 × 300 | 3.84e-3 (3.17e-3 to 5.65e-3) | 3.78e-3 (3.04e-3 to 4.80e-3) | 0.30 | 0.0037 |

Every solution of every result is feasible, in VAMOS and in jMetal.

**The CMOEA-MS paper.** The paper of CMOEA-MS [2] runs PlatEMO's C-TAEA on MW and LIR-CMOP with D = 10, N = 100 and 200,000 evaluations. IGD is the mean distance from the points of the reference front to the feasible solutions of the final CA, against jMetal's reference fronts (VAMOS packages jMetal's LIR-CMOP7 front), over 31 seeds, with jMetal's C-TAEA run in the same way. Every final CA is feasible. The medians agree with jMetal's and with the pull request's within the spread of the seeds; on MW3, VAMOS's, jMetal's and the pull request's medians are 11 to 12% above the paper's mean.

| Problem | VAMOS, median (range) | jMetal, median (range) | Mann–Whitney p | jMetal PR #524, median of 5 | Paper, mean |
| --- | --- | --- | --- | --- | --- |
| MW1 | 2.02e-3 (1.86e-3 to 2.20e-3) | 2.04e-3 (1.84e-3 to 2.64e-3) | 0.64 | 2.05e-3 | 2.01e-3 |
| MW3 | 5.13e-3 (4.63e-3 to 5.82e-3) | 5.07e-3 (4.59e-3 to 5.83e-3) | 0.58 | 5.06e-3 | 4.56e-3 |
| LIR-CMOP7 | 1.74e-2 (1.48e-2 to 2.83e-2) | 1.73e-2 (1.31e-2 to 2.89e-2) | 0.54 | 1.79e-2 | 1.81e-2 |

## Where VAMOS departs from jMetal's port

- **Ideal point:** the paper's, as described [above](#the-ideal-point); the port takes that of the solutions compared each time. **Development after 1.6.0.**
- **Subregions of the truncation, second parent and equal solutions:** as described [above](#crossing-an-infeasible-barrier). `normalize=True` gives the port's subregions; the other two rules have no option. **Development after 1.6.0.**
- **Budget:** exact, as described above; jMetal can exceed it in its last generation.
- **Parent order:** jMetal's SBX gives a variable that it does not cross to the other child, so jMetal's first child takes those variables from the second parent; VAMOS's SBX, as Deb's code, leaves them with their own parent. VAMOS therefore passes the second parent first, which gives the kept child jMetal's distribution. With the first parent first, the median IGD+ on C3-DTLZ4 is 6.38e-2 (6.00e-2 to 6.89e-2) over 30 seeds, against jMetal's 5.64e-2 (Mann–Whitney p < 1e-10), while C1-DTLZ1 and MW3 do not change.
- **Random draws:** each tournament draws three solutions and uses the third only when the first two are infeasible, which gives the winner jMetal's distribution; the operators are VAMOS's SBX and polynomial mutation, and the runs are not those of jMetal for the same seed.
- **Initialization:** the initial population is created by the configured initializer (uniform random by default) from the run's generator.
- **Result:** `result.X` and `result.F` keep the feasible non-dominated solutions of the CA (with `result_mode="non_dominated"`, the default) or the whole CA (`result_mode="population"`); jMetal returns the whole CA, which is `result.data["population"]` in VAMOS.
- **Violation:** VAMOS's convention, `g <= 0` feasible and the violation the sum of the positive parts, which is the authors' and, with the sign changed, jMetal's.

VAMOS differs from the paper in three points: solutions are associated with the subregions on their raw objectives, while the paper normalizes before every association; ties go to the solution that comes first instead of at random; and a tournament between two infeasible solutions picks a third one instead of one of the two at random. The CA may hold dominated solutions, and infeasible ones while fewer feasible solutions than weight vectors have been found.

## References

[1] Li, K., Chen, R., Fu, G., and Yao, X. (2019). [Two-Archive Evolutionary Algorithm for Constrained Multiobjective Optimization](https://doi.org/10.1109/TEVC.2018.2855411). *IEEE Transactions on Evolutionary Computation*, 23(2), 303–315.

[2] Tian, Y., Zhang, Y., Su, Y., Zhang, X., Tan, K. C., and Jin, Y. (2022). Balancing Objective Optimization and Constraint Satisfaction in Constrained Evolutionary Multiobjective Optimization. *IEEE Transactions on Cybernetics*. Tables I and II.
