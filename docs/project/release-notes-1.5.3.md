# VAMOS 1.5.3 release notes

Released 2026-11-30.

VAMOS 1.5.3 is a patch release of [VAMOS 1.5.2](release-notes-1.5.2.md). It
adds four algorithms (PPS, PAES, GDE3 and PESA-II), nine constraint-handling
techniques, C-TAEA's explicit weight vectors, Riesz s-energy reference and
weight vectors for populations that no lattice fits, the 102 problems of the
human-powered aircraft (HPA) benchmark, and the Foundations lessons on tuning,
benchmarks and operators; MODAct problems evaluate 3–4 times faster. These
are additions, which the
[semantic-versioning policy](stability-and-versioning.md#semantic-versioning-policy)
leaves to minor releases (patch releases fix defects); the maintainers chose
1.5.3 for them. No default changes. Seeded tuning runs of the constrained
spaces of NSGA-II, NSGA-III, SMS-EMOA and AGE-MOEA draw different trials, as
those spaces now offer the new techniques; see
[which results change](#which-results-change). The stable 1.x API, the
omitted-engine NumPy default, and the 1.0.0 run and study schemas remain the
compatibility baseline.

## Four algorithms

Each algorithm is ported from its papers, has its own page with an example
whose output a test checks, and runs with every backend; the new
configuration classes are not yet covered by the 1.0 compatibility baseline.

- **PPS** (`algorithm="pps"`, `PPSConfig`), the push and pull search in MOEA/D
  for constrained problems of Fan et al. (2019). Its default is the paper's
  configuration, its result is the non-dominated part of the paper's feasible
  output set, and `result.data` holds the set, the stage, the switch
  generation and the epsilon level. Its IGD on LIR-CMOP1–14 is compared with
  the paper's Table 1, and its tuning space is `pps`.
- **PAES** (`algorithm="paes"`, `PAESConfig`), the Pareto Archived Evolution
  Strategy of Knowles and Corne (1999, 2000), for every encoding: a (1+1)
  evolution strategy whose archive of non-dominated solutions, with an
  adaptive grid, is the result. With `engine="numba"` its default mutation,
  comparisons and grid compile, about three times faster, with the same runs.
- **GDE3** (`algorithm="gde3"`, `GDE3Config`), the third version of
  Generalized Differential Evolution of Kukkonen and Lampinen (2005), for real
  variables: DE/rand/1/bin, constraint-domination and a crowding-distance
  pruning of the population that grows. Its defaults, CR = F = 0.5, are
  jMetal's runner's.
- **PESA-II** (`algorithm="pesa2"`, `PESA2Config`), region-based selection in
  PESA (Corne et al., 2000 and 2001), for every encoding: its units of
  selection are the occupied hyperboxes of an adaptive grid over an archive of
  non-dominated solutions, with the papers' archive of 100, internal
  population of 10, 32 × 32 grid and crossover rate 0.7. With
  `engine="numba"` its archive comparisons and grid compile, with the same
  runs.

PAES, GDE3 and PESA-II are compared with jMetal's and Platypus's
implementations in their pages. Their tuning spaces (`paes`, `gde3`, `pesa2`
and, for PAES and PESA-II, one per discrete encoding) are offered in
`vamos tune` and Studio. `VariationPipeline(cross_method=None)` builds a
pipeline that only mutates, and the optional `KernelBackend.paes_kernels()`
and `KernelBackend.pesa2_kernels()` hooks give a backend its compiled kernels.

## Constraint-handling techniques

`constraint_handling` takes nine more techniques, none of which jMetal or
Evolver has; see
[choose a constraint-handling technique](../reference/constraints.md#choose-a-constraint-handling-technique).

- **Penalties and the violation as an objective**, for NSGA-II, NSGA-III,
  SMS-EMOA and AGE-MOEA: `static_penalty`, `dynamic_penalty` (Joines and
  Houck's non-stationary penalty, with the paper's P(2, 2) by default),
  `violation_objective` (the overall violation as one more objective, with Dam
  and Truong's norms, ratio objective and, for NSGA-II, feasible-first
  survival) and `shift_penalty` (Ma and Wang's ShiP).
- **Rankings for NSGA-II**: `two_rankings` (Ma, Wang and Song's ToR),
  `infeasibility_driven` (Ray et al.'s IDEA), `adaptive_tradeoff` (Wang et
  al.'s ATM, in Li et al.'s version for several objectives),
  `multiple_constraint_ranking` (Garcia et al.'s MCR) and `ensemble`
  (Vodopija, Oyama and Filipič's weighted ensemble of NDS, CDP, MCR and a
  dynamic penalty).

A technique may order the population totally, in which case NSGA-II skips the
crowding distance with bit-identical results. The algorithms that do not take
a technique reject it, and `to_evolver` refuses them all. `cdp` stays the
default.

## Reference and weight vectors

- **Riesz s-energy vectors.** `method="riesz_energy"` with a `seed` generates
  the Riesz s-energy set of Blank et al. (2021), one vector per individual, in
  MOEA/D's and PPS's `weight_vectors`, NSGA-III's `reference_directions` and
  RVEA's `reference_vectors`, for two or more objectives and any population
  from the number of objectives to 5000 individuals: 100 individuals with
  three objectives, for example, which no Das-Dennis lattice gives. Runs record
  the method, the seed and the digest of the vectors in
  `algorithm.resolution`, and study planning rejects a problem or population
  that the method cannot place.
- **C-TAEA's weight vectors.** `weight_vectors` (`path=`, `divisions=`,
  `inner_divisions=`) gives C-TAEA its weight vectors from a file, a directory
  of jMetal's `W{n_obj}D_{pop_size}.dat` files or a lattice, one per
  individual, so C-TAEA runs exactly `pop_size` individuals (100 with
  `W3D_100.dat` and three objectives instead of 91). A file is bound to its
  digest and recorded in `algorithm.resolution.weight_vectors`.

See [reference and weight vectors](../reference/algorithms.md#reference-and-weight-vectors).

## HPA problems

The multi-objective problems of Namura's human-powered aircraft benchmark (EMO
2025), ported from the authors' reference code (BSD-3-Clause-Clear): 102 keys,
`hpa201_0` to `hpa941_2`, the 17 problem types of the paper's Table 2,
constrained and penalized, at difficulty levels 0, 1 and 2, with four wing
segments. The authors' approximated fronts of the 51 penalized problems are
packaged under `LICENSE-hpa.txt`. With Numba installed (the `compute` extra),
the analysis runs in compiled kernels with bit-identical values, about 1.2 ms
per evaluation at levels 0 and 1. See
[HPA: human-powered aircraft design](../reference/problems.md#hpa-human-powered-aircraft-design)
in the problems catalog, which now lists 405 registered problems.

## Faster MODAct problems

With modact 1.0.1 and trimesh 5.2.2, the MODAct problems evaluate 3–4 times
faster: VAMOS gives modact exact stand-ins for trimesh's cylinders, union and
hull, so `F` and `G` are the same bit for bit, and writes Qhull's messages to
`os.devnull` instead of a temporary file per design.
`MODActProblem(name, geometry="modact")` keeps trimesh's objects.

## Foundations

The learning path groups its Intermediate level by algorithm family, gives
variation operators their own section, and adds lessons on genetic algorithms,
benchmark problems, reference directions, visualizing many objectives,
constraint-handling techniques and tuning (racing, model-based tuning and
meta-optimization). Every algorithm lesson has an interactive figure that
steps through one generation, which a test compares with VAMOS, and the code
of every lesson uses the public interface instead of quoting VAMOS's
implementation.

## Which results change

- **Tuning.** The constrained tuning spaces of NSGA-II, NSGA-III, SMS-EMOA and
  AGE-MOEA offer the new techniques and their parameters, so a seeded tuning
  run of these spaces draws different trials than with VAMOS 1.5.2, and a
  persistent Optuna study of them starts anew. `cdp` stays the default.
- **Everything else is unchanged.** No default configuration changes, and the
  new options leave runs without them as they were: C-TAEA without
  `weight_vectors`, and every algorithm without `method="riesz_energy"`, run
  the vectors, results, resolved specs and study task ids of VAMOS 1.5.2.
  MODAct problems evaluate the same values bit for bit. Every problem key and
  reference front that resolved with VAMOS 1.5.2 resolves to the same problem
  or file.

## Dependencies

The core and optional dependencies do not change. The HPA problems need only
NumPy, and use Numba when the `compute` extra installs it.

## Known limitations

See [known limitations](known-limitations.md).
