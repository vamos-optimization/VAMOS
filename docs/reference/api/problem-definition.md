# Problem definition

Wrap an objective function with `make_problem`, or implement the `Problem` interface. The guide explains scalar and vectorized evaluation, bounds, encodings, and constraints.

**Stable public API.** The [2.x compatibility policy](../../project/stability-and-versioning.md) defines the supported surface; import from the public facade shown below.

```python
from vamos import Problem, make_problem
```

[Solve your own problem](../../guide/custom-problem.md) · [Built-in problem catalogue](../problems.md) · [Problem discovery](discovery.md)

**VAMOS 1.2.0:** `make_problem` accepts any integral type for
`n_var`, `n_obj`, and `n_constraints`, such as `numpy.int64`, and rejects NaN or
infinite bounds with `BoundsError` and a negative or non-integer
`n_constraints` with `ProblemDimensionError`. VAMOS 1.1.0 rejected NumPy
integers and accepted those bounds and counts. Its *Raises* section below names
the errors it raises; the [exception policy](../../project/stability-and-versioning.md#exceptions)
describes their hierarchy. An unknown name passed to `make_problem_selection`
raises `InvalidProblemError`, which is also the `KeyError` of VAMOS 1.1.0.

::: vamos.make_problem
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.Problem
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Travelling salesman problem of one objective

**Development after 1.6.0:** the length of the closed tour, for the cities of a TSPLIB instance or your own. See [Tours of one objective](../problems.md#tours-of-one-objective).

::: vamos.problems.TourLengthProblem
    options:
      heading_level: 3
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Quadratic assignment problem

**Development after 1.6.0:** the cost of placing units in locations, for the instances of Taillard (1991) or your own matrices. See [Quadratic assignment](../problems.md#quadratic-assignment).

::: vamos.problems.QuadraticAssignmentProblem
    options:
      heading_level: 3
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Known optimum

**Development after 1.6.0:** a problem with one objective can give its optimal or best known value, with its source, in `known_optimum`; `result.optimum_gap` is the distance to it. See [Optimize one objective](../../guide/single-objective.md).

::: vamos.problems.KnownOptimum
    options:
      heading_level: 3
      show_root_heading: true
      show_root_full_path: false
      show_source: false
