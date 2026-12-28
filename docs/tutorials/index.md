---
description: 'Choose a VAMOS learning path: first results, constrained problems, comparative studies, algorithms, representations, and advanced experiments.'
search:
  boost: 3
---

# Tutorials

Learn a workflow from its first run to an interpretable result. Start with the
route that matches your question; each link below leads to an existing worked
example. For a single operation, use the [How-to Guides](../guide/index.md).
For the concepts behind the lessons, such as Pareto dominance, quality
indicators and how NSGA-II works, follow the [Foundations](../foundations/index.md) path.

## Choose a learning path

Use the search field for a topic such as **constraints**, an algorithm such as
**MOEA/D**, or a public API name such as **StudySpec**. On a narrow screen,
the magnifying-glass button opens search and the menu button opens the sections.
Each numbered lesson provides its Python download, setup, and previous/next
steps. Wide tables scroll horizontally; focus a table to scroll with arrow keys.

Start with the three fundamental lessons. Each has complete downloadable code,
actual output and a figure, an interpretation, and one guided change. They
are verified against the published **VAMOS 1.5.3** wheel; use the
[shared setup](setup.md) for their exact dependency recipe.

| Lesson | Outcome |
| --- | --- |
| [T01. Your first meaningful result](t01-first-result.md) | Run ZDT1 and distinguish the population from its non-dominated subset. |
| [T02. Solve your own constrained problem](t02-constrained-problem.md) | Validate the evaluator, check feasibility, and preserve row alignment. |
| [T03. From a Pareto set to a decision](t03-pareto-decision.md) | State scales and preferences, select a feasible alternative, and recover its decisions. |

Continue with a complete experiment. The [study setup](study-setup.md) provides
three standalone scripts, a small functional run, and a larger recorded example.
The [recorded report](recorded-study-report.md) exposes every measured row.

| Lesson | Outcome |
| --- | --- |
| [T06. Run a fair comparative study](t06-fair-study.md) | Fix the matrix, seeds, budget and incident policy before execution. |
| [T07. Measure quality and progress with budget](t07-quality-and-budget.md) | Measure saved fronts using fixed references and compare fresh runs at increasing budgets. |
| [T08. Turn study results into a report](t08-study-report.md) | Rebuild tables and figures from retained observations and qualify the conclusions. |

| Your goal | Follow this route | What you will understand |
| --- | --- | --- |
| Try VAMOS | [Set up](setup.md) → [T01](t01-first-result.md) → [Result reference guide](../guide/understanding-results.md) | How to run a built-in problem, relate decisions to objectives, and distinguish a population from its non-dominated subset. |
| Solve your own problem | [T02](t02-constrained-problem.md) → [T03](t03-pareto-decision.md) → [Full modeling guide](../guide/custom-problem.md) | How to express bounds and requirements, check feasibility, and select a candidate using explicit preferences. |
| Run a reproducible study | [T06: plan and run](t06-fair-study.md) → [T07: measure](t07-quality-and-budget.md) → [T08: report](t08-study-report.md) | How to make the design explicit and trace each table, figure and conclusion to preserved evidence. |

New to the Python workflow? The [Minimal Python Track](../guide/minimal-python.md)
provides a command-line entry point. Prefer executable files? The
[Examples gallery](../examples.md#three-executable-journeys) has a small script
for each of the three routes, with setup and source links.

## Learn an algorithm

After a first run, choose a guide by the mechanism you want to understand.
Each guide includes runnable code, an actual result, and its limits.

| Guide | Focus | Before you start |
| --- | --- | --- |
| [NSGA-II](../algorithms/nsgaii.md) | Non-dominated sorting, diversity, and explicit configuration on ZDT1. | Read a two-objective result. |
| [MOEA/D](../algorithms/moead.md) | Decomposition and the role of weight vectors and neighborhoods on ZDT1. | Understand objective trade-offs and evaluation budgets. |
| [NSGA-III](../algorithms/nsgaiii.md) | Reference directions and population size on three-objective DTLZ2. | Understand a Pareto front and why more objectives change the problem. |

- [SMS-EMOA](../algorithms/smsemoa.md): explicit configuration, recorded results and mechanism-specific limits.
- [SPEA2](../algorithms/spea2.md): explicit configuration, recorded results and mechanism-specific limits.
- [IBEA](../algorithms/ibea.md): explicit configuration, recorded results and mechanism-specific limits.
- [SMPSO](../algorithms/smpso.md): explicit configuration, recorded results and mechanism-specific limits.
- [AGE-MOEA](../algorithms/agemoea.md): explicit configuration, recorded results and mechanism-specific limits.
- [RVEA](../algorithms/rvea.md): explicit configuration, recorded results and mechanism-specific limits.
- [CCMO](../algorithms/ccmo.md): two cooperating populations for constrained problems, its variations and its agreement with the published results.
- [C-TAEA](../algorithms/ctaea.md): a convergence and a diversity archive for constrained problems, its weight vectors and its agreement with jMetal's port and the published results.
- [ToP](../algorithms/top.md): two phases for constrained problems, the switch between them and its agreement with jMetal's port and the published results.
- [CMOEA-MS](../algorithms/cmoeams.md): a fitness with two stages for constrained problems, its variations and its agreement with jMetal's port and the published results.
- [PPS](../algorithms/pps.md): a push stage that ignores the constraints and a pull stage that restores them, in MOEA/D, and its agreement with the published results.
- [PAES](../algorithms/paes.md): a (1+1) evolution strategy with an archive of non-dominated solutions and an adaptive grid, and its agreement with jMetal's and Platypus's PAES.
- [GDE3](../algorithms/gde3.md): differential evolution with constraint-domination, a population that grows and is pruned back, and its agreement with jMetal's and Platypus's GDE3.
- [PESA-II](../algorithms/pesa2.md): region-based selection, whose units are the occupied hyperboxes of an adaptive grid over the archive, in PESA, and its agreement with jMetal's and Platypus's PESA-II.
- [DE](../algorithms/de.md): differential evolution for one objective of real variables, its strategies and its agreement with the published results.
- [SHADE](../algorithms/shade.md): adaptive differential evolution for one objective, its memory of successful parameters, its archive and its agreement with the published results.
- [L-SHADE](../algorithms/lshade.md): SHADE with a population that shrinks with the budget, its parameters and its agreement with the results of the CEC 2014 competition.
- [CMA-ES](../algorithms/cmaes.md): a normal distribution that learns the shape of the objective, with restarts, for one objective of real variables, and its agreement with the results of Auger and Hansen (2005).
- [PSO](../algorithms/pso.md): the standard particle swarm for one objective of real variables, its topologies and its agreement with the results of Bratton and Kennedy (2007).
- [GA](../algorithms/ga.md): a genetic algorithm for one objective and every encoding, its replacements and its agreement with the results of Deb (2000).
- [CRO](../algorithms/cro.md): coral reefs optimization for one objective and every encoding, whose solutions fight for the squares of a reef, compared with GA and DE.
- [CRO-SL](../algorithms/crosl.md): coral reefs optimization with several operators at once and a local search, for one objective of real variables, compared with CRO, DE and L-SHADE.
- [ILS](../algorithms/ils.md): iterated local search for one objective over permutations and binary variables, how it counts evaluations, and its distance to the optima of TSPLIB.
- [SA](../algorithms/sa.md): simulated annealing for one objective over the same variables, how to fit its schedule to a budget, and its agreement with the numbers of Johnson et al. (1989).
- [VNS](../algorithms/vns.md): variable neighbourhood search for one objective, which changes a local optimum more and more until it improves, and its agreement with the results of Hansen and Mladenović (2001).
- [Tabu search](../algorithms/tabu.md): the best move that a short-term memory allows, for one objective, and its agreement with the results of Taillard (1991) on the quadratic assignment problem.

Use the [algorithm capability matrix](../reference/algorithms.md) to check
encoding, constraint, archive, and backend support before choosing a family.
The [configuration reference](../reference/api/algorithms/index.md) gives the
exact fields for all built-in algorithms.

## Continue with a specific task

- [Save, load, verify, or replay](../guide/run-artifacts.md) an individual run.
- [Resume or retry](../guide/studies.md#resume-and-retry) a durable study.
- [Plot and analyze results](../topics/analysis.md) with the **Experimental** analysis helpers.
- [Tune a configuration](../topics/tuning.md) through the **Experimental** tuning workflow.
- Browse the [Examples gallery](../examples.md) for notebooks by learning level.

The small study demonstrates the workflow; it does not establish an algorithm
ranking. Preserve that distinction when moving from a tutorial to your own
experiment. Check the [stability policy](../project/stability-and-versioning.md)
and the dependencies stated by each destination before using optional features.

## Representations, applications and advanced experiments

The [coverage setup](coverage-setup.md) supplies the common verified environment and evidence.

| Goal | Worked lesson |
| --- | --- |
| Preserve binary, integer, permutation or mixed decisions | [Decision representations](encodings.md) |
| Select a feasible mixed design | [Engineering design](engineering-design.md) |
| Trade prediction error against selected features | [Feature selection](feature-selection.md) |
| Search model settings under a complexity proxy | [Model hyperparameters](model-hyperparameters.md) |
| Separate algorithm-training and validation seeds | [Experimental tuning](tuning-experiment.md) |
| Remove one search component under a fixed design | [Controlled ablation](controlled-ablation.md) |
| Measure initialization and subsequent execution | [Backend performance](measure-performance.md) |
