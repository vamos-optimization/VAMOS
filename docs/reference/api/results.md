# Results

Inspect the result of an optimization. `X` contains decision variables and `F` contains their objective values; persistence has its own reference.

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md) defines the supported surface; import from the public facade shown below.

```python
from vamos import OptimizationResult, StudyResult
```

[Understand an optimization result](../../guide/understanding-results.md) · [Quickstart](../../guide/zero_to_hero.md) · [Save and replay a run](runs.md) · [Durable study reports](study-models.md)

Do not infer the number or source of returned solutions from population size alone. `OptimizationResult.front()` Pareto-filters the current top-level `F`; it does not switch result sources. Consult the [algorithm/result-mode contract](../algorithms.md) when choosing between a population, non-dominated results, and an external archive.

**VAMOS 1.2.0:** `front()`, `best()`, `top_k()` and `top_k_report()` rank feasible solutions first when the selected rows carry constraint values `G` (the least violated ones when none is feasible), with `feasible_only=False` for the objective-only selection. `top_k()` and `top_k_report()` default to `source="auto"`. **Development after 1.6.0:** the method `knee`, a deprecated alias of `balanced_sum`, is gone. See [Understand an optimization result](../../guide/understanding-results.md#separate-the-returned-set-from-its-non-dominated-subset).

**Development after 1.6.0:** a result with one objective has `incumbent`, the best solution of every evaluation, `trace`, when `optimize` had `trace=True`, and `optimum_gap`. See [Optimize one objective](../../guide/single-objective.md).

::: vamos.OptimizationResult
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.StudyResult
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
