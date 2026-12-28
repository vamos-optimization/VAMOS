# Statistics

Compare algorithms with the functions of `vamos.statistics`: rank tests, corrections for several comparisons, the A12 effect size, average ranks with their critical difference, and attainment surfaces.

**Stable public API.** The [compatibility policy](../../project/stability-and-versioning.md#statistics) defines the supported surface; import from the public facade shown below. **Development after 1.6.0:** new.

```python
from vamos.statistics import a12, average_ranks, friedman, holm, rank_sum_test, signed_rank_test
```

[Statistical methods](../statistics.md) · [Quality indicators](indicators.md) · [Performance assessment](../../foundations/advanced/performance-assessment.md)

[Statistical methods](../statistics.md) gives the method behind each function, its conventions and its references. A test returns `(statistic, p_value)`, and `scipy` computes it.

## Two algorithms on one problem

Compare the values of an indicator in independent runs, one per seed, with the rank-sum test and A12. Here the hypervolume, where more is better:

```python
from vamos.statistics import a12, a12_magnitude, rank_sum_test

first = [0.81, 0.84, 0.79, 0.86, 0.83, 0.85, 0.80, 0.82]
second = [0.78, 0.80, 0.77, 0.81, 0.79, 0.76, 0.80, 0.75]

statistic, p_value = rank_sum_test(first, second)
effect = a12(first, second, higher_is_better=True)
print(f"p = {p_value:.4f}, A12 = {effect:.2f} ({a12_magnitude(effect)})")
```

```text
p = 0.0071, A12 = 0.91 (large)
```

With several problems or several pairs of algorithms, correct the p-values together: `holm(p_values)`, or `benjamini_hochberg(p_values)` to control the false discovery rate.

## Several algorithms over several problems

A score matrix has one row per problem and one column per algorithm, and each value summarizes the runs, such as their median. Here IGD+, where less is better:

```python
import numpy as np

from vamos.statistics import average_ranks, friedman, nemenyi_critical_difference

scores = np.array(
    [
        [0.010, 0.014, 0.021],
        [0.032, 0.030, 0.045],
        [0.007, 0.011, 0.019],
        [0.051, 0.062, 0.060],
        [0.015, 0.018, 0.027],
        [0.022, 0.029, 0.034],
    ]
)
statistic, p_value = friedman(scores)
ranks = average_ranks(scores, higher_is_better=False)
print(f"Friedman p = {p_value:.4f}")
print("Average ranks:", ranks.round(2), "critical difference:", round(nemenyi_critical_difference(3, 6), 2))
```

```text
Friedman p = 0.0155
Average ranks: [1.17 2.   2.83] critical difference: 1.35
```

Two algorithms differ when their average ranks are at least the critical difference apart. For chosen pairs, use `signed_rank_test` on two columns and correct the p-values with `holm`.

::: vamos.statistics.rank_sum_test
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.signed_rank_test
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.friedman
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.average_ranks
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.nemenyi_critical_difference
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.holm
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.benjamini_hochberg
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.adjust_p_values
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.a12
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.a12_magnitude
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.statistics.attainment_surface_2d
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
