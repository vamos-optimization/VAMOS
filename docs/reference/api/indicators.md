# Quality indicators

Measure a front with the quality indicators of `vamos.indicators`: by name with `get_indicator`, or with their classes.

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces) defines the supported surface; import from the public facade shown below. **Development after 1.5.3:** new.

```python
from vamos.indicators import available_indicators, get_indicator, HVIndicator, IGDPlusIndicator
```

[Analysis and visualization](../../topics/analysis.md) · [Reference fronts](reference-fronts.md)

Every indicator computes with MooCore, which the `compute` extra installs; without it, `compute` raises `ImportError` and `has_moocore()` is false. Fronts are `(n_points, n_obj)` arrays of finite values, every objective minimized unless `maximise` says otherwise. The indicators of `REFERENCE_POINT_INDICATORS` (the hypervolume family) take an explicit `reference_point`, and those of `REFERENCE_FRONT_INDICATORS` a `reference_front`, such as the points of [`reference_front`](reference-fronts.md). The experimental `vamos.ux.api` exports `HVIndicator`, `HVApproxIndicator`, `HV_APPROX_METHODS` and `IndicatorResult` too: they are the same objects.

```python
import numpy as np

from vamos.indicators import available_indicators, get_indicator

front = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]])
print(available_indicators())
print(get_indicator("hv", reference_point=[1.1, 1.1]).compute(front).value)
print(get_indicator("igd+", reference_front=[[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]).compute(front).value)
```

::: vamos.indicators.get_indicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.available_indicators
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.canonical_indicator_name
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.REFERENCE_POINT_INDICATORS
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.REFERENCE_FRONT_INDICATORS
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.has_moocore
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.QualityIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.IndicatorResult
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.HVIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.HVApproxIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.HV_APPROX_METHODS
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.HVContributionsIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.WHVRectIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.IGDIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.IGDPlusIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.EpsilonAdditiveIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.EpsilonMultiplicativeIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.indicators.AvgHausdorffIndicator
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
