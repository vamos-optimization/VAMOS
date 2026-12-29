# CRO-SL configuration

Configure `crosl` through `vamos.algorithms.CROSLConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [CRO-SL](../../../algorithms/crosl.md) for the algorithm, its substrates, its local search, its restart and how it compares with CRO, DE and L-SHADE.

**Development after 1.6.0.** The [1.0 compatibility baseline](../../../project/stability-and-versioning.md) does not cover CRO-SL and `CROSLConfig`.

```python
from vamos.algorithms import CROSLConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.CROSLConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `CROSLConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.crosl._CROSLConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
