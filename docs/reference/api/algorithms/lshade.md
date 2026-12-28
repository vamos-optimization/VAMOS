# L-SHADE configuration

Configure `lshade` through `vamos.algorithms.LSHADEConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [L-SHADE](../../../algorithms/lshade.md) for the algorithm, how its population shrinks, its budget rule and its validation.

**Development after 1.6.0, experimental.** The [2.x compatibility policy](../../../project/stability-and-versioning.md#algorithms-for-one-objective) does not cover L-SHADE and `LSHADEConfig`, at least until VAMOS 2.1: a minor release may change them.

```python
from vamos.algorithms import LSHADEConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.LSHADEConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `LSHADEConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.shade._LSHADEConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
