# PSO configuration

Configure `pso` through `vamos.algorithms.PSOConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [PSO](../../../algorithms/pso.md) for the algorithm, its topologies, how it treats the bounds and its agreement with the published results.

**Development after 1.6.0, experimental.** The [2.x compatibility policy](../../../project/stability-and-versioning.md#algorithms-for-one-objective) does not cover PSO and `PSOConfig`, at least until VAMOS 2.1: a minor release may change them.

```python
from vamos.algorithms import PSOConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.PSOConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `PSOConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.pso._PSOConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
