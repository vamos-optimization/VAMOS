# ILS configuration

Configure `ils` through `vamos.algorithms.ILSConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [ILS](../../../algorithms/ils.md) for the algorithm, its moves, how it counts evaluations and its results.

**Development after 1.6.0, experimental.** The [2.x compatibility policy](../../../project/stability-and-versioning.md#algorithms-for-one-objective) does not cover ILS and `ILSConfig`, at least until VAMOS 2.1: a minor release may change them.

```python
from vamos.algorithms import ILSConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.ILSConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `ILSConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.ils._ILSConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
