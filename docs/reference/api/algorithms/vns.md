# VNS configuration

Configure `vns` through `vamos.algorithms.VNSConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [VNS](../../../algorithms/vns.md) for the algorithm, its shaking, its agreement with the published results and its distance to known optima.

**Development after 1.6.0, experimental.** The [2.x compatibility policy](../../../project/stability-and-versioning.md#algorithms-for-one-objective) does not cover VNS and `VNSConfig`, at least until VAMOS 2.1: a minor release may change them.

```python
from vamos.algorithms import VNSConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.VNSConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `VNSConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.vns._VNSConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
