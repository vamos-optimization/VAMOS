# C-TAEA configuration

Configure `ctaea` through `vamos.algorithms.CTAEAConfig`. This page is the parameter reference, not a tutorial about the algorithm; see [C-TAEA](../../../algorithms/ctaea.md) for the algorithm, its weight vectors and its budget rule.

**Stable public API since VAMOS 2.0**, new in VAMOS 1.2.0. The [2.x compatibility policy](../../../project/stability-and-versioning.md) defines the supported surface; import from the public facade shown below.

**VAMOS 1.5.3:** `weight_vectors` (field and builder method) gives the weight vectors, one per individual, from a file, a directory of jMetal's `W{n_obj}D_{pop_size}.dat` or a lattice; see [weight vectors from a file or a lattice](../../../algorithms/ctaea.md#weight-vectors-from-a-file-or-a-lattice).

**Development after 1.6.0:** `normalize` (field and builder method, off by default) normalizes the objectives in the truncation of the convergence archive, for [objectives of different ranges](../../../algorithms/ctaea.md#objectives-of-different-ranges).

```python
from vamos.algorithms import CTAEAConfig
```

[Configuration overview](index.md) · [Algorithm contracts](../../algorithms.md) · [Optimization](../optimization.md)

::: vamos.algorithms.CTAEAConfig
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## Builder methods

Use `CTAEAConfig.builder()` to obtain the fluent builder; do not import the private builder class directly. The methods below are generated from that returned object, so their signatures are not maintained as a second manual parameter table.

::: vamos.engine.algorithm.config.ctaea._CTAEAConfigBuilder
    options:
      heading_level: 2
      show_root_heading: false
      show_root_full_path: false
      show_source: false
