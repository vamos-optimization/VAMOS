---
description: Find the configuration class of each VAMOS algorithm, with its fields, defaults and builder methods.
---

# Algorithm configuration

Choose the configuration class for the algorithm passed to `optimize`. These classes are exported through `vamos.algorithms`; their documented fields follow the [1.x stability policy](../../../project/stability-and-versioning.md).

| Algorithm identifier | Public configuration |
| --- | --- |
| `nsgaii` | [`NSGAIIConfig`](nsgaii.md) |
| `nsgaiii` | [`NSGAIIIConfig`](nsgaiii.md) |
| `moead` | [`MOEADConfig`](moead.md) |
| `smsemoa` | [`SMSEMOAConfig`](smsemoa.md) |
| `spea2` | [`SPEA2Config`](spea2.md) |
| `ibea` | [`IBEAConfig`](ibea.md) |
| `smpso` | [`SMPSOConfig`](smpso.md) |
| `agemoea` | [`AGEMOEAConfig`](agemoea.md) |
| `rvea` | [`RVEAConfig`](rvea.md) |
| `ccmo` | [`CCMOConfig`](ccmo.md) (new in VAMOS 1.2.0) |
| `ctaea` | [`CTAEAConfig`](ctaea.md) (new in VAMOS 1.2.0) |
| `top` | [`ToPConfig`](top.md) (new in VAMOS 1.2.0) |
| `cmoeams` | [`CMOEAMSConfig`](cmoeams.md) (new in VAMOS 1.2.0) |
| `pps` | [`PPSConfig`](pps.md) (VAMOS 1.5.3) |
| `paes` | [`PAESConfig`](paes.md) (VAMOS 1.5.3) |
| `gde3` | [`GDE3Config`](gde3.md) (VAMOS 1.5.3) |
| `pesa2` | [`PESA2Config`](pesa2.md) (VAMOS 1.5.3) |
| `de` | [`DEConfig`](de.md) (development after 1.6.0; one objective) |
| `shade` | [`SHADEConfig`](shade.md) (development after 1.6.0; one objective) |
| `lshade` | [`LSHADEConfig`](lshade.md) (development after 1.6.0; one objective) |
| `cmaes` | [`CMAESConfig`](cmaes.md) (development after 1.6.0; one objective) |
| `pso` | [`PSOConfig`](pso.md) (development after 1.6.0; one objective) |
| `ga` | [`GAConfig`](ga.md) (development after 1.6.0; one objective) |
| `cro` | [`CROConfig`](cro.md) (development after 1.6.0; one objective) |
| `crosl` | [`CROSLConfig`](crosl.md) (development after 1.6.0; one objective, real variables) |
| `ils` | [`ILSConfig`](ils.md) (development after 1.6.0; one objective) |
| `sa` | [`SAConfig`](sa.md) (development after 1.6.0; one objective) |
| `vns` | [`VNSConfig`](vns.md) (development after 1.6.0; one objective) |
| `tabu` | [`TabuConfig`](tabu.md) (development after 1.6.0; one objective) |

## Explicit configuration

```python
from vamos import optimize
from vamos.algorithms import NSGAIIConfig
from vamos.problems import ZDT1

problem = ZDT1(n_var=30)
config = NSGAIIConfig.default(pop_size=40, n_var=problem.n_var)
result = optimize(
    problem,
    algorithm="nsgaii",
    algorithm_config=config,
    max_evaluations=400,
    seed=42,
)
```

Use a configuration that matches the selected algorithm. Read the generated signature on its page for defaults and construction methods; use `Config.builder()` rather than importing a private builder class.

[Algorithms and backends](../../algorithms.md) explains result modes, archive behavior, capabilities, and probability shorthand such as `"1/n"`. [Optimization](../optimization.md) documents how the configuration is passed to the run.
