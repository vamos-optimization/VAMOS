---
description: Find the configuration class of each VAMOS algorithm, with its fields, defaults and builder methods.
---

# Algorithm configuration

Choose the configuration class for the algorithm passed to `optimize`. These classes are exported through `vamos.algorithms`; their documented fields follow the [2.x stability policy](../../../project/stability-and-versioning.md).

| Algorithm identifier | Public configuration | Status in 2.x |
| --- | --- | --- |
| `nsgaii` | [`NSGAIIConfig`](nsgaii.md) | Stable |
| `nsgaiii` | [`NSGAIIIConfig`](nsgaiii.md) | Stable |
| `moead` | [`MOEADConfig`](moead.md) | Stable |
| `smsemoa` | [`SMSEMOAConfig`](smsemoa.md) | Stable |
| `spea2` | [`SPEA2Config`](spea2.md) | Stable |
| `ibea` | [`IBEAConfig`](ibea.md) | Stable |
| `smpso` | [`SMPSOConfig`](smpso.md) | Stable |
| `agemoea` | [`AGEMOEAConfig`](agemoea.md) | Stable |
| `rvea` | [`RVEAConfig`](rvea.md) | Stable |
| `ccmo` | [`CCMOConfig`](ccmo.md) | Stable |
| `ctaea` | [`CTAEAConfig`](ctaea.md) | Stable |
| `top` | [`ToPConfig`](top.md) | Stable |
| `cmoeams` | [`CMOEAMSConfig`](cmoeams.md) | Stable |
| `pps` | [`PPSConfig`](pps.md) | Stable |
| `paes` | [`PAESConfig`](paes.md) | Stable |
| `gde3` | [`GDE3Config`](gde3.md) | Stable |
| `pesa2` | [`PESA2Config`](pesa2.md) | Stable |
| `de` | [`DEConfig`](de.md) | Experimental, one objective |
| `shade` | [`SHADEConfig`](shade.md) | Experimental, one objective |
| `lshade` | [`LSHADEConfig`](lshade.md) | Experimental, one objective |
| `cmaes` | [`CMAESConfig`](cmaes.md) | Experimental, one objective |
| `pso` | [`PSOConfig`](pso.md) | Experimental, one objective |
| `ga` | [`GAConfig`](ga.md) | Experimental, one objective |
| `cro` | [`CROConfig`](cro.md) | Experimental, one objective |
| `crosl` | [`CROSLConfig`](crosl.md) | Experimental, one objective, real variables |
| `ils` | [`ILSConfig`](ils.md) | Experimental, one objective |
| `sa` | [`SAConfig`](sa.md) | Experimental, one objective |
| `vns` | [`VNSConfig`](vns.md) | Experimental, one objective |
| `tabu` | [`TabuConfig`](tabu.md) | Experimental, one objective |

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
