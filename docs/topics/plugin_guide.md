# Plugin Guide

!!! warning "Experimental plugin interfaces"
    Plugin discovery and custom-component registration are Experimental.
    Deep registry imports are Internal contributor interfaces. Use the Stable
    `make_problem` route when you only need to define an objective function. See
    [Stability and versioning](../project/stability-and-versioning.md).

Use [Extending VAMOS](extending.md) as the source of truth.

This page only says how a program registers its own components, without changing VAMOS.

## Canonical paths

- Custom algorithms: register through `get_algorithms_registry().register(...)` for in-process extensions, or expose a `vamos.algorithms` entry point from an installed package.
- Custom operators: register through `get_operator_registry().register(...)` in `src/vamos/engine/operators/impl/registry.py`. Register an operator before you build a configuration that names it. **Development after 1.6.0:** a configuration refuses an operator that is not registered when it is built; in VAMOS 1.x only the run did. See [A crossover or a mutation of your own](#a-crossover-or-a-mutation-of-your-own).
- Custom problems: implement `ProblemProtocol` or use `make_problem(...)`, then register the family/spec if the problem should be discoverable by name.

## A crossover or a mutation of your own

**Development after 1.6.0:** an algorithm runs a crossover or a mutation that you register. VAMOS 1.x accepted the name in
the configuration and refused it in the run; only a repair of your own, or an operator that replaced a real-coded one, ran.

```python
import numpy as np

from vamos import optimize
from vamos.algorithms import NSGAIIConfig
from vamos.engine.operators.impl.registry import get_operator_registry


class AverageCrossover:
    """Each child is between its parents, nearer to one of them."""

    def __init__(self, prob=0.9, weight=0.25):
        self.prob, self.weight = prob, weight

    def __call__(self, parents, rng):
        # parents has shape (pairs, 2, variables), and so do the children.
        near, far = parents, parents[:, ::-1]
        children = (1 - self.weight) * near + self.weight * far
        crossed = rng.random(len(parents)) < self.prob
        return np.where(crossed[:, None, None], children, parents)


get_operator_registry().register("average", AverageCrossover, encodings="real")

config = (
    NSGAIIConfig.builder()
    .pop_size(40)
    .crossover("average", prob=1.0, weight=0.1)
    .mutation("pm")
    .selection("tournament")
    .build()
)
result = optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=400, seed=1)
```

- **What you register:** a class, or a function that returns the operator. Its constructor receives the options of the configuration. It can also have the parameters `lower` and `upper`, the bounds of the variables.
- **Its probability:** the option `prob` arrives in the parameter `prob`, or in `prob_crossover` or `prob_mutation`. Without it in the configuration, it is 0.9 for a crossover and `1/n` for a mutation, as for the operators of VAMOS. For permutations, some algorithms use `2/n`.
- **Its call:** a crossover receives the parents in pairs, with shape `(pairs, 2, variables)`, and returns as many children. A mutation receives the solutions, with shape `(solutions, variables)`. Both can change what they receive and return nothing. Use only the generator that they receive. An operator that replaces one of VAMOS with other groups of parents, such as `pcx`, receives and returns the groups of that one.
- **Its results:** VAMOS checks their shape and type. With real variables it then applies the repair. With the other encodings nothing repairs them, so the operator has to return valid solutions.
- **Its encodings:** `encodings` says which ones it is for: `"real"`, `"binary"`, `"integer"`, `"permutation"`, `"mixed"` or several of them. Without it, the operator is for any encoding.
- **Its name:** upper and lower case are the same. A name of VAMOS needs `override=True`, and the new operator then runs in place of that one, in the encodings that you give. Without them, `sbx`, `uniform` and the other real-coded names are replaced only for real variables. Each name is replaced on its own: `pm` and `polynomial` are two names of the same mutation, so replace both.
- **Where it does not run:** SMPSO always uses the polynomial mutation of VAMOS, and ToP and the `de` crossover of MOEA/D use its differential evolution. PPS only takes the crossover `de`, and CRO-SL only the names of its substrates; both run an operator that replaces one of those.

Only your program has the operator. A saved run records its name, and you can open and verify it anywhere, but
`reproduce()` and studies refuse it: exact replay builds only the operators of VAMOS. To repeat the run, register the
operator and call `optimize()` with the same problem, configuration and seed.

A program that replaces an operator of VAMOS cannot replay a run, or continue a study, that used the original one. The
error names the operator: register yours with another name, or use a program that does not replace it.

## Working rule

If this page and [Extending VAMOS](extending.md) ever disagree, follow [Extending VAMOS](extending.md) and update this page to point back there.
