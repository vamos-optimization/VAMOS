# Parameter-space grammars

Read the parameter spaces of the algorithms, build and check their configurations, and turn a configuration into the algorithm's configuration class.

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces) defines the supported surface; import from the public facade shown below. **Development after 1.5.3:** new.

```python
from vamos.algorithms import config_from_values
from vamos.parameter_spaces import builtin_parameter_space, default_configuration
```

[Hyperparameter tuning](../../topics/tuning.md) · [Algorithm configuration](algorithms/index.md) · [Tuning parameter spaces (experimental)](experimental/parameter-spaces.md)

A space is a tree of an algorithm's parameters, the `vamos.parameter-space` 1.0.0 schema: a categorical parameter activates the parameters of the value it takes, and every parameter has a default. A configuration holds exactly the active parameters, each inside its domain, and is saved as a `vamos.parameter-configuration` 1.0.0 document. The model and the two schemas are stable; the built-in spaces' contents are not. A release may add spaces or change their parameters, ranges and defaults, and each space's SHA-256, in its `identity`, identifies its content.

```python
from vamos import optimize
from vamos.algorithms import config_from_values
from vamos.parameter_spaces import builtin_parameter_space, default_configuration

space = builtin_parameter_space("nsgaii")
values = default_configuration(space).to_values()
values["sbx_distribution_index"] = 15.0
config = config_from_values(space, values, n_obj=2, pop_size=40)
result = optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=2000, seed=1)
print(space.identity.sha256[:12], config.to_dict()["crossover"])
```

::: vamos.algorithms.config_from_values
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.builtin_parameter_space_names
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.builtin_parameter_space
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.load_parameter_space
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.ParameterSpace
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.Parameter
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.SpaceIdentity
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.ParameterConfiguration
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.configuration
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.default_configuration
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.configuration_from_command_line
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.configuration_from_document
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.parameter_spaces.ParameterSpaceError
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
