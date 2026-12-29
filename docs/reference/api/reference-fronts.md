---
description: Read the reference front that VAMOS packages for a problem, and the file it comes from.
---

# Reference fronts

Read the reference front that VAMOS packages for a registered problem, with the file it comes from.

**Stable public API.** The [2.x compatibility policy](../../project/stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces) defines the supported surface; import from the public facade shown below. **VAMOS 1.6.0:** new.

```python
from vamos.problems import reference_front
```

[Problems: reference fronts](../problems.md#reference-fronts) · [Quality indicators](indicators.md)

`reference_front` looks a front up as a run's automatic reference does: `<name>.<n_obj>d.csv` or `<name>.csv` of the chosen source, never a file with another number of objectives, and `None` when there is none. DTLZ3 and DTLZ4 share DTLZ2's front, so their samples with 4, 6 and 8 objectives are DTLZ2's files.

```python
from vamos.problems import reference_front

front = reference_front("dtlz2", 4)
print(front.points.shape, front.source, front.file.name)
print(reference_front("zdt1", source="jmetal").file.name)
print(reference_front("dtlz5", 4))
```

::: vamos.problems.reference_front
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.problems.ReferenceFront
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.problems.REFERENCE_FRONT_SOURCES
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
