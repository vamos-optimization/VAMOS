# Archive subsets and vector files

Preview the subset of an external archive that a run reports, and read the weight and reference vector files of the decomposition and reference-direction algorithms.

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces) defines the supported surface; import from the public facade shown below. **Development after 1.5.3:** new.

```python
from vamos.algorithms import SUBSET_SELECTION_METHODS, packaged_vector_files, read_vector_file, select_subset
```

[Algorithm configuration](algorithms/index.md) · [Algorithms and backends](../algorithms.md) · [Live callbacks](live-callbacks.md)

`select_subset` applies the selection of `external_archive(final_selection=..., final_size=...)`: given the archive's objective vectors, it returns the indices that the result's `data["archive_subset"]["indices"]` holds. A live callback with `live_callback_mode="population_archive"` receives the archive in `stats["archive"]` after each generation, so it can show the subset that the run will report.

```python
import numpy as np

from vamos.algorithms import packaged_vector_files, read_vector_file, select_subset

F = np.random.default_rng(1).random((50, 2))
print(select_subset(F, 5, "crowding"))
print(select_subset(F, 5, "kmeans", seed=42))  # an archive without rng_seed, in a run with seed 42

files = packaged_vector_files(3)
print(sorted(files))
print(read_vector_file(files[100], 3).shape)
```

::: vamos.algorithms.select_subset
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.algorithms.SUBSET_SELECTION_METHODS
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.algorithms.read_vector_file
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.algorithms.packaged_vector_files
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
