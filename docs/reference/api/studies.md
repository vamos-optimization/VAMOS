# Study lifecycle

Create or load a durable study, then run, inspect, summarize, resume, or retry it through the `Study` object.

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md) defines the supported surface; import from the public facade shown below.

```python
from vamos import create_study, load_study, Study
```

[Durable studies guide](../../guide/studies.md) · [Specification and planning](study-specification.md) · [Limits and reports](study-models.md)

Creation performs no optimization; loading is data-only. Study mutation is single-owner and sequential in VAMOS 1.5.3: do not run concurrent `run`, `resume`, or `retry` operations against the same study. There is no cross-process cancellation command.

**VAMOS 1.6.0:** a second process's `run`, `resume`, or `retry` raises `StudyLockedError`, a `StudyError`, while another process owns the study. The experimental `workers=N` argument of `run`, `resume`, and `retry` runs up to N tasks at a time in worker processes with the results of a sequential run, and `cancel()` called while another process runs the study records a durable cancellation request and returns the running study. `inspect()` and `summarize()` read a study safely while another process runs it. See [Worker processes and cancellation](../../guide/studies.md#worker-processes-and-cancellation).

**Development after 1.6.0:** the experimental `split_study` and `merge_study`, imported from `vamos.study_artifacts`, make a study in parts that run apart, such as the jobs of a cluster array, and join them. See [Split a study into parts](../../guide/studies.md#split-a-study-into-parts).

::: vamos.study_artifacts.create_study
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.study_artifacts.load_study
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.study_artifacts.split_study
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.study_artifacts.merge_study
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.study_artifacts.Study
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
