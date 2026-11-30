# Live callbacks

Follow a run while it executes, and stop it early, with the `live_viz` callback of [`optimize`](optimization.md).

**Stable public API.** The [1.x compatibility policy](../../project/stability-and-versioning.md#indicators-vectors-live-callbacks-and-parameter-spaces) defines the supported surface; import from the public facade shown below. **Development after 1.5.3:** new.

```python
from vamos import LiveVisualization, StoppableLiveVisualization
```

[Cookbook: progress callback](../../guide/cookbook.md#3-progress-callback) · [Archive subsets](archive-subsets-and-vectors.md)

A callback needs no base class: any object with these methods works. Subclassing a protocol documents the intent and lets a type checker verify the methods.

```python
from vamos import StoppableLiveVisualization, optimize


class StopAtTwoThousand(StoppableLiveVisualization):
    def __init__(self):
        self.evaluations = 0

    def on_start(self, ctx=None):
        pass

    def on_generation(self, generation, F=None, X=None, stats=None):
        self.evaluations = stats["evals"]

    def on_end(self, final_F=None, final_stats=None):
        print("stopped after", self.evaluations, "evaluations")

    def should_stop(self):
        return self.evaluations >= 2000


result = optimize("zdt1", algorithm="nsgaii", pop_size=100, max_evaluations=10000, seed=1, live_viz=StopAtTwoThousand())
print(result.data["evaluations"])
```

::: vamos.LiveVisualization
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: vamos.StoppableLiveVisualization
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: false
      show_source: false
