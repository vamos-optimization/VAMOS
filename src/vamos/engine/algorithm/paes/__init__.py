"""PAES, the Pareto Archived Evolution Strategy (Knowles and Corne, 1999 and 2000).

- `paes.py`: the PAES class (run and ask/tell)
- `acceptance.py`: the acceptance and archiving logic of the paper's Figures 1 and 2, with the adaptive
  grid of :mod:`vamos.engine.algorithm.components.grid_archive`
- `setup.py`: the settings, the mutation and the initial solution of a run
- `state.py`: PAESState and the result
"""

from .acceptance import Outcome, dominance, paes_step
from .paes import PAES
from .setup import DEFAULT_ARCHIVE_SIZE, DEFAULT_BISECTIONS, MAX_BISECTIONS, build_paes_variation, default_mutation
from .state import PAESState, build_paes_result

__all__ = [
    "PAES",
    "DEFAULT_ARCHIVE_SIZE",
    "DEFAULT_BISECTIONS",
    "MAX_BISECTIONS",
    "Outcome",
    "PAESState",
    "build_paes_result",
    "build_paes_variation",
    "default_mutation",
    "dominance",
    "paes_step",
]
