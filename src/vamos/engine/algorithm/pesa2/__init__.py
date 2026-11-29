"""PESA-II, region-based selection (Corne, Jerram, Knowles and Oates, 2001) in PESA (Corne, Knowles and Oates, 2000).

- `pesa2.py`: the PESA2 class (run and ask/tell) and the candidates of an internal population
- `selection.py`: region-based selection, binary tournaments between the occupied hyperboxes
- `archive.py`: PESA's archive incorporation, the archive's update by the squeeze factor
- `setup.py`: the settings, the variation and the initial internal population of a run
- `state.py`: PESA2State and the result

The adaptive grid is PAES's, in :mod:`vamos.engine.algorithm.components.grid_archive`.
"""

from .archive import REFERENCE_KERNELS, dominated_by_archive, incorporate, non_dominated_within, offer
from .pesa2 import PESA2, make_candidates
from .selection import occupied_hyperboxes, region_based_selection
from .setup import build_pesa2_variation
from .state import PESA2State, build_pesa2_result

__all__ = [
    "PESA2",
    "PESA2State",
    "REFERENCE_KERNELS",
    "build_pesa2_result",
    "build_pesa2_variation",
    "dominated_by_archive",
    "incorporate",
    "make_candidates",
    "non_dominated_within",
    "occupied_hyperboxes",
    "offer",
    "region_based_selection",
]
