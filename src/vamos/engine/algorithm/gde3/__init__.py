"""GDE3, the third evolution step of Generalized Differential Evolution (Kukkonen and Lampinen, 2005).

- `gde3.py`: the GDE3 class (run and ask/tell) and the generation of Eq. 3
- `variation.py`: DE/rand/1/bin (Eq. 2) and the repair of the bounds
- `dominance.py`: constraint-domination (Section 2) and the selection between a trial and its target
- `pruning.py`: the non-dominated sorting under constraint-domination and the crowding-distance pruning
- `setup.py`: the settings and the initial population of a run
- `state.py`: GDE3State and the result
"""

from .dominance import (
    constraint_dominance_matrix,
    constraint_dominates,
    constraint_violations,
    feasible_rows,
    gde3_selection,
    weakly_constraint_dominates,
)
from .gde3 import GDE3, next_generation
from .pruning import constrained_fronts, crowding_truncation, first_front, prune
from .state import GDE3State, build_gde3_result
from .variation import GDE3Variation, de_rand_1_bin, draw_donors

__all__ = [
    "GDE3",
    "GDE3State",
    "GDE3Variation",
    "build_gde3_result",
    "constrained_fronts",
    "constraint_dominance_matrix",
    "constraint_dominates",
    "constraint_violations",
    "crowding_truncation",
    "de_rand_1_bin",
    "draw_donors",
    "feasible_rows",
    "first_front",
    "gde3_selection",
    "next_generation",
    "prune",
    "weakly_constraint_dominates",
]
