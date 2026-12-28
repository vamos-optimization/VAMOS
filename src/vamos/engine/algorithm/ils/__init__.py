"""Iterated local search for one objective (Lourenço, Martin and Stützle, 2003).

- `ils.py`: the ILS class, with its perturbation and its acceptance rules
"""

from .ils import ILS

__all__ = ["ILS"]
