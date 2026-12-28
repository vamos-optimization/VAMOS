"""Variable neighbourhood search for one objective (Mladenović and Hansen, 1997).

- `vns.py`: the VNS class, with its shaking and its change of neighbourhood
"""

from .vns import VNS, VNSState

__all__ = ["VNS", "VNSState"]
