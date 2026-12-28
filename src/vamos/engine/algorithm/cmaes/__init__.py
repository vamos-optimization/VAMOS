"""CMA-ES, the evolution strategy with covariance matrix adaptation, for one objective. Development after 1.6.0: new."""

from __future__ import annotations

from .cmaes import CMAES, CMAESState

__all__ = ["CMAES", "CMAESState"]
