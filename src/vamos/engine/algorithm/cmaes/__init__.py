"""CMA-ES, the evolution strategy with covariance matrix adaptation, for one objective. VAMOS 2.0.0: new."""

from __future__ import annotations

from .cmaes import CMAES, CMAESState

__all__ = ["CMAES", "CMAESState"]
