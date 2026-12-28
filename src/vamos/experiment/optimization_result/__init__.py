"""Public optimization result types and helpers."""

from .model import BestResult, FeasibilitySummary, OptimizationResult, TopKResult
from .ranking import BestMethod, RankingMethod, RankingSource
from .search import Incumbent, SearchTrace
from .study import StudyResult

__all__ = [
    "BestMethod",
    "BestResult",
    "FeasibilitySummary",
    "Incumbent",
    "OptimizationResult",
    "RankingMethod",
    "RankingSource",
    "SearchTrace",
    "StudyResult",
    "TopKResult",
]
