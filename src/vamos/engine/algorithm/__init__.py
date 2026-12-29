"""
Engine layer: multi-objective and single-objective algorithm implementations.

This package contains concrete algorithms (e.g. NSGA-II/III, MOEA/D, SMPSO, etc.)
and shared building blocks under `vamos.engine.algorithm.components`.

Algorithms
----------
- NSGAII: Non-dominated Sorting Genetic Algorithm II
- NSGAIII: Reference-point based NSGA-III
- MOEAD: Multi-Objective Evolutionary Algorithm based on Decomposition
- SPEA2: Strength Pareto Evolutionary Algorithm 2
- SMSEMOA: S-Metric Selection EMOA (hypervolume-based)
- IBEA: Indicator-Based Evolutionary Algorithm
- SMPSO: Speed-constrained Multi-objective PSO
- AGEMOEA: Adaptive Geometry Estimation MOEA
- RVEA: Reference Vector Guided Evolutionary Algorithm
- CCMO: Coevolutionary framework for constrained multi-objective optimization
- CTAEA: Two-archive evolutionary algorithm for constrained multi-objective optimization
- ToP: Two-phase framework for constrained multi-objective optimization
- CMOEAMS: Constrained multi-objective evolutionary algorithm with multiple stages (CMOEA-MS)
- PPS: Push and pull search in MOEA/D (PPS-MOEA/D)
- PAES: Pareto archived evolution strategy, (1+1)-PAES
- GDE3: Generalized differential evolution, its third version
- PESA2: Pareto envelope-based selection algorithm with region-based selection (PESA-II)
- DE: Differential evolution, for one objective
- SHADE: Success-history based adaptive differential evolution, for one objective
- LSHADE: SHADE with linear population size reduction (L-SHADE), for one objective
- ILS: Iterated local search, for one objective
- SA: Simulated annealing, for one objective
- VNS: Variable neighbourhood search, for one objective
- Tabu: Tabu search, for one objective
- CMAES: Evolution strategy with covariance matrix adaptation (CMA-ES), for one objective
- PSO: Particle swarm optimization, for one objective
- GA: Genetic algorithm, for one objective
- CRO: Coral reefs optimization, for one objective
- CROSL: Coral reefs optimization with substrate layers, for one objective

Usage
-----
Algorithms are typically accessed through the registry:

    from vamos.engine.algorithm import NSGAII, MOEAD, SPEA2, AGEMOEA, RVEA
    from vamos.engine.algorithm.registry import resolve_algorithm

For configuration builders:

    from vamos.engine.algorithm.config import NSGAIIConfig, MOEADConfig
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vamos.engine.algorithm.components.protocol import (
    AlgorithmProtocol,
    ConstraintMode,
    InteractiveAlgorithmProtocol,
    SelectionMethod,
    SurvivalMethod,
)

if TYPE_CHECKING:
    from vamos.engine.algorithm.agemoea import AGEMOEA
    from vamos.engine.algorithm.ccmo import CCMO
    from vamos.engine.algorithm.cmaes import CMAES
    from vamos.engine.algorithm.cmoeams import CMOEAMS
    from vamos.engine.algorithm.cro import CRO
    from vamos.engine.algorithm.ctaea import CTAEA
    from vamos.engine.algorithm.de import DE
    from vamos.engine.algorithm.ga import GA
    from vamos.engine.algorithm.gde3 import GDE3
    from vamos.engine.algorithm.ibea import IBEA
    from vamos.engine.algorithm.ils import ILS
    from vamos.engine.algorithm.moead import MOEAD
    from vamos.engine.algorithm.nsgaii import NSGAII
    from vamos.engine.algorithm.nsgaiii import NSGAIII
    from vamos.engine.algorithm.paes import PAES
    from vamos.engine.algorithm.pesa2 import PESA2
    from vamos.engine.algorithm.pps import PPS
    from vamos.engine.algorithm.pso import PSO
    from vamos.engine.algorithm.rvea import RVEA
    from vamos.engine.algorithm.sa import SA
    from vamos.engine.algorithm.shade import LSHADE, SHADE
    from vamos.engine.algorithm.smpso import SMPSO
    from vamos.engine.algorithm.smsemoa import SMSEMOA
    from vamos.engine.algorithm.spea2 import SPEA2
    from vamos.engine.algorithm.tabu import Tabu
    from vamos.engine.algorithm.top import ToP
    from vamos.engine.algorithm.vns import VNS

_ALGORITHM_EXPORTS = {
    "NSGAII": ("vamos.engine.algorithm.nsgaii", "NSGAII"),
    "NSGAIII": ("vamos.engine.algorithm.nsgaiii", "NSGAIII"),
    "MOEAD": ("vamos.engine.algorithm.moead", "MOEAD"),
    "SPEA2": ("vamos.engine.algorithm.spea2", "SPEA2"),
    "SMSEMOA": ("vamos.engine.algorithm.smsemoa", "SMSEMOA"),
    "IBEA": ("vamos.engine.algorithm.ibea", "IBEA"),
    "SMPSO": ("vamos.engine.algorithm.smpso", "SMPSO"),
    "AGEMOEA": ("vamos.engine.algorithm.agemoea", "AGEMOEA"),
    "RVEA": ("vamos.engine.algorithm.rvea", "RVEA"),
    "CCMO": ("vamos.engine.algorithm.ccmo", "CCMO"),
    "CTAEA": ("vamos.engine.algorithm.ctaea", "CTAEA"),
    "ToP": ("vamos.engine.algorithm.top", "ToP"),
    "CMOEAMS": ("vamos.engine.algorithm.cmoeams", "CMOEAMS"),
    "PPS": ("vamos.engine.algorithm.pps", "PPS"),
    "PAES": ("vamos.engine.algorithm.paes", "PAES"),
    "GDE3": ("vamos.engine.algorithm.gde3", "GDE3"),
    "PESA2": ("vamos.engine.algorithm.pesa2", "PESA2"),
    "DE": ("vamos.engine.algorithm.de", "DE"),
    "SHADE": ("vamos.engine.algorithm.shade", "SHADE"),
    "LSHADE": ("vamos.engine.algorithm.shade", "LSHADE"),
    "ILS": ("vamos.engine.algorithm.ils", "ILS"),
    "SA": ("vamos.engine.algorithm.sa", "SA"),
    "VNS": ("vamos.engine.algorithm.vns", "VNS"),
    "Tabu": ("vamos.engine.algorithm.tabu", "Tabu"),
    "CMAES": ("vamos.engine.algorithm.cmaes", "CMAES"),
    "PSO": ("vamos.engine.algorithm.pso", "PSO"),
    "GA": ("vamos.engine.algorithm.ga", "GA"),
    "CRO": ("vamos.engine.algorithm.cro", "CRO"),
    "CROSL": ("vamos.engine.algorithm.crosl", "CROSL"),
}

__all__ = [
    # Algorithms
    "NSGAII",
    "NSGAIII",
    "MOEAD",
    "SPEA2",
    "SMSEMOA",
    "IBEA",
    "SMPSO",
    "AGEMOEA",
    "RVEA",
    "CCMO",
    "CTAEA",
    "ToP",
    "CMOEAMS",
    "PPS",
    "PAES",
    "GDE3",
    "PESA2",
    "DE",
    "SHADE",
    "LSHADE",
    "ILS",
    "SA",
    "VNS",
    "Tabu",
    "CMAES",
    "PSO",
    "GA",
    "CRO",
    "CROSL",
    # Protocols and enums
    "AlgorithmProtocol",
    "InteractiveAlgorithmProtocol",
    "SelectionMethod",
    "SurvivalMethod",
    "ConstraintMode",
]


def __getattr__(name: str) -> Any:
    target = _ALGORITHM_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    import importlib

    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
