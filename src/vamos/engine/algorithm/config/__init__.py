"""Algorithm configuration module.

This package provides configuration dataclasses and fluent builders for all
built-in optimization algorithms.

Examples:
    from vamos.engine.algorithm.config import NSGAIIConfig, MOEADConfig

    # Fluent builder
    cfg = NSGAIIConfig.builder().pop_size(100).crossover("sbx", prob=1.0).build()

    # Quick defaults
    cfg = NSGAIIConfig.default(pop_size=100, n_var=30)
"""

from .agemoea import AGEMOEAConfig
from .ccmo import CCMOConfig
from .cmaes import CMAESConfig
from .cmoeams import CMOEAMSConfig
from .cro import CROConfig
from .crosl import CROSLConfig
from .ctaea import CTAEAConfig
from .de import DEConfig
from .ga import GAConfig
from .gde3 import GDE3Config
from .generic import GenericAlgorithmConfig
from .ibea import IBEAConfig
from .ils import ILSConfig
from .moead import MOEADConfig
from .nsgaii import NSGAIIConfig
from .nsgaiii import NSGAIIIConfig
from .paes import PAESConfig
from .pesa2 import PESA2Config
from .pps import PPSConfig
from .pso import PSOConfig
from .rvea import RVEAConfig
from .sa import SAConfig
from .shade import LSHADEConfig, SHADEConfig
from .smpso import SMPSOConfig
from .smsemoa import SMSEMOAConfig
from .spea2 import SPEA2Config
from .tabu import TabuConfig
from .top import ToPConfig
from .types import (
    AlgorithmConfigMapping,
    AlgorithmConfigProtocol,
    ProbabilityExpression,
    ProbabilityValue,
)
from .vns import VNSConfig

__all__ = [
    # NSGA-II
    "NSGAIIConfig",
    # MOEA/D
    "MOEADConfig",
    # SPEA2
    "SPEA2Config",
    # IBEA
    "IBEAConfig",
    # SMS-EMOA
    "SMSEMOAConfig",
    # SMPSO
    "SMPSOConfig",
    # NSGA-III
    "NSGAIIIConfig",
    # AGE-MOEA
    "AGEMOEAConfig",
    # RVEA
    "RVEAConfig",
    # CCMO
    "CCMOConfig",
    # C-TAEA
    "CTAEAConfig",
    # ToP
    "ToPConfig",
    # CMOEA-MS
    "CMOEAMSConfig",
    # PPS
    "PPSConfig",
    # PAES
    "PAESConfig",
    # GDE3
    "GDE3Config",
    # PESA-II
    "PESA2Config",
    # DE
    "DEConfig",
    # SHADE and L-SHADE
    "SHADEConfig",
    "LSHADEConfig",
    # ILS
    "ILSConfig",
    # SA
    "SAConfig",
    # VNS
    "VNSConfig",
    # Tabu search
    "TabuConfig",
    # CMA-ES
    "CMAESConfig",
    # PSO
    "PSOConfig",
    # GA
    "GAConfig",
    # CRO
    "CROConfig",
    # CRO-SL
    "CROSLConfig",
    # Plugin/custom
    "GenericAlgorithmConfig",
    # Typing helpers
    "AlgorithmConfigMapping",
    "AlgorithmConfigProtocol",
    "ProbabilityExpression",
    "ProbabilityValue",
]
