"""Thin compatibility layer for algorithm builder entrypoints."""

from __future__ import annotations

from vamos.engine.algorithm._builder_adaptive import (
    build_agemoea_algorithm,
    build_smpso_algorithm,
)
from vamos.engine.algorithm._builder_archive_population import (
    build_ibea_algorithm,
    build_nsgaii_algorithm,
    build_paes_algorithm,
    build_pesa2_algorithm,
    build_smsemoa_algorithm,
    build_spea2_algorithm,
)
from vamos.engine.algorithm._builder_constrained import (
    build_ccmo_algorithm,
    build_cmoeams_algorithm,
    build_ctaea_algorithm,
    build_pps_algorithm,
    build_top_algorithm,
)
from vamos.engine.algorithm._builder_decomposition import (
    build_moead_algorithm,
    build_nsgaiii_algorithm,
    build_rvea_algorithm,
)
from vamos.engine.algorithm._builder_differential import (
    build_de_algorithm,
    build_gde3_algorithm,
    build_lshade_algorithm,
    build_shade_algorithm,
)
from vamos.engine.algorithm._builder_single_objective import build_cmaes_algorithm, build_ga_algorithm, build_pso_algorithm
from vamos.engine.algorithm._builder_trajectory import build_trajectory_algorithm

__all__ = [
    "build_nsgaii_algorithm",
    "build_moead_algorithm",
    "build_smsemoa_algorithm",
    "build_nsgaiii_algorithm",
    "build_spea2_algorithm",
    "build_ibea_algorithm",
    "build_smpso_algorithm",
    "build_agemoea_algorithm",
    "build_rvea_algorithm",
    "build_ccmo_algorithm",
    "build_ctaea_algorithm",
    "build_top_algorithm",
    "build_cmoeams_algorithm",
    "build_pps_algorithm",
    "build_paes_algorithm",
    "build_gde3_algorithm",
    "build_pesa2_algorithm",
    "build_de_algorithm",
    "build_shade_algorithm",
    "build_lshade_algorithm",
    "build_cmaes_algorithm",
    "build_ga_algorithm",
    "build_pso_algorithm",
    "build_trajectory_algorithm",
]
