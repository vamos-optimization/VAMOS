from __future__ import annotations

from dataclasses import dataclass

from vamos.engine.config.spec import ExperimentSpec, ProblemOverrides, SpecBlock


@dataclass(frozen=True)
class SpecDefaults:
    spec: ExperimentSpec
    problem_overrides: ProblemOverrides
    experiment_defaults: SpecBlock
    nsgaii_defaults: SpecBlock
    moead_defaults: SpecBlock
    smsemoa_defaults: SpecBlock
    nsgaiii_defaults: SpecBlock
    spea2_defaults: SpecBlock
    ibea_defaults: SpecBlock
    smpso_defaults: SpecBlock
    agemoea_defaults: SpecBlock
    rvea_defaults: SpecBlock
    ccmo_defaults: SpecBlock
    ctaea_defaults: SpecBlock
    top_defaults: SpecBlock
    cmoeams_defaults: SpecBlock
    pps_defaults: SpecBlock
    paes_defaults: SpecBlock
    gde3_defaults: SpecBlock
    pesa2_defaults: SpecBlock
    de_defaults: SpecBlock
    shade_defaults: SpecBlock
    lshade_defaults: SpecBlock
    ils_defaults: SpecBlock
    sa_defaults: SpecBlock
    vns_defaults: SpecBlock
    tabu_defaults: SpecBlock
    cmaes_defaults: SpecBlock
    pso_defaults: SpecBlock
    ga_defaults: SpecBlock
    cro_defaults: SpecBlock
    crosl_defaults: SpecBlock
