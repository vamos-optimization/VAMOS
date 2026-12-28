"""Every algorithm reads its ``repair`` in the same forms: a name, a (name, params) pair or a mapping."""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest

import vamos
from vamos import algorithms

_CONFIGS = {
    "nsgaii": algorithms.NSGAIIConfig,
    "nsgaiii": algorithms.NSGAIIIConfig,
    "moead": algorithms.MOEADConfig,
    "smsemoa": algorithms.SMSEMOAConfig,
    "spea2": algorithms.SPEA2Config,
    "ibea": algorithms.IBEAConfig,
    "smpso": algorithms.SMPSOConfig,
    "agemoea": algorithms.AGEMOEAConfig,
    "rvea": algorithms.RVEAConfig,
    "gde3": algorithms.GDE3Config,
    "paes": algorithms.PAESConfig,
    "pesa2": algorithms.PESA2Config,
    "ccmo": algorithms.CCMOConfig,
    "ctaea": algorithms.CTAEAConfig,
    "cmoeams": algorithms.CMOEAMSConfig,
    "pps": algorithms.PPSConfig,
    "top": algorithms.ToPConfig,
}


def _decisions(algorithm: str, repair: object) -> bytes:
    default = _CONFIGS[algorithm].default
    accepted = inspect.signature(default).parameters
    config = default(**{name: value for name, value in {"pop_size": 20, "n_var": 10, "n_obj": 2}.items() if name in accepted})
    config = dataclasses.replace(config, repair=repair)
    result = vamos.optimize("zdt4", algorithm=algorithm, algorithm_config=config, max_evaluations=300, seed=1, engine="numpy")
    return np.asarray(result.X).tobytes()


@pytest.mark.parametrize("algorithm", _CONFIGS)
def test_a_repair_given_by_name_is_that_repair(algorithm: str) -> None:
    pair = _decisions(algorithm, ("reflect", {}))
    assert _decisions(algorithm, "reflect") == pair
    assert _decisions(algorithm, {"method": "reflect"}) == pair
    # The automatic repair is clipping, which the name also selects, and it is not the one above.
    assert _decisions(algorithm, "clip") == _decisions(algorithm, "auto") != pair


@pytest.mark.parametrize("algorithm", _CONFIGS)
def test_an_unknown_repair_is_an_error_that_names_it(algorithm: str) -> None:
    with pytest.raises(ValueError, match="nonesuch"):
        _decisions(algorithm, "nonesuch")
