"""
Helper utilities shared by runner components.
"""

from __future__ import annotations

import os

from vamos.experiment.experiment_config import ExperimentConfig
from vamos.foundation.problem.registry import ProblemSelection


def problem_output_dir(selection: ProblemSelection, config: ExperimentConfig) -> str:
    spec = getattr(selection, "spec", None)
    label = getattr(spec, "label", None) or getattr(spec, "key", "unknown")
    safe = str(label).replace(" ", "_").upper()
    return os.path.join(config.output_root, f"{safe}")


def run_output_dir(selection: ProblemSelection, algorithm_name: str, engine_name: str, seed: int, config: ExperimentConfig) -> str:
    base = problem_output_dir(selection, config)
    return os.path.join(
        base,
        algorithm_name.lower(),
        engine_name.lower(),
        f"seed_{seed}",
    )


__all__ = ["problem_output_dir", "run_output_dir"]
