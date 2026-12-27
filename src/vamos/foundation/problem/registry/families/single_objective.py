from __future__ import annotations

from ...qap import QuadraticAssignmentProblem
from ...single_objective import SingleObjectiveFunction
from ...tsp import TourLengthProblem
from ..common import ProblemFactory, ProblemSpec

_FUNCTION_LABELS: dict[str, str] = {
    "sphere": "Sphere",
    "schwefel222": "Schwefel 2.22",
    "schwefel12": "Schwefel 1.2",
    "schwefel221": "Schwefel 2.21",
    "rosenbrock": "Rosenbrock",
    "step": "Step",
    "schwefel226": "Schwefel 2.26",
    "rastrigin": "Rastrigin",
    "ackley": "Ackley",
    "griewank": "Griewank",
    "penalized1": "Penalized 1",
    "penalized2": "Penalized 2",
}


def _function_factory(name: str) -> ProblemFactory:
    def _factory(n_var: int, _ignored: int | None = None) -> SingleObjectiveFunction:
        return SingleObjectiveFunction(name, n_var=n_var)

    return _factory


def _tour_factory(dataset: str) -> ProblemFactory:
    def _factory(_n_var: int, _ignored: int | None = None) -> TourLengthProblem:
        return TourLengthProblem(dataset=dataset)

    return _factory


def _taillard_factory(size: int) -> ProblemFactory:
    def _factory(_n_var: int, _ignored: int | None = None) -> QuadraticAssignmentProblem:
        return QuadraticAssignmentProblem.taillard(size)

    return _factory


SPECS: dict[str, ProblemSpec] = {}


def get_specs() -> dict[str, ProblemSpec]:
    if SPECS:
        return SPECS
    for name, label in _FUNCTION_LABELS.items():
        SPECS[name] = ProblemSpec(
            key=name,
            label=label,
            default_n_var=30,
            default_n_obj=1,
            allow_n_obj_override=False,
            description=f"{label} function with one objective and optimal value 0 (development after 1.6.0).",
            factory=_function_factory(name),
        )
    for instance in ("kroA100", "kroB100", "kroC100", "kroD100", "kroE100"):
        key = f"tsp_{instance.lower()}"
        SPECS[key] = ProblemSpec(
            key=key,
            label=f"TSP {instance}",
            default_n_var=100,
            default_n_obj=1,
            allow_n_obj_override=False,
            fixed_n_var=True,
            encoding="permutation",
            description=f"Shortest tour of TSPLIB's {instance}, with its rounded distances (development after 1.6.0).",
            factory=_tour_factory(instance),
        )
    for size in (12, 15, 17, 20, 25, 30):
        key = f"qap_tai{size}a"
        SPECS[key] = ProblemSpec(
            key=key,
            label=f"QAP tai{size}a",
            default_n_var=size,
            default_n_obj=1,
            allow_n_obj_override=False,
            fixed_n_var=True,
            encoding="permutation",
            description=f"Quadratic assignment, QAPLIB's tai{size}a (development after 1.6.0).",
            factory=_taillard_factory(size),
        )
    return SPECS


__all__ = ["get_specs"]
