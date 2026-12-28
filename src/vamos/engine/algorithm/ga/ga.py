"""GA, a genetic algorithm for one objective with the operators of VAMOS for every encoding.

Reference:
    K. Deb, "An efficient constraint handling method for genetic algorithms," Computer Methods in Applied Mechanics and
    Engineering, vol. 186, no. 2-4, pp. 311-338, 2000, doi:10.1016/S0045-7825(99)00389-8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row
from vamos.engine.algorithm.components.termination import validate_initial_budget
from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.ga import GAConfig
from vamos.engine.algorithm.nsgaii.helpers import build_mating_pool
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.variation.helpers import ensure_supported_operator_names, ensure_supported_repair_name
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.encoding import normalize_encoding

if TYPE_CHECKING:
    from vamos.engine.variation.protocol import RepairConfigValue
    from vamos.foundation.kernel.backend import KernelBackend, VariationKernels
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


def fitness_ranks(f: FloatArray, violation: FloatArray) -> NDArray[np.int64]:
    """The place of each solution under the feasibility rule, 0 for the best one; equally good solutions share it."""
    order = np.lexsort((f, violation))
    worse = (np.diff(violation[order]) != 0) | (np.diff(f[order]) != 0)
    ranks = np.empty(f.shape[0], dtype=np.int64)
    ranks[order] = np.concatenate(([0], np.cumsum(worse)))
    return ranks


def generational_survivors(parents: FloatArray, children: FloatArray, elites: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The rows of the parents and the children that make the next population, from their two keys: violation and objective.

    The children take the place of the worst parents, but for the ``elites`` best ones; the best children enter first.
    """
    size = parents.shape[1]
    kept = max(elites, size - children.shape[1])
    return np.lexsort(parents[::-1])[:kept], np.lexsort(children[::-1])[: size - kept]


def build_ga_variation(config: dict[str, Any], problem: ProblemProtocol, variation_kernels: VariationKernels | None) -> VariationPipeline:
    """The crossover, the mutation and the repair of a GA configuration for the encoding of ``problem``."""
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    crossover, crossover_params = ensure_operator_tuple(config["crossover"], key="crossover")
    mutation, mutation_params = ensure_operator_tuple(config["mutation"], key="mutation")
    crossover_name, mutation_name = ensure_supported_operator_names(encoding, crossover, mutation)
    repair: RepairConfigValue = "auto"
    if config["repair"] not in (None, "auto"):
        repair_name, repair_params = ensure_operator_tuple(config["repair"], key="repair")
        repair = (ensure_supported_repair_name(encoding, repair_name), repair_params)
    xl, xu = resolve_bounds_array(problem, encoding)
    return VariationPipeline(
        encoding=encoding,
        cross_method=crossover_name,
        cross_params=dict(crossover_params),
        mut_method=mutation_name,
        mut_params=dict(mutation_params),
        xl=xl,
        xu=xu,
        workspace=None,
        repair_cfg=repair,
        problem=problem,
        variation_kernels=variation_kernels,
    )


@dataclass
class GAState(SingleObjectiveState):
    """A GA run: its population and the crossover, the mutation and the repair that make its children."""

    variation: VariationPipeline | None = None


class GA(SingleObjectiveAlgorithm[GAState]):
    """A genetic algorithm for one objective: selection, crossover, mutation and replacement, for every encoding.

    Solutions compare with the feasibility rule of Deb (2000), both to select parents and to replace the population. Every
    generation evaluates its children as one batch.

    ``config`` is what ``GAConfig.to_dict()`` builds.

    Examples
    --------
    >>> ga = GA(GAConfig.default(n_var=30).to_dict(), kernel)
    >>> result = ga.run(problem, ("max_evaluations", 25000), seed=1)
    """

    name: ClassVar[str] = "ga"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(GAConfig.from_dict(config).to_dict(), kernel)

    def _generation_size(self) -> int:
        return int(self.cfg["pop_size"])

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> GAState:
        size = int(self.cfg["pop_size"])
        validate_initial_budget(budget, size, self.label)
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        variation = build_ga_variation(self.cfg, problem, self.kernel.variation_kernels())
        rows = self._initial_rows(problem, rng, size, budget, constraint_mode)
        return GAState(
            X=rows.X,
            F=rows.F,
            G=rows.G,
            V=rows.V,
            rng=rng,
            pop_size=size,
            offspring_size=int(self.cfg["offspring_size"] or size),
            constraint_mode=constraint_mode,
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            result_mode=str(self.cfg["result_mode"]),
            variation=variation,
        )

    def _propose(self, st: GAState) -> NDArray[Any]:
        variation = st.variation
        assert variation is not None
        selection, options = self.cfg["selection"]
        groups = -(-st.offspring_size // variation.children_per_group)
        parents = build_mating_pool(
            self.kernel,
            fitness_ranks(st.F[:, 0], st.V),
            np.zeros(st.F.shape[0]),
            int(options.get("size", 2)),
            st.rng,
            groups * variation.parents_per_group,
            variation.parents_per_group,
            selection,
        )
        return variation.produce_offspring(variation.gather_parents(st.X, parents.reshape(-1)), st.rng)[: st.offspring_size]

    def _receive(self, st: GAState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        V = compute_violation(G, n=X.shape[0])
        parents, children = np.stack((st.V, st.F[:, 0])), np.stack((V, F[:, 0]))
        if self.cfg["replacement"] == "plus":
            best = np.lexsort(np.concatenate((parents, children), axis=1)[::-1])[: st.pop_size]
        else:
            elites = min(1, st.pop_size - 1) if self.cfg["elites"] is None else int(self.cfg["elites"])
            old, new = generational_survivors(parents, children, elites)
            best = np.concatenate((old, st.pop_size + new))
        st.X, st.F, st.V = (np.concatenate(pair)[best] for pair in ((st.X, X), (st.F, F), (st.V, V)))
        if st.G is not None and G is not None:
            st.G = np.concatenate((st.G, G))[best]
        return True

    def _result_rows(self, st: GAState) -> dict[str, Any]:
        """The best solution or, with ``result_mode="population"``, the whole population; ``population`` is always there."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        row = [best_row(st.F, st.V)]
        return {**{key: None if rows is None else rows[row] for key, rows in population.items()}, "population": population}


__all__ = ["GA", "GAState", "fitness_ranks"]
