from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError, InvalidAlgorithmError

DEFAULT_ALGORITHM = "nsgaii"

ENABLED_ALGORITHMS = (
    "nsgaii",
    "moead",
    "smsemoa",
    "nsgaiii",
    "spea2",
    "ibea",
    "smpso",
    "agemoea",
    "rvea",
    "ccmo",
    "ctaea",
    "top",
    "cmoeams",
    "pps",
    "paes",
    "gde3",
    "pesa2",
    "de",
    "shade",
    "lshade",
    "ils",
    "sa",
    "vns",
    "tabu",
    "cmaes",
    "pso",
    "ga",
    "cro",
    "crosl",
)

OPTIONAL_ALGORITHMS: tuple[str, ...] = ()

# The smallest population and number of objectives each built-in algorithm runs with.
# NSGA-II, IBEA and AGE-MOEA select parents by tournament without replacement (two
# individuals by default; for NSGA-II and IBEA the configured selection decides, see limit_violation); MOEA/D needs two weight vectors and NSGA-III and RVEA two reference
# directions, which also need two objectives. SMS-EMOA's hypervolume contributions and
# AGE-MOEA's front geometry are defined for two or more objectives. NSGA-III and RVEA
# check their exact lattice size when their configuration is built. CCMO pairs the parents
# of each population two by two, so each population needs two individuals. C-TAEA draws its
# parents with replacement from archives of at least two weight vectors, which need two objectives.
# ToP draws its tournaments and its DE vectors with replacement, and averages the objectives in
# phase 1, so one individual and one objective suffice. CMOEA-MS's shift-based density needs
# two individuals, as its GA variation pairs its parents two by two. PPS draws two distinct
# parents from each neighbourhood, so it needs two subproblems; it decomposes any number of objectives.
# PAES mutates one current solution and keeps an archive of at least one, for any number of objectives.
# GDE3 draws three vectors different from each other and from the target, so it needs four; with one
# objective its selection is DE's (VAMOS 1.5.3).
# PESA-II draws its parents with replacement from an archive of at least one, for any number of objectives.
# DE draws, like GDE3, three vectors different from each other and from the target. L-SHADE's paper shrinks its
# population to four vectors, the fewest its strategy takes, and SHADE has the same strategy. CMA-ES moves towards the
# better half of its population, so it needs two solutions, and a particle of PSO learns from another one. GA
# needs as many as its tournament, 2 by default, and a coral of CRO can give a larva on its own; the reef of CRO-SL needs a square for each of its
# substrates, which its configuration checks. The algorithms of POPULATION_FREE_ALGORITHMS have no population: they
# follow one solution.
ALGORITHM_MINIMUMS: dict[str, dict[str, int]] = {
    "nsgaii": {"pop_size": 2, "n_obj": 1},
    "moead": {"pop_size": 2, "n_obj": 1},
    "smsemoa": {"pop_size": 1, "n_obj": 2},
    "nsgaiii": {"pop_size": 2, "n_obj": 2},
    "spea2": {"pop_size": 1, "n_obj": 1},
    "ibea": {"pop_size": 2, "n_obj": 1},
    "smpso": {"pop_size": 1, "n_obj": 1},
    "agemoea": {"pop_size": 2, "n_obj": 2},
    "rvea": {"pop_size": 2, "n_obj": 2},
    "ccmo": {"pop_size": 2, "n_obj": 1},
    "ctaea": {"pop_size": 1, "n_obj": 2},
    "top": {"pop_size": 1, "n_obj": 1},
    "cmoeams": {"pop_size": 2, "n_obj": 1},
    "pps": {"pop_size": 2, "n_obj": 1},
    "paes": {"pop_size": 1, "n_obj": 1},
    "gde3": {"pop_size": 4, "n_obj": 1},
    "pesa2": {"pop_size": 1, "n_obj": 1},
    "de": {"pop_size": 4, "n_obj": 1},
    "shade": {"pop_size": 4, "n_obj": 1},
    "lshade": {"pop_size": 4, "n_obj": 1},
    "ils": {"pop_size": 1, "n_obj": 1},
    "sa": {"pop_size": 1, "n_obj": 1},
    "vns": {"pop_size": 1, "n_obj": 1},
    "tabu": {"pop_size": 1, "n_obj": 1},
    "cmaes": {"pop_size": 2, "n_obj": 1},
    "pso": {"pop_size": 2, "n_obj": 1},
    "ga": {"pop_size": 2, "n_obj": 1},
    "cro": {"pop_size": 1, "n_obj": 1},
    "crosl": {"pop_size": 1, "n_obj": 1},
}

# The largest number of objectives of the algorithms that have one; the others take any number from their minimum up.
ALGORITHM_MAX_OBJECTIVES: dict[str, int] = {
    "de": 1,
    "shade": 1,
    "lshade": 1,
    "ils": 1,
    "sa": 1,
    "vns": 1,
    "tabu": 1,
    "cmaes": 1,
    "pso": 1,
    "ga": 1,
    "cro": 1,
    "crosl": 1,
}

# Built-in algorithms without a population: they follow one solution, and their configuration has no pop_size.
POPULATION_FREE_ALGORITHMS: tuple[str, ...] = ("ils", "sa", "vns", "tabu")

# Built-in algorithms that evaluate several populations of pop_size before their first
# generation: CCMO initializes its two populations.
INITIAL_POPULATIONS: dict[str, int] = {"ccmo": 2}

# Built-in algorithms whose pop_size is a requested number of weight vectors: the initial
# population has one individual per vector generated for the problem's objectives (C-TAEA).
WEIGHT_VECTOR_POPULATIONS: tuple[str, ...] = ("ctaea",)

# Built-in algorithms that start from a single evaluated solution, whatever their pop_size: PAES,
# whose pop_size is the size of its archive (VAMOS 1.5.3), CMA-ES, whose distribution starts around it, and those
# without a population.
SINGLE_SOLUTION_STARTS: tuple[str, ...] = ("paes", "cmaes", *POPULATION_FREE_ALGORITHMS)

# Built-in algorithms that start from an internal population of their own size, whatever their
# pop_size: PESA-II, whose pop_size is the size of its archive (VAMOS 1.5.3).
INTERNAL_POPULATION_STARTS: tuple[str, ...] = ("pesa2",)

# Built-in algorithms that start with fewer solutions than their pop_size: CRO and CRO-SL, whose reef has empty squares.
PARTLY_EMPTY_STARTS: tuple[str, ...] = ("cro", "crosl")

# The encodings of the built-in algorithms that run only some: the differential evolution of ToP, PPS, GDE3,
# DE, SHADE and L-SHADE, the normal distribution of CMA-ES, the velocities of PSO and the substrates of CRO-SL need real variables; those of
# SMPSO also move the real, integer and categorical variables of a mixed problem, but not a permutation segment; the
# algorithms of POPULATION_FREE_ALGORITHMS move permutations and binary strings. The other algorithms run every encoding.
SUPPORTED_ENCODINGS: dict[str, tuple[str, ...]] = {
    "smpso": ("real", "mixed"),
    "top": ("real",),
    "pps": ("real",),
    "gde3": ("real",),
    "de": ("real",),
    "shade": ("real",),
    "lshade": ("real",),
    "cmaes": ("real",),
    "pso": ("real",),
    "crosl": ("real",),
    "ils": ("permutation", "binary"),
    "sa": ("permutation", "binary"),
    "vns": ("permutation", "binary"),
    "tabu": ("permutation", "binary"),
}
# The part of an algorithm that decides its encodings, for the message about a problem that it cannot run.
_DIFFERENTIAL_EVOLUTION = "differential evolution needs"
_VELOCITY = "particles move by adding a velocity, which needs"
_ENCODING_REASONS = {
    "smpso": _VELOCITY,
    "top": _DIFFERENTIAL_EVOLUTION,
    "pps": _DIFFERENTIAL_EVOLUTION,
    "gde3": _DIFFERENTIAL_EVOLUTION,
    "de": _DIFFERENTIAL_EVOLUTION,
    "shade": _DIFFERENTIAL_EVOLUTION,
    "lshade": _DIFFERENTIAL_EVOLUTION,
    "cmaes": "normal distribution needs",
    "pso": _VELOCITY,
    "crosl": "local search needs",
}
#: What to do about a problem that an algorithm cannot run.
OTHER_ALGORITHM_SUGGESTION = "Use an algorithm that runs every encoding, such as nsgaii, moead or spea2, or ga for one objective."

_LABELS = {
    "nsgaii": "NSGA-II",
    "moead": "MOEA/D",
    "smsemoa": "SMS-EMOA",
    "nsgaiii": "NSGA-III",
    "spea2": "SPEA2",
    "ibea": "IBEA",
    "smpso": "SMPSO",
    "agemoea": "AGE-MOEA",
    "rvea": "RVEA",
    "ccmo": "CCMO",
    "ctaea": "C-TAEA",
    "top": "ToP",
    "cmoeams": "CMOEA-MS",
    "pps": "PPS",
    "paes": "PAES",
    "gde3": "GDE3",
    "pesa2": "PESA-II",
    "de": "DE",
    "shade": "SHADE",
    "lshade": "L-SHADE",
    "ils": "ILS",
    "sa": "SA",
    "vns": "VNS",
    "tabu": "Tabu search",
    "cmaes": "CMA-ES",
    "pso": "PSO",
    "ga": "GA",
    "cro": "CRO",
    "crosl": "CRO-SL",
}


def algorithm_label(algorithm: str) -> str:
    """The name of an algorithm in the literature; the name itself for one that is not built in."""
    return _LABELS.get(algorithm.strip().lower(), algorithm)


def runs_on(algorithm: str, *, n_obj: int, encoding: str) -> bool:
    """Whether the built-in ``algorithm`` is meant for a problem with these objectives and this encoding.

    An algorithm that is not built in is taken to run on any problem.
    """
    key = algorithm.strip().lower()
    if key not in ALGORITHM_MINIMUMS:
        return True
    smallest, largest = objective_range(key)
    fits = n_obj >= smallest and (largest is None or n_obj <= largest)
    return fits and encoding in SUPPORTED_ENCODINGS.get(key, (encoding,))


# Algorithms whose population minimum comes from their configurable parent selection.
_SELECTION_DEPENDENT_POPULATION = ("nsgaii", "ibea", "ga")
# Selections that draw parents from any number of individuals, one included.
_SINGLETON_SELECTIONS = ("random", "boltzmann", "ranking", "sus")


def _selection_population_minimum(selection: object) -> int | None:
    """The smallest population ``selection`` works with, or ``None`` when it is not given or unknown.

    A tournament of size ``k`` draws ``k`` distinct candidates (2 by default); the other
    selections work with a single individual.
    """
    if isinstance(selection, str):
        name, params = selection, {}
    elif isinstance(selection, (tuple, list)) and selection and isinstance(selection[0], str):
        name = selection[0]
        params = selection[1] if len(selection) > 1 and isinstance(selection[1], dict) else {}
    else:
        return None
    name = name.strip().lower()
    if name in _SINGLETON_SELECTIONS:
        return 1
    if name == "tournament":
        size = params.get("size", 2)
        return size if isinstance(size, int) and not isinstance(size, bool) and size >= 1 else None
    return None


@dataclass(frozen=True)
class LimitViolation:
    """A population or objective count outside what a built-in algorithm runs with."""

    field: str
    bound: Literal["minimum", "maximum"]
    limit: int
    actual: int
    message: str


class ObjectiveRange(NamedTuple):
    """The numbers of objectives that an algorithm runs with; ``maximum`` is ``None`` when there is no largest one."""

    minimum: int
    maximum: int | None


def objective_range(algorithm: str) -> ObjectiveRange:
    """The numbers of objectives that the built-in ``algorithm`` runs with.

    Another name raises ``InvalidAlgorithmError``: VAMOS does not know the limits of a plugin.

    Development after 1.6.0: new.
    """
    key = algorithm.strip().lower()
    if key not in ALGORITHM_MINIMUMS:
        raise InvalidAlgorithmError(algorithm, available=sorted(ALGORITHM_MINIMUMS))
    return ObjectiveRange(ALGORITHM_MINIMUMS[key]["n_obj"], ALGORITHM_MAX_OBJECTIVES.get(key))


def initial_evaluations(
    algorithm: str,
    pop_size: int,
    n_obj: int | None = None,
    *,
    weight_vectors: object = None,
    internal_population_size: object = None,
    occupancy: object = None,
) -> int:
    """Evaluations that ``algorithm`` spends on its initial population(s) of ``pop_size``.

    ``2 * pop_size`` for CCMO, which initializes two populations; for C-TAEA, whose ``pop_size``
    is the requested number of weight vectors, the number of vectors it generates for ``n_obj``
    objectives (91 for 100 and three objectives), or ``pop_size`` when ``n_obj`` is not given;
    1 for PAES (VAMOS 1.5.3), CMA-ES and ``POPULATION_FREE_ALGORITHMS``, which start from one solution;
    for PESA-II, its ``internal_population_size``, 10 when not given (VAMOS 1.5.3); and ``pop_size``
    for the other algorithms. The budget must cover them.

    VAMOS 1.5.3: ``weight_vectors`` is the option of that name of the algorithm's
    configuration. C-TAEA with one that names a file or a lattice runs one individual per vector,
    exactly ``pop_size``. ``internal_population_size`` is the option of that name of PESA-II's
    configuration.

    Development after 1.6.0: ``occupancy`` is the option of that name of the configuration of CRO, the share of the
    ``pop_size`` squares of its reef that starts with a solution, 0.7 when not given.
    """
    key = algorithm.strip().lower()
    if key in PARTLY_EMPTY_STARTS:
        from vamos.engine.algorithm.config.cro import REEF_OCCUPANCY, initial_corals

        given = isinstance(occupancy, (int, float)) and not isinstance(occupancy, bool) and 0 < occupancy <= 1
        return initial_corals(float(cast(float, occupancy)) if given else REEF_OCCUPANCY, int(pop_size))
    if key in WEIGHT_VECTOR_POPULATIONS and n_obj is not None and n_obj >= 2 and pop_size >= 1:
        from vamos.engine.algorithm.ctaea.weights import has_weight_vector_source, weight_vector_count

        if has_weight_vector_source(weight_vectors):
            return int(pop_size)
        return weight_vector_count(int(pop_size), int(n_obj))
    if key in SINGLE_SOLUTION_STARTS:
        return 1
    if key in INTERNAL_POPULATION_STARTS:
        from vamos.engine.algorithm.config.pesa2 import PESA2_DEFAULT_INTERNAL_POPULATION_SIZE

        if isinstance(internal_population_size, int) and not isinstance(internal_population_size, bool) and internal_population_size >= 1:
            return internal_population_size
        return PESA2_DEFAULT_INTERNAL_POPULATION_SIZE
    return INITIAL_POPULATIONS.get(key, 1) * int(pop_size)


#: The algorithms whose default configurations size the population: MOEA/D, NSGA-III and RVEA from their reference
#: directions or weight vectors, L-SHADE and CMA-ES from the number of variables, and PSO takes the 50 particles of its paper.
DERIVED_POPULATIONS: tuple[str, ...] = ("moead", "nsgaiii", "rvea", "lshade", "cmaes", "pso")


def quick_population(algorithm: str, pop_size: int, n_obj: int) -> int | None:
    """The population of a run whose caller gave none, from the quick default ``pop_size``.

    ``None`` for ``POPULATION_FREE_ALGORITHMS``, which have none, and for MOEA/D, NSGA-III and RVEA, whose default
    configurations size it from their reference directions or weight vectors, L-SHADE and CMA-ES, whose defaults depend
    on the number of variables, and PSO, whose default is the 50 particles of its paper; for PPS, which needs one weight
    vector per subproblem, the largest population up to ``pop_size`` that has them; and ``pop_size`` for the other algorithms.

    VAMOS 1.6.0: every population from ``n_obj`` to 5000 has weight vectors, the Riesz s-energy set
    when no lattice has it, so PPS takes ``pop_size`` itself (200 with three objectives, where VAMOS 1.5.3
    took the 190 of the lattice of 18 divisions).
    """
    key = algorithm.strip().lower()
    if key in DERIVED_POPULATIONS or key in POPULATION_FREE_ALGORITHMS:
        return None
    if key == "pps":
        from vamos.engine.algorithm.components.weight_vectors import largest_weighted_population

        return largest_weighted_population(int(pop_size), int(n_obj))
    return int(pop_size)


def limit_violation(
    algorithm: str, *, pop_size: int | None = None, n_obj: int | None = None, selection: object = None
) -> LimitViolation | None:
    """Return the first of ``n_obj`` and ``pop_size`` outside ``algorithm``'s limits, or ``None``.

    ``selection`` is the configured parent selection (a name or a ``(name, params)`` pair).
    For NSGA-II and IBEA it sets the population minimum: a tournament needs as many individuals
    as its size, and random, Boltzmann, ranking and SUS selection one. Algorithms outside
    ``ALGORITHM_MINIMUMS``, such as plugins, are not checked, and a ``None`` value is not checked.
    """
    key = algorithm.strip().lower()
    minimums = ALGORITHM_MINIMUMS.get(key)
    if minimums is None:
        return None
    selection_minimum = _selection_population_minimum(selection) if key in _SELECTION_DEPENDENT_POPULATION else None
    if selection_minimum is not None:
        minimums = {**minimums, "pop_size": selection_minimum}
    label = algorithm_label(algorithm)
    smallest, largest = objective_range(key)
    if n_obj is not None and n_obj < smallest:
        message = f"{label} needs at least {smallest} objectives; the problem has {n_obj}."
        return LimitViolation("n_obj", "minimum", smallest, n_obj, message)
    if n_obj is not None and largest is not None and n_obj > largest:
        message = f"{label} takes at most {largest} objective{'s' if largest > 1 else ''}; the problem has {n_obj}."
        return LimitViolation("n_obj", "maximum", largest, n_obj, message)
    if pop_size is not None and pop_size < minimums["pop_size"]:
        message = f"{label} needs pop_size >= {minimums['pop_size']}; got {pop_size}."
        return LimitViolation("pop_size", "minimum", minimums["pop_size"], pop_size, message)
    return None


def encoding_violation(algorithm: str, encoding: str | None, mixed_spec: object = None) -> str | None:
    """Why ``algorithm`` cannot run a problem of this ``encoding``, or ``None`` when it can.

    ``encoding`` can be an alias, such as the ``continuous`` of some registered problems. ``mixed_spec``
    is the attribute of that name of a mixed problem: SMPSO does not run one with a permutation segment.
    Algorithms outside ``SUPPORTED_ENCODINGS``, such as plugins, are not checked.
    """
    key = algorithm.strip().lower()
    supported = SUPPORTED_ENCODINGS.get(key)
    if supported is None:
        return None
    label = _LABELS[key]
    encoding = normalize_encoding(encoding)
    if encoding not in supported:
        needs = f"{label}'s {_ENCODING_REASONS[key]}" if key in _ENCODING_REASONS else f"{label} needs"
        return f"{needs} {' or '.join(supported)} variables; the problem's encoding is {encoding!r}."
    segment = mixed_spec.get("perm_idx") if encoding == "mixed" and isinstance(mixed_spec, Mapping) else None
    if segment is not None and len(segment):
        return (
            f"{label} does not support a mixed problem with a permutation segment (perm_idx): its particles move by adding "
            "a velocity, which does not keep a permutation."
        )
    return None


def other_algorithm_suggestion(algorithm: str) -> str:
    """What to use for a problem that ``algorithm`` cannot run."""
    if algorithm.strip().lower() == "crosl":
        return "Use cro, whose reef takes every encoding."
    return OTHER_ALGORITHM_SUGGESTION


def check_encoding(algorithm: str, encoding: str | None, mixed_spec: object = None) -> None:
    """Raise ``ConfigurationError`` when ``algorithm`` cannot run a problem of this ``encoding`` (:func:`encoding_violation`)."""
    violation = encoding_violation(algorithm, encoding, mixed_spec)
    if violation is not None:
        raise ConfigurationError(
            violation,
            suggestion=other_algorithm_suggestion(algorithm),
            details={"algorithm": algorithm, "encoding": str(encoding)},
        )


__all__ = [
    "ALGORITHM_MAX_OBJECTIVES",
    "ALGORITHM_MINIMUMS",
    "DEFAULT_ALGORITHM",
    "DERIVED_POPULATIONS",
    "ENABLED_ALGORITHMS",
    "INITIAL_POPULATIONS",
    "INTERNAL_POPULATION_STARTS",
    "OTHER_ALGORITHM_SUGGESTION",
    "POPULATION_FREE_ALGORITHMS",
    "SINGLE_SOLUTION_STARTS",
    "SUPPORTED_ENCODINGS",
    "LimitViolation",
    "OPTIONAL_ALGORITHMS",
    "ObjectiveRange",
    "WEIGHT_VECTOR_POPULATIONS",
    "algorithm_label",
    "check_encoding",
    "encoding_violation",
    "initial_evaluations",
    "limit_violation",
    "objective_range",
    "other_algorithm_suggestion",
    "quick_population",
    "runs_on",
]
