"""
Registry for variation operators.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.registry import Registry


class OperatorRegistry(Registry[object]):
    """The classes of the operators by name, whatever its case, and the encodings that each one is for."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._encodings: dict[str, tuple[str, ...]] = {}

    def register(
        self, key: str, item: object | None = None, *, override: bool = False, encodings: str | Iterable[str] | None = None
    ) -> Callable[[object], object] | object:
        """Register an operator, as :meth:`vamos.foundation.registry.Registry.register` does, for these ``encodings``.

        Without ``encodings``, a new operator is for any encoding, and one that replaces another keeps those of the replaced one.
        """
        name = key.strip().lower()
        given = (encodings,) if isinstance(encodings, str) else encodings
        known = None if given is None else tuple(dict.fromkeys(normalize_encoding(encoding) for encoding in given))
        if known == ():
            raise ValueError(f"The operator '{key}' needs at least one encoding, or no 'encodings' for all of them.")

        def add(operator: object) -> object:
            super(OperatorRegistry, self).register(name, operator, override=override)
            if known is not None:
                self._encodings[name] = known
            return operator

        return add if item is None else add(item)

    def get(self, key: str, default: object = ...) -> object:
        return super().get(key.strip().lower(), default)

    def __contains__(self, key: str) -> bool:
        return super().__contains__(key.strip().lower())

    def encodings(self, key: str) -> tuple[str, ...] | None:
        """The encodings that the operator was registered for; ``None`` for any."""
        return self._encodings.get(key.strip().lower())


# Global registry for variation operators (classes or factories).
# Key: operator name (e.g. "sbx", "polynomial").
# Value: Class type or factory function.
_operator_registry: OperatorRegistry | None = None
# The operators that VAMOS registers, to tell them from those that a program adds or replaces.
_vamos_operators: dict[str, object] = {}


def _get_registry() -> OperatorRegistry:
    global _operator_registry, _vamos_operators
    if _operator_registry is not None:
        return _operator_registry

    reg = OperatorRegistry("VariationOperators")

    # Register common operators
    from vamos.engine.operators.impl.real import (
        ArithmeticCrossover,
        BLXAlphaBetaCrossover,
        BLXAlphaCrossover,
        CauchyMutation,
        ClampRepair,
        DEMatingCrossover,
        FuzzyCrossover,
        GaussianMutation,
        LaplaceCrossover,
        LevyFlightMutation,
        LinkedPolynomialMutation,
        MidpointBaseRepair,
        NonUniformMutation,
        PCXCrossover,
        PolynomialMutation,
        PowerLawMutation,
        ReflectRepair,
        ResampleRepair,
        RoundRepair,
        SBXCrossover,
        SPXCrossover,
        UNDXCrossover,
        UniformMutation,
        UniformResetMutation,
        WholeArithmeticCrossover,
        WrappingRepair,
    )
    from vamos.engine.operators.impl.repair import GradientRepair

    # Crossover
    reg.register("sbx", SBXCrossover, encodings="real")
    reg.register("blx_alpha", BLXAlphaCrossover, encodings="real")
    reg.register("blx_alpha_beta", BLXAlphaBetaCrossover, encodings="real")
    reg.register("arithmetic", ArithmeticCrossover, encodings="real")
    reg.register("whole_arithmetic", WholeArithmeticCrossover, encodings="real")
    reg.register("laplace", LaplaceCrossover, encodings="real")
    reg.register("fuzzy", FuzzyCrossover, encodings="real")
    reg.register("de", DEMatingCrossover, encodings="real")
    reg.register("pcx", PCXCrossover, encodings="real")
    reg.register("undx", UNDXCrossover, encodings="real")
    reg.register("simplex", SPXCrossover, encodings="real")

    # Mutation
    reg.register("polynomial", PolynomialMutation, encodings="real")
    reg.register("pm", PolynomialMutation, encodings="real")
    reg.register("non_uniform", NonUniformMutation, encodings="real")
    reg.register("gaussian", GaussianMutation, encodings="real")
    reg.register("uniform_reset", UniformResetMutation, encodings="real")
    reg.register("cauchy", CauchyMutation, encodings="real")
    reg.register("uniform", UniformMutation, encodings="real")
    reg.register("linked_polynomial", LinkedPolynomialMutation, encodings="real")
    reg.register("levy_flight", LevyFlightMutation, encodings="real")
    reg.register("power_law", PowerLawMutation, encodings="real")

    # Repair
    reg.register("clip", ClampRepair, encodings="real")
    reg.register("clamp", ClampRepair, encodings="real")
    reg.register("reflect", ReflectRepair, encodings="real")
    reg.register("random", ResampleRepair, encodings="real")
    reg.register("resample", ResampleRepair, encodings="real")
    reg.register("round", RoundRepair, encodings="real")
    reg.register("wrap", WrappingRepair, encodings="real")
    reg.register("wrapping", WrappingRepair, encodings="real")
    reg.register("midpoint", MidpointBaseRepair, encodings="real")
    reg.register("midpoint_base", MidpointBaseRepair, encodings="real")
    reg.register("gradient", GradientRepair, encodings="real")

    # Binary operators
    from vamos.engine.operators.impl.binary import (
        BitFlipMutation,
        HuxCrossover,
        OnePointCrossover,
        SegmentInversionMutation,
        TwoPointCrossover,
    )
    from vamos.engine.operators.impl.binary import (
        UniformCrossover as BinaryUniformCrossover,
    )

    reg.register("bitflip", BitFlipMutation, encodings="binary")
    reg.register("one_point", OnePointCrossover, encodings="binary")
    reg.register("two_point", TwoPointCrossover, encodings="binary")
    reg.register("binary_uniform", BinaryUniformCrossover, encodings="binary")
    reg.register("hux", HuxCrossover, encodings="binary")
    reg.register("segment_inversion", SegmentInversionMutation, encodings="binary")

    # Permutation operators
    from vamos.engine.operators.impl.permutation import (
        AlternatingEdgesCrossover,
        CycleCrossover,
        DisplacementMutation,
        EdgeRecombinationCrossover,
        InsertMutation,
        InversionMutation,
        OrderCrossover,
        PMXCrossover,
        PositionBasedCrossover,
        ScrambleMutation,
        SwapMutation,
        TwoOptMutation,
    )

    reg.register("swap", SwapMutation, encodings="permutation")
    reg.register("pmx", PMXCrossover, encodings="permutation")
    reg.register("cx", CycleCrossover, encodings="permutation")
    reg.register("cycle", CycleCrossover, encodings="permutation")
    reg.register("position_based", PositionBasedCrossover, encodings="permutation")
    reg.register("erx", EdgeRecombinationCrossover, encodings="permutation")
    reg.register("aex", AlternatingEdgesCrossover, encodings="permutation")
    reg.register("ox", OrderCrossover, encodings="permutation")
    reg.register("order", OrderCrossover, encodings="permutation")
    reg.register("insert", InsertMutation, encodings="permutation")
    reg.register("scramble", ScrambleMutation, encodings="permutation")
    reg.register("inversion", InversionMutation, encodings="permutation")
    reg.register("displacement", DisplacementMutation, encodings="permutation")
    reg.register("two_opt", TwoOptMutation, encodings="permutation")

    # Integer operators
    from vamos.engine.operators.impl.integer import (
        ArithmeticIntegerCrossover,
        BoundaryIntegerMutation,
        CreepMutation,
        GaussianIntegerMutation,
        IntegerPolynomialMutation,
        IntegerSBXCrossover,
        RandomResetMutation,
        UniformIntegerCrossover,
    )

    reg.register("int_uniform", UniformIntegerCrossover, encodings="integer")
    reg.register("int_arithmetic", ArithmeticIntegerCrossover, encodings="integer")
    reg.register("int_sbx", IntegerSBXCrossover, encodings="integer")
    reg.register("reset", RandomResetMutation, encodings="integer")
    reg.register("int_pm", IntegerPolynomialMutation, encodings="integer")
    reg.register("pm_int", IntegerPolynomialMutation, encodings="integer")
    reg.register("creep", CreepMutation, encodings="integer")
    reg.register("boundary", BoundaryIntegerMutation, encodings="integer")
    reg.register("int_gaussian", GaussianIntegerMutation, encodings="integer")

    # Mixed operators, without their encoding: a crossover and a mutation share the name, so a program cannot replace one of them.
    from vamos.engine.operators.impl.mixed import MixedCrossover, MixedMutation

    reg.register("mixed", MixedCrossover)
    reg.register("mixed_mutation", MixedMutation)

    _vamos_operators = {key: reg.get(key) for key in reg.list()}
    _operator_registry = reg
    return reg


def get_operator_registry() -> OperatorRegistry:
    """Return the global variation operator registry (lazily initialized)."""
    return _get_registry()


def is_program_operator(key: str) -> bool:
    """Whether a program registered the operator with this name: a new one, or one that replaces that of VAMOS."""
    operator = _get_registry().get(key, None)
    return operator is not None and operator is not _vamos_operators.get(key.strip().lower())


def vamos_operator(key: str) -> object:
    """The operator of VAMOS with this name, also when a program has replaced it; ``KeyError`` without one."""
    _get_registry()
    return _vamos_operators[key.strip().lower()]


def replaces_vamos_operator(key: str) -> bool:
    """Whether a program registered another operator with a name of VAMOS."""
    return is_program_operator(key) and key.strip().lower() in _vamos_operators


def __getattr__(name: str) -> object:
    if name == "operator_registry":
        return _get_registry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
