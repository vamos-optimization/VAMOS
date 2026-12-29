"""SMPSO configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from vamos.engine.algorithm.components.constraint_handling import PAIRWISE_TECHNIQUES, TechniqueParameter
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.operators.policies.operator_options import POLYNOMIAL_MUTATION_OPTIONS
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    LiveCallbackMode,
    ResultMode,
    _build_external_archive_config,
    _ConfigBuilderState,
    _ConstraintHandlingBuilder,
    _ConstraintModeBuilder,
    _encoding_operators,
    _InitializerBuilder,
    _MutationBuilder,
    _PopSizeBuilder,
    _RepairBuilder,
    _require_fields,
    _ResultArchiveBuilder,
    _SerializableConfig,
    _TrackGenealogyBuilder,
)
from .types import RepairConfigValue
from .validation import OwnOperatorTables

#: The mutations of SMPSO: the first two for real variables and the others for mixed ones.
_MUTATIONS = ("pm", "polynomial", "mixed", "gaussian")
_NO_REPAIR = ("none", "off", "disabled")


@dataclass(frozen=True)
class SMPSOConfig(_SerializableConfig):
    _own_operators: ClassVar[OwnOperatorTables] = {
        "mutation": dict.fromkeys(_MUTATIONS[:2], POLYNOMIAL_MUTATION_OPTIONS),
        "repair": dict.fromkeys(_NO_REPAIR),
    }
    pop_size: int
    archive_size: int  # Internal archive (part of SMPSO algorithm)
    mutation: tuple[str, dict[str, Any]]
    inertia: float = 0.1
    c1: float = 1.5
    c2: float = 1.5
    vmax_fraction: float = 0.5
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    track_genealogy: bool = False
    result_mode: ResultMode | None = None
    external_archive: ExternalArchiveConfig | None = None
    # Fields added after 1.0 go last, so that the constructor keeps the positions of its parameters.
    constraint_handling: tuple[str, dict[str, TechniqueParameter]] | None = None
    live_callback_mode: LiveCallbackMode = "population"
    #: The techniques that judge the violation of a single solution, the only ones this algorithm takes.
    constraint_handling_techniques: ClassVar[tuple[str, ...]] = PAIRWISE_TECHNIQUES

    def __post_init__(self) -> None:
        super().__post_init__()
        method = self.mutation[0] if isinstance(self.mutation, tuple) else self.mutation
        if not isinstance(method, str) or method.strip().lower() not in _MUTATIONS:
            raise ConfigurationError(
                f"SMPSO's mutation must be 'pm' (or 'polynomial') for real variables, or 'mixed' (or 'gaussian') for mixed ones; got {method!r}."
            )

    @classmethod
    def default(
        cls,
        pop_size: int | None = None,
        n_var: int | None = None,
        encoding: EncodingLike | None = None,
    ) -> SMPSOConfig:
        """Create a default SMPSO configuration.

        ``pop_size=None`` means 100. A mixed ``encoding`` takes its mutation from
        the shared encoding table; SMPSO supports real and mixed encodings. Any other
        keeps the real-coded mutation, and the run rejects the problem.
        """
        mut_prob = 1.0 / n_var if n_var else 0.1
        size = DEFAULT_POP_SIZE if pop_size is None else pop_size
        table: EncodingLike = "mixed" if encoding is not None and normalize_encoding(encoding) == "mixed" else "real"
        _, mutation = _encoding_operators(table, mut_prob, real=(("sbx", {}), ("polynomial", {"prob": mut_prob, "eta": 20.0})))
        return cls.builder().pop_size(size).archive_size(size).mutation(mutation[0], **mutation[1]).build()

    @classmethod
    def builder(cls) -> _SMPSOConfigBuilder:
        return _SMPSOConfigBuilder()


class _SMPSOConfigBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _MutationBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintHandlingBuilder,
    _ConstraintModeBuilder,
    _TrackGenealogyBuilder,
    _ResultArchiveBuilder,
):
    """Declarative configuration holder for SMPSO settings."""

    def archive_size(self, value: int) -> _SMPSOConfigBuilder:
        self._cfg["archive_size"] = value
        return self

    def inertia(self, value: float) -> _SMPSOConfigBuilder:
        """Fixed weight of a particle's previous velocity in the velocity update (default 0.1)."""
        self._cfg["inertia"] = value
        return self

    def c1(self, value: float) -> _SMPSOConfigBuilder:
        """Lower bound of the personal-best coefficient (default 1.5).

        At every step each particle draws its coefficient from U[value, value + 1], as jMetal does.
        When the two drawn coefficients add up to more than 4, the constriction coefficient scales the
        velocity.
        """
        self._cfg["c1"] = value
        return self

    def c2(self, value: float) -> _SMPSOConfigBuilder:
        """Lower bound of the leader coefficient (default 1.5), drawn like ``c1`` from U[value, value + 1]."""
        self._cfg["c2"] = value
        return self

    def vmax_fraction(self, value: float) -> _SMPSOConfigBuilder:
        self._cfg["vmax_fraction"] = value
        return self

    def external_archive(self, capacity: int | None = None, **kwargs: Any) -> _SMPSOConfigBuilder:
        """Configure an external archive for result storage.

        Note
        ----
        This is separate from ``archive_size``, which controls the internal SMPSO archive.

        Parameters
        ----------
        capacity
            Maximum number of solutions. ``None`` means unbounded.
        **kwargs
            Forwarded to :class:`ExternalArchiveConfig`.
        """
        self._cfg["external_archive"] = _build_external_archive_config(capacity, kwargs)
        self._cfg.setdefault("result_mode", "non_dominated")
        return self

    def build(self) -> SMPSOConfig:
        _require_fields(
            self._cfg,
            ("pop_size", "archive_size", "mutation"),
            "SMPSO",
        )
        return SMPSOConfig(
            pop_size=self._cfg["pop_size"],
            archive_size=self._cfg["archive_size"],
            mutation=self._cfg["mutation"],
            inertia=float(self._cfg.get("inertia", 0.1)),
            c1=float(self._cfg.get("c1", 1.5)),
            c2=float(self._cfg.get("c2", 1.5)),
            vmax_fraction=float(self._cfg.get("vmax_fraction", 0.5)),
            repair=self._cfg.get("repair", "auto"),
            initializer=self._cfg.get("initializer"),
            constraint_mode=self._cfg.get("constraint_mode", "feasibility"),
            constraint_handling=self._cfg.get("constraint_handling"),
            track_genealogy=bool(self._cfg.get("track_genealogy", False)),
            result_mode=self._cfg.get("result_mode", "non_dominated"),
            external_archive=self._cfg.get("external_archive"),
            live_callback_mode=self._cfg.get("live_callback_mode", "population"),
        )
