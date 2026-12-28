"""The external archive of a checkpoint: what it saves, and how a resumed run takes it back."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vamos.foundation.exceptions import ConfigurationError

from .config import ExternalArchiveConfig
from .factory import ArchiveManager, setup_archive

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend

# Entry of a checkpoint's ``extra`` with the generator of an archive whose pruning is random.
_RNG_STATE_KEY = "archive_rng_state"


@dataclass(frozen=True)
class SavedArchive:
    """The external archive that a checkpoint holds.

    ``rng_state`` is the state of the generator of ``ref_dirs`` pruning. It is ``None`` with the other
    prunings, and in the checkpoints of VAMOS 1.6.0 and earlier: the generator then starts from its seed.
    """

    X: np.ndarray[Any, Any]
    F: np.ndarray[Any, Any]
    G: np.ndarray[Any, Any] | None
    rng_state: Any = None


def saved_archive(checkpoint: Mapping[str, Any]) -> SavedArchive | None:
    """The archive of ``checkpoint``, or ``None`` when its run kept none."""
    X, F, G = (checkpoint.get(key) for key in ("archive_X", "archive_F", "archive_G"))
    if X is None or F is None:
        return None
    extra = checkpoint.get("extra")
    rng_state = extra.get(_RNG_STATE_KEY) if isinstance(extra, Mapping) else None
    return SavedArchive(np.asarray(X), np.asarray(F), None if G is None else np.asarray(G), rng_state)


def archive_checkpoint_extra(manager: ArchiveManager | None) -> dict[str, Any]:
    """The entries that a checkpoint's ``extra`` needs, besides the contents, to continue the archive exactly."""
    from vamos.engine.algorithm.components.archive import ReferenceDirectionsArchive

    return {_RNG_STATE_KEY: manager.random_state()} if isinstance(manager, ReferenceDirectionsArchive) else {}


def resume_archive(
    kernel: KernelBackend,
    X: np.ndarray[Any, Any],
    F: np.ndarray[Any, Any],
    n_var: int,
    n_obj: int,
    dtype: np.dtype[Any],
    ext_cfg: ExternalArchiveConfig | None,
    G: np.ndarray[Any, Any] | None,
    saved: SavedArchive | None,
    *,
    algorithm: str,
) -> tuple[np.ndarray[Any, Any] | None, np.ndarray[Any, Any] | None, ArchiveManager | None]:
    """Set up the external archive of a run that starts with the evaluated rows ``X``, ``F`` and ``G``.

    Without ``saved`` this is :func:`setup_archive`: the archive starts from those rows. With it, the
    archive starts from the saved contents alone. The run that saved them had already offered it that
    population: offering it again puts the population's rows first and, when the archive prunes, can
    bring back solutions that it had discarded.
    """
    from vamos.engine.algorithm.components.archive import ReferenceDirectionsArchive

    if saved is None or ext_cfg is None:
        return setup_archive(kernel, X, F, n_var, n_obj, dtype, ext_cfg, G)
    if saved.G is None and G is not None and saved.F.shape[0]:
        raise ConfigurationError(
            f"Cannot resume {algorithm} from the checkpoint: its archive has no constraint values (archive_G).",
            suggestion="Resume from a checkpoint saved by this version, or omit checkpoint.",
        )
    _, _, manager = setup_archive(kernel, X[:0], F[:0], n_var, n_obj, dtype, ext_cfg, None if G is None else G[:0])
    assert manager is not None
    try:
        archive_X, archive_F = manager.update(saved.X, saved.F, saved.G if G is not None else None)
        if saved.rng_state is not None and isinstance(manager, ReferenceDirectionsArchive):
            manager.restore_random_state(saved.rng_state)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Cannot restore the {algorithm} archive from the checkpoint: {exc}") from exc
    return archive_X, archive_F, manager


__all__ = ["SavedArchive", "archive_checkpoint_extra", "resume_archive", "saved_archive"]
