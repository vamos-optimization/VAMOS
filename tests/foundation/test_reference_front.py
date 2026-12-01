"""``vamos.problems.reference_front``: a registered problem's reference front, its points and their file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vamos.exceptions import ConfigurationError, InvalidProblemError
from vamos.foundation.problem.resolver import resolve_reference_front_path
from vamos.problems import REFERENCE_FRONT_SOURCES, ReferenceFront, reference_front


@pytest.fixture(autouse=True)
def _packaged_fronts_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Only the packaged fronts: no override directory and no downloaded fronts of this machine.
    monkeypatch.delenv("VAMOS_REFERENCE_FRONTS_DIR", raising=False)
    monkeypatch.setenv("VAMOS_DATA_DIR", str(tmp_path / "data"))


def _front(name: str, n_obj: int | None = None, source: str = "vamos") -> ReferenceFront:
    front = reference_front(name, n_obj, source=source)
    assert front is not None, (name, n_obj, source)
    return front


def _check(front: ReferenceFront, n_obj: int, file: str, source: str = "vamos") -> None:
    assert front.points.ndim == 2 and front.points.shape[1] == n_obj and front.points.shape[0] > 0
    assert front.points.dtype == np.float64 and np.isfinite(front.points).all()
    assert front.source == source
    assert front.file.name.lower() == file
    assert front.file.is_file()


@pytest.mark.parametrize("name", ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"])
def test_zdt_fronts_have_two_objectives(name: str) -> None:
    _check(_front(name), 2, f"{name}.csv")
    _check(_front(name, 2), 2, f"{name}.csv")


@pytest.mark.parametrize("name", ["dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz7"])
@pytest.mark.parametrize("n_obj", [2, 3, 4, 6, 8])
def test_dtlz_fronts_with_two_to_eight_objectives(name: str, n_obj: int) -> None:
    if n_obj == 3:
        file = f"{name}.csv"
    elif n_obj == 2 or name not in ("dtlz3", "dtlz4"):
        file = f"{name}.{n_obj}d.csv"
    else:  # DTLZ3 and DTLZ4 share DTLZ2's front, which VAMOS samples once.
        file = f"dtlz2.{n_obj}d.csv"
    _check(_front(name, n_obj), n_obj, file)


@pytest.mark.parametrize("name", ["dtlz5", "dtlz6"])
def test_dtlz5_and_dtlz6_have_fronts_with_two_and_three_objectives_only(name: str) -> None:
    _check(_front(name, 2), 2, f"{name}.2d.csv")
    _check(_front(name, 3), 3, f"{name}.csv")
    for n_obj in (4, 6, 8):
        assert reference_front(name, n_obj) is None


def test_the_default_number_of_objectives_is_the_problems() -> None:
    _check(_front("dtlz2"), 3, "dtlz2.csv")


@pytest.mark.parametrize("name", ["idtlz1", "idtlz2"])
def test_idtlz_fronts(name: str) -> None:
    _check(_front(name, 2), 2, f"{name}.2d.csv")
    _check(_front(name, 3), 3, f"{name}.3d.csv")
    _check(_front(name), 3, f"{name}.3d.csv")
    assert reference_front(name, 4) is None


@pytest.mark.parametrize("name", ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"])
def test_jmetal_zdt_fronts(name: str) -> None:
    _check(_front(name, source="jmetal"), 2, f"jmetal-{name}.csv", source="jmetal")


@pytest.mark.parametrize("name", ["dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6", "dtlz7"])
@pytest.mark.parametrize("n_obj", [2, 3])
def test_jmetal_dtlz_fronts_with_two_and_three_objectives(name: str, n_obj: int) -> None:
    # jMetal ships its DTLZ2 file under the names of DTLZ3 and DTLZ4; VAMOS packages it once.
    base = "dtlz2" if name in ("dtlz3", "dtlz4") else name
    _check(_front(name, n_obj, source="jmetal"), n_obj, f"jmetal-{base}.{n_obj}d.csv", source="jmetal")
    assert reference_front(name, 4, source="jmetal") is None


def test_one_source_never_stands_in_for_the_other() -> None:
    assert reference_front("zdt5", source="jmetal") is None
    assert reference_front("zdt5") is not None


@pytest.mark.parametrize(("name", "n_obj"), [("tsp6", None), ("wfg1", None), ("zdt1", 3)])
def test_none_without_a_front_of_that_number_of_objectives(name: str, n_obj: int | None) -> None:
    # TSP has no front; WFG's samples have two objectives, not its default three; ZDT1 has two.
    assert reference_front(name, n_obj) is None


def test_the_points_are_those_of_the_file_and_read_only() -> None:
    front = _front("dtlz2", 4)

    assert str(front.file) == resolve_reference_front_path("dtlz2", None, 4)
    assert np.array_equal(front.points, np.loadtxt(front.file, delimiter=",", ndmin=2))
    with pytest.raises(ValueError):
        front.points[0, 0] = 1.0
    assert REFERENCE_FRONT_SOURCES == ("vamos", "jmetal")


def test_invalid_arguments() -> None:
    with pytest.raises(InvalidProblemError) as raised:
        reference_front("zdt99")
    assert isinstance(raised.value, KeyError)
    for n_obj in (0, -1, 2.0, True):
        with pytest.raises(ConfigurationError, match="n_obj"):
            reference_front("dtlz2", n_obj)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="source"):
        reference_front("zdt1", source="pymoo")


@pytest.mark.parametrize(("name", "file"), [("zdt1", "ZDT1.csv"), ("zdt5", "ZDT5.csv"), ("zdt2", "zdt2.csv"), ("ZDT2", "zdt2.csv")])
def test_file_is_the_packaged_name_on_every_filesystem(name: str, file: str) -> None:
    # Development after 1.5.3: a case-insensitive filesystem (Windows, macOS) answered with the name asked for,
    # zdt1.csv, where Linux gave ZDT1.csv, so the file named a front differently on each platform.
    assert Path(str(resolve_reference_front_path(name, None))).name == file
    if name.islower():
        assert _front(name).file.name == file
