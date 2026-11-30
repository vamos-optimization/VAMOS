"""``vamos.algorithms.read_vector_file`` and ``packaged_vector_files``: weight and reference vector files."""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from vamos.algorithms import moead_populations, packaged_vector_files, read_vector_file
from vamos.engine.algorithm.components.vector_files import read_weight_vectors
from vamos.exceptions import ConfigurationError
from vamos.resources import weight_path

_FILE = re.compile(r"W(\d+)D_(\d+)\.dat")


def _packaged() -> dict[int, set[int]]:
    found: dict[int, set[int]] = {}
    for entry in (resources.files("vamos.resources") / "weights").iterdir():
        if match := _FILE.fullmatch(entry.name):
            found.setdefault(int(match.group(1)), set()).add(int(match.group(2)))
    return found


def test_the_listing_is_every_packaged_file_of_that_number_of_objectives() -> None:
    packaged = _packaged()
    assert packaged.get(3, set()) >= {91, 100}
    for n_obj in range(1, 16):
        files = packaged_vector_files(n_obj)
        assert list(files) == sorted(packaged.get(n_obj, set())), n_obj
        for size, path in files.items():
            assert path == weight_path(f"W{n_obj}D_{size}.dat")
            assert path.name == f"W{n_obj}D_{size}.dat" and path.is_file()


@pytest.mark.parametrize("n_obj", sorted(_packaged()))
def test_every_packaged_file_holds_its_size_of_vectors(n_obj: int) -> None:
    for size, path in packaged_vector_files(n_obj).items():
        vectors = read_vector_file(path, n_obj)
        assert vectors.shape == (size, n_obj), path.name
        assert np.all(vectors >= 0.0) and np.allclose(vectors.sum(axis=1), 1.0, atol=1e-5)


def test_moead_runs_the_packaged_sizes() -> None:
    for n_obj in (3, 4, 8):
        sizes = packaged_vector_files(n_obj)
        assert set(sizes) <= set(moead_populations(n_obj, max_pop_size=max(sizes)))


def test_a_number_of_objectives_without_files_gives_an_empty_listing() -> None:
    assert 6 not in _packaged()
    assert packaged_vector_files(6) == {}


@pytest.mark.parametrize("n_obj", [0, -2, 3.0, True, "3"])
def test_the_number_of_objectives_must_be_a_positive_integer(n_obj: object) -> None:
    with pytest.raises(ConfigurationError, match="n_obj"):
        packaged_vector_files(n_obj)  # type: ignore[arg-type]


def test_read_vector_file_reads_as_a_run_reads(tmp_path: Path) -> None:
    file = tmp_path / "vectors.txt"
    file.write_text("1.0, 0.0\n0.5,0.5\n0.0 1.0\n", encoding="utf-8")

    vectors = read_vector_file(file, 2)

    assert np.array_equal(vectors, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    assert np.array_equal(read_vector_file(str(file), 2), vectors)
    assert np.array_equal(vectors, read_weight_vectors(str(file), 2))


def test_read_vector_file_rejects_what_a_run_rejects(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="does not exist"):
        read_vector_file(tmp_path / "missing.dat", 2)
    off_simplex = tmp_path / "off.txt"
    off_simplex.write_text("0.6 0.6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1"):
        read_vector_file(off_simplex, 2)
    with pytest.raises(ValueError, match="columns"):
        read_vector_file(packaged_vector_files(3)[100], 4)
