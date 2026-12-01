"""Reading a weight- or reference-vector file that repeats vectors warns.

jMetal's ``W8D_156.dat`` and ``W10D_275.dat``, which VAMOS ships as jMetal distributes them, are the union of the
Das-Dennis lattices of 3 and 2 divisions, both on the boundary of the simplex, so their axes appear twice: 148 and
265 of their rows are distinct. A repeated vector is a niche that never gets an individual of its own.
"""

from __future__ import annotations

import warnings
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import CTAEAConfig, MOEADConfig, NSGAIIIConfig, PPSConfig, RVEAConfig
from vamos.engine.algorithm.components.weight_vectors import read_weight_vectors
from vamos.resources import weight_path

REPEATING = {"W8D_156.dat": (8, 156, 148), "W10D_275.dat": (10, 275, 265)}


def _packaged_files() -> list[str]:
    weights = resources.files("vamos.resources") / "weights"
    return sorted(entry.name for entry in weights.iterdir() if entry.name.endswith(".dat"))


def _n_obj(name: str) -> int:
    return int(name[1 : name.index("D")])


@pytest.mark.parametrize("name", sorted(REPEATING))
def test_reading_a_jmetal_file_that_repeats_vectors_warns(name: str) -> None:
    n_obj, count, distinct = REPEATING[name]

    with pytest.warns(RuntimeWarning, match=rf"repeats {count - distinct} of its {count} vectors, {distinct} distinct"):
        vectors = read_weight_vectors(str(weight_path(name)), n_obj)

    # The file is still read as it is: the warning changes no vector.
    np.testing.assert_array_equal(vectors, np.maximum(np.loadtxt(weight_path(name)), 0.0))


def test_the_other_packaged_files_read_without_a_warning() -> None:
    names = [name for name in _packaged_files() if name not in REPEATING]

    assert len(names) == 29
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read_weight_vectors(str(weight_path(name)), _n_obj(name))


def test_a_row_within_the_rounding_of_an_earlier_row_repeats_it(tmp_path: Path) -> None:
    # Rounding of the file (1e-5) is the reader's tolerance: the fifth row is the fourth written with fewer digits,
    # the sixth is another vector 1e-4 away from both.
    rows = ["1 0 0", "0 1 0", "0 0 1", "0.3333333333 0.3333333333 0.3333333334", "0.333334 0.333333 0.333333", "0.3334 0.3333 0.3333"]
    file = tmp_path / "near.dat"
    file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with pytest.warns(RuntimeWarning, match=r"repeats 1 of its 6 vectors, 5 distinct"):
        read_weight_vectors(str(file), 3)


def test_a_file_whose_rows_differ_reads_without_a_warning(tmp_path: Path) -> None:
    file = tmp_path / "distinct.dat"
    file.write_text("1 0 0\n0 1 0\n0 0 1\n0.3334 0.3333 0.3333\n", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_weight_vectors(str(file), 3)


def _config(algorithm: str, pop_size: int, source: dict[str, Any]) -> Any:
    if algorithm == "moead":
        builder: Any = MOEADConfig.builder().neighbor_size(20).delta(0.9).replace_limit(2).aggregation("tchebycheff")
        builder = builder.crossover("sbx", prob=0.9, eta=20.0).weight_vectors(**source)
    elif algorithm == "pps":
        builder = PPSConfig.builder().neighbor_size(20).crossover("de", cr=1.0, f=0.5).weight_vectors(**source)
    elif algorithm == "nsgaiii":
        builder = NSGAIIIConfig.builder().crossover("sbx", prob=0.9, eta=30.0).selection("tournament").reference_directions(**source)
    elif algorithm == "rvea":
        builder = RVEAConfig.builder().reference_vectors(**source).alpha(2.0).adapt_freq(0.1).crossover("sbx", prob=0.9, eta=30.0)
    else:
        builder = CTAEAConfig.builder().crossover("sbx", prob=1.0, eta=20.0).weight_vectors(**source)
    return builder.pop_size(pop_size).mutation("pm", prob="1/n", eta=20.0).build()


@pytest.mark.parametrize("algorithm", ["moead", "nsgaiii", "rvea", "pps", "ctaea"])
def test_a_run_given_w8d_156_by_path_warns(algorithm: str) -> None:
    config = _config(algorithm, 156, {"path": str(weight_path("W8D_156.dat"))})

    with pytest.warns(RuntimeWarning, match=r"W8D_156\.dat' repeats 8 of its 156 vectors, 148 distinct"):
        vamos.optimize("dtlz2", algorithm=algorithm, algorithm_config=config, n_obj=8, max_evaluations=312, seed=1, engine="numpy")


def test_a_run_given_the_packaged_directory_warns_for_w10d_275() -> None:
    config = _config("rvea", 275, {"path": str(weight_path("W10D_275.dat").parent)})

    with pytest.warns(RuntimeWarning, match=r"W10D_275\.dat' repeats 10 of its 275 vectors, 265 distinct"):
        vamos.optimize("dtlz2", algorithm="rvea", algorithm_config=config, n_obj=10, max_evaluations=550, seed=1, engine="numpy")


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
def test_a_run_without_weight_options_that_takes_the_packaged_w8d_156_warns(algorithm: str) -> None:
    # Eight objectives and 156 individuals have no Das-Dennis lattice, so MOEA/D's weights are the packaged file.
    with pytest.warns(RuntimeWarning, match=r"W8D_156\.dat' repeats 8 of its 156 vectors, 148 distinct"):
        vamos.optimize("dtlz2", algorithm=algorithm, pop_size=156, n_obj=8, max_evaluations=312, seed=1, engine="numpy")
