"""Execute the notebooks from the first cell to the last (docs/dev/testing.md)."""

import os
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"
# INDEX.ipynb, outside the tier folders, has no code.
ALL = sorted(path.relative_to(NOTEBOOKS).as_posix() for path in NOTEBOOKS.glob("[0-9]_*/*.ipynb"))

# Notebooks that the README recommends and that take a few seconds. Pull requests run these; the
# nightly workflow runs the others, which are marked `slow`.
QUICK = (
    "0_basic/01_quickstart.ipynb",
    "0_basic/05_interactive_tutorial.ipynb",
    "0_basic/06_optuna_tuning_basics.ipynb",
    "1_intermediate/10_discrete_problems.ipynb",
    "1_intermediate/11_constrained_optimization.ipynb",
    "1_intermediate/15_mcdm.ipynb",
    "1_intermediate/16_interactive_explorer.ipynb",
    "2_advanced/27_operator_efficacy.ipynb",
)

# Reads the benchmark tables of the checkout, so it runs in its own folder. It writes nothing.
IN_ITS_FOLDER = ("2_advanced/30_paper_benchmarking.ipynb",)


def test_the_named_notebooks_exist() -> None:
    assert not {*QUICK, *IN_ITS_FOLDER} - set(ALL)


@pytest.mark.notebooks
@pytest.mark.examples
@pytest.mark.skipif(not os.environ.get("VAMOS_RUN_NOTEBOOK_TESTS"), reason="Set VAMOS_RUN_NOTEBOOK_TESTS=1 to execute the notebooks.")
@pytest.mark.parametrize("name", [name if name in QUICK else pytest.param(name, marks=pytest.mark.slow) for name in ALL])
def test_notebook_runs(name: str, tmp_path: Path) -> None:
    nbformat = pytest.importorskip("nbformat")
    preprocessors = pytest.importorskip("nbconvert.preprocessors")

    path = NOTEBOOKS / name
    notebook = nbformat.read(path, as_version=4)
    folder = path.parent if name in IN_ITS_FOLDER else tmp_path
    preprocessors.ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(notebook, {"metadata": {"path": str(folder)}})

    # A figure that Matplotlib cannot draw leaves an error in the cell's output, and the notebook goes on.
    errors = [
        f"cell {index}: {output.ename}: {output.evalue}"
        for index, cell in enumerate(notebook.cells)
        for output in cell.get("outputs", [])
        if output.output_type == "error"
    ]
    assert not errors
