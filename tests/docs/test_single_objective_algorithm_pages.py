"""The pages of the algorithms for one objective: their examples print what the page says, and their builders give the defaults."""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

import pytest

from vamos.algorithms import (
    CMAESConfig,
    CROConfig,
    CROSLConfig,
    DEConfig,
    GAConfig,
    ILSConfig,
    LSHADEConfig,
    PSOConfig,
    SAConfig,
    SHADEConfig,
    TabuConfig,
    VNSConfig,
)

PAGES = Path(__file__).resolve().parents[2] / "docs" / "algorithms"


def _python_blocks(name: str) -> list[str]:
    return re.findall(r"```python\n(.*?)\n```", (PAGES / f"{name}.md").read_text(encoding="utf-8"), re.DOTALL)


@pytest.mark.parametrize("name", ["de", "shade", "lshade", "cmaes", "pso", "ga", "cro", "crosl", "ils", "sa", "vns", "tabu"])
def test_the_example_prints_what_the_page_says(name: str) -> None:
    if name in ("ils", "sa", "vns", "tabu"):
        pytest.importorskip("numba")
    code = _python_blocks(name)[0]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, f"{name}.md", "exec"), {})

    expected = [comment.strip() for comment in re.findall(r"print\(.*\)\s+# (.*)", code)]
    assert len(expected) >= 3 and output.getvalue().split("\n")[:-1] == expected


def test_the_configuration_file_of_the_crosl_page_is_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from vamos.experiment.cli.main import main

    (block,) = re.findall(r"```yaml\n(.*?)\n```", (PAGES / "crosl.md").read_text(encoding="utf-8"), re.DOTALL)
    (tmp_path / "crosl.yaml").write_text(block, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", str(tmp_path / "crosl.yaml"), "--validate-config"])
    with contextlib.suppress(SystemExit):
        main()
    assert "Config OK." in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "default"),
    [
        ("de", DEConfig.default()),
        ("shade", SHADEConfig.default()),
        ("lshade", LSHADEConfig.default(n_var=30)),
        ("cmaes", CMAESConfig.default(n_var=30)),
        ("pso", PSOConfig.default()),
        ("ga", GAConfig.default(n_var=30)),
        ("cro", CROConfig.default(n_var=30)),
        ("crosl", CROSLConfig.default(n_var=30)),
        ("ils", ILSConfig("two_opt")),
        ("sa", SAConfig("two_opt")),
        ("vns", VNSConfig("two_opt")),
        ("tabu", TabuConfig("two_opt")),
    ],
)
def test_the_builder_gives_the_default_configuration(name: str, default: object) -> None:
    namespace: dict[str, object] = {}
    exec(compile(_python_blocks(name)[1], f"{name}.md", "exec"), namespace)

    assert namespace["config"] == default
