"""Check the executable PESA-II learning path."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

from vamos import OptimizationResult
from vamos.algorithms import PESA2Config

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "algorithms" / "pesa2.md"


def _python_blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)\n```", PAGE.read_text(encoding="utf-8"), re.DOTALL)


def test_tutorial_example_prints_what_the_page_says() -> None:
    code = _python_blocks()[0]
    namespace: dict[str, object] = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, str(PAGE), "exec"), namespace)

    expected = [comment.strip() for comment in re.findall(r"print\(.*\)\s+# (.*)", code)]
    assert output.getvalue().split("\n")[:-1] == expected
    result = namespace["result"]
    assert isinstance(result, OptimizationResult)
    np.testing.assert_array_equal(result.data["population"]["F"], result.F)
    assert result.data["internal_population"]["X"].shape == (10, 30)


def test_tutorial_builder_is_the_default_configuration() -> None:
    namespace: dict[str, object] = {}
    exec(compile(_python_blocks()[1], str(PAGE), "exec"), namespace)

    config = namespace["config"]
    assert isinstance(config, PESA2Config)
    assert (config.pop_size, config.internal_population_size, config.bisections) == (100, 10, 5)
    assert config.crossover == ("sbx", {"prob": 0.7, "eta": 20.0})
    assert config.mutation == ("pm", {"prob": "1/n", "eta": 20.0})
