"""Check the executable GDE3 learning path."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

from vamos import OptimizationResult
from vamos.algorithms import GDE3Config

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "algorithms" / "gde3.md"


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
    # The 100 vectors of the population are mutually non-dominated, so the result is the whole population.
    np.testing.assert_array_equal(result.data["population"]["F"], result.F)
    assert result.data["population"]["X"].shape == (100, 30)


def test_tutorial_builder_is_the_default_configuration() -> None:
    namespace: dict[str, object] = {}
    exec(compile(_python_blocks()[1], str(PAGE), "exec"), namespace)

    config = namespace["config"]
    assert isinstance(config, GDE3Config)
    assert config == GDE3Config.default()
    assert (config.pop_size, config.cr, config.f) == (100, 0.5, 0.5)
