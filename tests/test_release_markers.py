from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.release_markers import left_to_resolve, replace_markers, run


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Development after 1.6.0:** new.", "**VAMOS 2.0.0:** new."),
        ("| CRO (development after 1.6.0) |", "| CRO (VAMOS 2.0.0) |"),
        ("run: the development version after VAMOS 1.6.0, NumPy", "run: VAMOS 2.0.0, NumPy"),
        ("not install. **Development\r\n  after 1.6.0:** without", "not install. **VAMOS\r\n  2.0.0:** without"),
        ("# decisions. Development after\n# 1.6.0: new.", "# decisions. VAMOS\n# 2.0.0: new."),
        ("Development after 1.6.01, 1.6.0.1 and 1.5.0.", "Development after 1.6.01, 1.6.0.1 and 1.5.0."),
    ],
)
def test_a_marker_becomes_the_new_version_once(text: str, expected: str) -> None:
    changed, count = replace_markers(text, "1.6.0", "2.0.0")
    assert (changed, count) == (expected, int(text != expected))
    assert replace_markers(changed, "1.6.0", "2.0.0") == (expected, 0)
    assert left_to_resolve(changed, "1.6.0", "2.0.0") == []


def test_what_no_rule_replaces_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    page = tmp_path / "page.md"
    page.write_bytes(b"**Development after 1.6.0:** new.\r\nAfter VAMOS 1.6.0, other.\r\n<!-- PENDING 2.0.0: CRO -->\r\n")
    (tmp_path / "figure.png").write_bytes(b"\x89PNG\xff Development after 1.6.0")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    before = page.read_bytes()
    assert run(tmp_path, "1.6.0", "2.0.0", write=False) == 3
    assert page.read_bytes() == before
    capsys.readouterr()
    assert run(tmp_path, "1.6.0", "2.0.0", write=True) == 2
    report = capsys.readouterr().out
    assert "page.md:2: After VAMOS 1.6.0, other." in report and "page.md:3: <!-- PENDING 2.0.0: CRO -->" in report
    assert page.read_bytes() == before.replace(b"Development after 1.6.0", b"VAMOS 2.0.0")
    assert run(tmp_path, "1.6.0", "2.0.0", write=True) == 2
    assert page.read_bytes() == before.replace(b"Development after 1.6.0", b"VAMOS 2.0.0")
