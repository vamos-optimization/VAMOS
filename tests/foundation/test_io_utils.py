"""A folder that the user names stays inside the output folder."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vamos.exceptions import ConfigurationError
from vamos.foundation.core import io_utils
from vamos.foundation.core.io_utils import folder_inside


@pytest.mark.parametrize("name", ["a", "a/b", "a/../b", "..a", "a..", "run 1", "."])
def test_a_name_inside_the_root_is_the_folder_as_given(name: str, tmp_path: Path) -> None:
    assert folder_inside(tmp_path, name, what="Name") == tmp_path / name


def test_the_root_can_be_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert folder_inside("out", "a", what="Name") == Path("out/a")
    assert folder_inside(".", "a", what="Name") == Path("a")
    with pytest.raises(ConfigurationError, match="outside the output folder"):
        folder_inside(".", "../a", what="Name")


@pytest.mark.parametrize("name", ["..", "../a", "a/../../b", "../out-2/a", "/a"])
def test_a_name_that_leads_outside_the_root_is_refused(name: str, tmp_path: Path) -> None:
    root = tmp_path / "out"

    with pytest.raises(ConfigurationError) as caught:
        folder_inside(root, name, what="Name")

    assert caught.value.message.startswith(f"Name {name!r} leads to ")
    assert caught.value.message.endswith(f"outside the output folder {root}.")
    assert "stays inside" in str(caught.value.suggestion)
    assert not root.exists()


def test_a_name_with_a_null_character_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="has a character that the name of a folder cannot have"):
        folder_inside(tmp_path, "a\0b", what="Name")


@pytest.mark.parametrize("name", ["a?", "a*b", "x/a:b", 'a"', "a|b", "<a>", "a\tb"])
def test_windows_refuses_the_characters_that_it_does_not_allow_in_a_folder(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io_utils, "_WINDOWS", True)
    with pytest.raises(ConfigurationError, match="has a character that the name of a folder cannot have"):
        folder_inside(tmp_path, name, what="Name")

    monkeypatch.setattr(io_utils, "_WINDOWS", False)
    assert folder_inside(tmp_path, name, what="Name") == tmp_path / name


@pytest.mark.skipif(os.name != "nt", reason="drives and backslashes are Windows paths")
@pytest.mark.parametrize("name", ["Q:/a", "a:b", "..\\a", "C:\\", "\\\\server\\share\\a"])
def test_windows_refuses_drives_and_backslashes_that_lead_outside(name: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="outside the output folder"):
        folder_inside(tmp_path, name, what="Name")
