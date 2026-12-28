"""Plain text in LaTeX tables."""

from __future__ import annotations

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text: str) -> str:
    """``text`` with the characters that LaTeX reads as commands escaped, such as the ``_`` of ``ZDT_small``."""
    return "".join(_LATEX_ESCAPES.get(char, char) for char in text)


__all__ = ["latex_escape"]
