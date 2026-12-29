"""The pages of the published documentation that error messages point to.

An installation has no ``docs`` directory, so a message gives the address of the page.
"""

from __future__ import annotations

ALGORITHMS_PAGE = "https://vamos-optimization.org/reference/algorithms/"
PROBLEMS_PAGE = "https://vamos-optimization.org/reference/problems/"
CLI_PAGE = "https://vamos-optimization.org/guide/cli/"
TROUBLESHOOTING_PAGE = "https://vamos-optimization.org/guide/troubleshooting/"


def documentation_hint(page: str) -> str:
    """Where to read on: the page on the subject and the troubleshooting guide. No full stop follows an address."""
    return f"Docs: {page} Troubleshooting: {TROUBLESHOOTING_PAGE}"


__all__ = ["ALGORITHMS_PAGE", "CLI_PAGE", "PROBLEMS_PAGE", "TROUBLESHOOTING_PAGE", "documentation_hint"]
