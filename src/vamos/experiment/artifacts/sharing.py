"""File operations that another process can hold up for a moment on Windows.

Windows refuses to replace or delete a file, or to rename the directory that holds it, while another process has the file
open: an antivirus or indexer scan of a file just written, or a reader of a study document. Such a hold lasts moments.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TypeVar

RETRY_SHARING_VIOLATIONS = os.name == "nt"
_ATTEMPTS = 20

_T = TypeVar("_T")


def retry_sharing_violation(operation: Callable[[], _T]) -> _T:
    """Run ``operation``, retrying a ``PermissionError`` on Windows for about 1.5 s.

    Elsewhere, and after the last attempt, the ``PermissionError`` propagates.
    """
    delay = 0.005
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            return operation()
        except PermissionError:
            if not RETRY_SHARING_VIOLATIONS or attempt == _ATTEMPTS:
                raise
            time.sleep(delay)
            delay = min(2.0 * delay, 0.1)
    raise AssertionError("unreachable: the last attempt returns or raises")


__all__ = ["RETRY_SHARING_VIOLATIONS", "retry_sharing_violation"]
