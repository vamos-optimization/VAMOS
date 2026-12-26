"""The processor model that ``environment.json`` records."""

from __future__ import annotations

import platform
import sys
from functools import lru_cache
from pathlib import Path

UNKNOWN = "unknown"
_LINUX_CPUINFO = "/proc/cpuinfo"


@lru_cache(maxsize=1)
def cpu_model() -> str:
    """The commercial name of the processor, as the operating system reports it, or ``"unknown"``.

    The time of a run depends on it, and a cluster can assign nodes with different processors to
    the same study. It is read without running any command, once per process.
    """
    try:
        if sys.platform == "win32":
            name = _windows_name()
        elif sys.platform == "darwin":
            name = _macos_name()
        else:
            name = linux_name(Path(_LINUX_CPUINFO))
    except (OSError, AttributeError, ValueError):
        # A missing file, registry key or system function leaves the model unknown; it never stops a save.
        name = ""
    return " ".join(name.split()) or UNKNOWN


def linux_name(cpuinfo: Path) -> str:
    """The first ``model name`` of ``/proc/cpuinfo``; empty on processors without one, such as most ARM ones."""
    with cpuinfo.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            key, separator, value = line.partition(":")
            if separator and key.strip() == "model name":
                return value
    return ""


def _windows_name() -> str:
    if sys.platform != "win32":
        return ""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
    except OSError:
        return platform.processor()


def _macos_name() -> str:
    import ctypes

    function = ctypes.CDLL(None).sysctlbyname
    name = b"machdep.cpu.brand_string"
    size = ctypes.c_size_t(0)
    if function(name, None, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0 or size.value == 0:
        return ""
    buffer = ctypes.create_string_buffer(size.value)
    if function(name, buffer, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return ""
    return buffer.value.decode("utf-8", errors="replace")


__all__ = ["cpu_model"]
