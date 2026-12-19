"""Import-safe opt-in for the Linux-only runtime installer."""

import platform
import sys
from collections.abc import Mapping
from pathlib import Path

APPLY_CONFIG_ENV = "MODELFORGE_RUNTIME_APPLY_CONFIG"
DESCRIPTOR_PIN_ENV = "MODELFORGE_RUNTIME_DESCRIPTOR_SHA256"


class RuntimeConfigError(RuntimeError):
    """A fixed operator-facing refusal that never echoes the configured values."""


def read_runtime_config(environ: Mapping[str, str], data_dir: Path):
    configured, pin = environ.get(APPLY_CONFIG_ENV), environ.get(DESCRIPTOR_PIN_ENV)
    if not configured and not pin:
        return None
    if not configured or not pin:
        raise RuntimeConfigError(f"Set both {APPLY_CONFIG_ENV} and the independently obtained {DESCRIPTOR_PIN_ENV}, or neither.")
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeConfigError("Browser Apply requires Linux x86-64 (including supported WSL2).")
    from .runtime_apply_config import read_runtime_config as load

    return load(configured, pin, data_dir)
