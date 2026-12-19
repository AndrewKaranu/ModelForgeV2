"""Load controller-owned recipe metadata without installing or running a local ML runtime."""

import os
import stat
import tomllib
from pathlib import Path

from .ssh_enrollment import _directory
from .training_contracts import ModelRecipe
from .worker_preflight import _runtime_id


def _read(root: Path, name: str, limit: int) -> bytes:
    with _directory(root) as directory:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.geteuid())
                    or info.st_mode & 0o022 or info.st_nlink != 1 or not 0 < info.st_size <= limit):
                raise ValueError("Unsafe recipe metadata")
            data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Recipe metadata exceeds its size limit")
    return data


def load_pinned_remote_recipes(root: Path) -> dict[str, ModelRecipe]:
    """Use only local metadata whose recipes match the trusted checkout's locked runtime."""
    lock = _read(root, "uv.lock", 2 * 1024 * 1024)
    packages = tomllib.loads(lock.decode())["package"]
    unsloth = next((row["version"] for row in packages if row["name"] == "unsloth"), None)
    if not isinstance(unsloth, str):
        raise ValueError("The recipe runtime must pin Unsloth")
    expected = _runtime_id(lock, unsloth)
    folder = root / "recipes"
    with _directory(folder) as directory:
        names = sorted(name for name in os.listdir(directory) if not name.startswith(".") and name.endswith(".json"))
    if not 0 < len(names) <= 64:
        raise ValueError("Choose a trusted runtime with at least one saved recipe")
    result = {}
    for name in names:
        recipe = ModelRecipe.model_validate_json(_read(folder, name, 64 * 1024))
        if recipe.recipe_id in result or recipe.runtime_id != expected:
            raise ValueError("The local recipes must match the locked remote worker runtime")
        result[recipe.recipe_id] = recipe
    return result
