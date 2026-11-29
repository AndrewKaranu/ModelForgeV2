"""Checkpoint files, and the checks they must pass before training can resume from them.

Each checkpoint has its own folder, so its files can be deleted without affecting any others.
The database says which checkpoints are available. Their manifests are in the artifact store,
and are never deleted.

Only one controller uses these folders at a time. POSIX only.
"""

import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import BinaryIO, Literal

from .artifact_store import ArtifactIntegrityError
from .training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    can_resume,
)
from .worker_protocol import UnsafeFileError, copy_new, measure_files, open_worker_file, remove_folder, sync_directory


class CheckpointError(Exception):
    """Training can't start from this checkpoint. The user decides what to do next."""

    def __init__(self, code: Literal["checkpoint_invalid", "checkpoint_incompatible"], message: str):
        super().__init__(message)
        self.error = RunError(code=code, message=message, retryable=True)


def damaged_checkpoint() -> CheckpointError:
    return CheckpointError(
        "checkpoint_invalid",
        "This checkpoint is missing or damaged. Choose another checkpoint or start from the beginning.",
    )


def checkpoint_id(attempt_id: str, step: int) -> str:
    """Each attempt can save one checkpoint per step. This is also its folder's name."""
    return f"checkpoint_{attempt_id}_{step}"


_FOLDER = re.compile(r"\.?(checkpoint_([0-9a-f]{32})_[1-9][0-9]*)")


def matches(base: Path, name: str, files: tuple[ArtifactFile, ...], *, sync: bool = False) -> bool:
    """Whether a folder inside `base` has exactly these files, with no changes, extra files, or links.

    As in `measure_files`, `base` and every folder below it can't be links either.
    """
    try:
        found = measure_files(base, name, sync=sync)
    except (UnsafeFileError, FileNotFoundError, NotADirectoryError, ValueError):
        # A file name that a manifest can't contain raises ValueError.
        return False
    return {file.path: file for file in found} == {file.path: file for file in files}


def check_resume(manifest: CheckpointManifest, config: ResolvedSftConfig, runtime: RuntimeFingerprint) -> None:
    """Check that this exact config, training dataset, and runtime can resume from a checkpoint."""
    if not can_resume(manifest, config, runtime):
        raise CheckpointError(
            "checkpoint_incompatible",
            "This checkpoint doesn't match the run's saved config or the worker's runtime. "
            "Use the original runtime, choose another checkpoint, or start from the beginning.",
        )


class CheckpointStore:
    def __init__(self, root: Path):
        self.root = root / "checkpoints"

    def _draft(self, name: str) -> Path:
        return self.root / f".{name}"

    def publish(self, manifest: CheckpointManifest, open_file: Callable[[ArtifactFile], BinaryIO]) -> None:
        """Copy and check a checkpoint's files before it's saved in the database.

        The folder appears only once it's complete and on disk. It's a copy, so the worker can't
        change it. If an earlier controller stopped before saving the checkpoint, its folder is
        used only if it passes the same checks. The caller must check the manifest's ID first.
        """
        name = manifest.checkpoint_id
        folder, draft = self.root / name, self._draft(name)
        if self.root.is_symlink():
            # Old checkpoints are never deleted through a link, so don't save new ones there.
            raise OSError("The checkpoints folder can't be a link")
        if os.path.lexists(folder):
            if not matches(self.root, name, manifest.files, sync=True):
                raise ArtifactIntegrityError("The stored checkpoint doesn't match its manifest")
            return
        self.root.mkdir(mode=0o700, exist_ok=True)
        sync_directory(self.root.parent)
        # A stopped controller can leave a partial draft. Nothing has used it.
        remove_folder(self.root, draft.name)
        try:
            draft.mkdir(mode=0o700)
            for file in manifest.files:
                with open_file(file) as source:
                    copy_new(source, draft / file.path)
            if not matches(self.root, draft.name, manifest.files, sync=True):
                raise ArtifactIntegrityError("The copied checkpoint doesn't match its manifest")
            os.rename(draft, folder)
        except BaseException:
            # If the disk is full, training needs this space.
            remove_folder(self.root, draft.name)
            raise
        sync_directory(self.root)

    def check(self, manifest: CheckpointManifest) -> None:
        """Check a stored checkpoint's exact file list and every checksum."""
        if self.root.is_symlink():
            raise CheckpointError(
                "checkpoint_invalid",
                "The checkpoints folder is a link, so this checkpoint can't be used. "
                "Replace the link with the real folder, then retry.",
            )
        if not matches(self.root, manifest.checkpoint_id, manifest.files):
            raise damaged_checkpoint()

    def open(self, manifest: CheckpointManifest, file: ArtifactFile) -> BinaryIO:
        """Open a file to copy it, after `check`. The worker checks its copy before using it."""
        return open_worker_file(self.root, f"{manifest.checkpoint_id}/{file.path}")

    def saved(self) -> Mapping[str, str]:
        """Every checkpoint with files, including unfinished copies, and the attempt that made it.

        Folders with other names aren't included, so they're never deleted.
        """
        try:
            names = os.listdir(self.root)
        except FileNotFoundError:
            return {}
        return {match[1]: match[2] for name in names if (match := _FOLDER.fullmatch(name))}

    def remove(self, name: str) -> None:
        """Delete a checkpoint's files, without following links. A failure can be retried later."""
        for folder in (self.root / name, self._draft(name)):
            remove_folder(self.root, folder.name)
