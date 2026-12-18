"""The portable, versioned archive for one published training artifact."""

import io
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest, sha256
from os import fstat
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, Literal
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from pydantic import ValidationError

from .artifact_store import ArtifactStore
from .dataset_contracts import ArtifactRef, _Contract
from .run_contracts import RunAttempt
from .training_contracts import ADAPTER_FILES, BaseModelRef, ModelArtifactManifest
from .worker_protocol import MODEL, MODEL_MANIFEST, UnsafeFileError, open_worker_file

_BLOCK_SIZE = 1024 * 1024
_METADATA_LIMIT = 1024 * 1024
_INDEX = "export.json"
_README = "README.md"
_REQUIRED_MODEL_FILES = ADAPTER_FILES | {"tokenizer.json", "tokenizer_config.json"}
_MODEL_FILES = _REQUIRED_MODEL_FILES | {"chat_template.jinja", "special_tokens_map.json"}
_MODEL_CONFIGS = {"adapter_config.json", "tokenizer_config.json"}
_TOKENIZER_PATHS = {"tokenizer_file", "vocab_file", "merges_file", "special_tokens_map_file", "added_tokens_file"}
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_GUIDE = """# ModelForge LoRA adapter export

The exact base repository and immutable revision are in
`model.manifest.json` under `resolved_config.recipe.base_model`.
Use that base explicitly when loading the adapter in `model/`.

`export.json` records the checksum and size of the original published model
manifest. The manifest records model file checksums, training and validation
dataset version references, resolved recipe and settings, runtime, final
training metrics, and publication reload evidence.

With the matching ModelForge Unsloth runtime and pinned base already cached,
run this command from `runtimes/unsloth`:

    uv run --locked --offline python -m check_export /path/to/download.zip

The checker verifies archive integrity and the recorded worker fingerprint
and precision. It loads the cached base and saved adapter, generates from
the fixed production verification prompt, and compares the resulting prompt
and output hashes with the publication record.
"""


class ExportArtifactError(ValueError):
    """The published model cannot be packed or the package cannot be read."""


class ExportIndex(_Contract):
    schema_version: Literal[1]
    model_manifest: ArtifactRef


def _copy_checked(source: BinaryIO, target: BinaryIO, expected: ArtifactRef) -> None:
    """Verify the exact bytes being copied, including changes during the copy."""
    digest = sha256()
    remaining = expected.size_bytes
    while remaining and (block := source.read(min(remaining, _BLOCK_SIZE))):
        target.write(block)
        digest.update(block)
        remaining -= len(block)
    if remaining or source.read(1) or digest.hexdigest() != expected.sha256:
        raise ExportArtifactError("Model file size or checksum differs from its published reference.")


def _metadata(source: BinaryIO, expected: ArtifactRef) -> bytes:
    if expected.size_bytes > _METADATA_LIMIT:
        raise ExportArtifactError("Model metadata is too large.")
    with io.BytesIO() as target:
        _copy_checked(source, target, expected)
        return target.getvalue()


def _model_manifest(raw: bytes) -> ModelArtifactManifest:
    try:
        manifest = ModelArtifactManifest.model_validate_json(raw)
    except ValidationError:
        raise ExportArtifactError("The published model manifest is invalid.") from None
    names = {file.path for file in manifest.files}
    recipe = manifest.resolved_config.recipe
    if not _REQUIRED_MODEL_FILES <= names <= _MODEL_FILES:
        raise ExportArtifactError("The published model has missing or unsupported files.")
    if not _REPO_ID.fullmatch(recipe.base_model.repo_id) or recipe.base_model.revision != recipe.tokenizer_revision:
        raise ExportArtifactError("The published model and tokenizer must use the same pinned base revision.")
    return manifest


def _check_model_config(name: str, raw: bytes, base: BaseModelRef) -> None:
    try:
        config = json.loads(raw)
    except (ValueError, RecursionError):
        raise ExportArtifactError("A published model configuration is invalid.") from None
    if not isinstance(config, dict):
        raise ExportArtifactError("A published model configuration is invalid.")
    if name == "adapter_config.json":
        if (config.get("base_model_name_or_path"), config.get("revision")) != (base.repo_id, base.revision):
            raise ExportArtifactError("The adapter does not name the published base model and revision.")
        return
    origins = (config.get("name_or_path"), config.get("_name_or_path"))
    if any(origin not in (None, "", base.repo_id) for origin in origins):
        raise ExportArtifactError("The published tokenizer configuration contains a non-portable file reference.")
    for field in _TOKENIZER_PATHS & config.keys():
        value = config[field]
        if value not in (None, "") and (not isinstance(value, str) or not _FILE_NAME.fullmatch(value)):
            raise ExportArtifactError("The published tokenizer configuration contains a non-portable file reference.")


@contextmanager
def _published_file(store: ArtifactStore, ref: ArtifactRef) -> Iterator[BinaryIO]:
    try:
        source = open_worker_file(store.root, f"objects/{ref.sha256}")
    except (FileNotFoundError, UnsafeFileError):
        raise ExportArtifactError("A published model file is missing or unsafe. Restore the saved files or train a new adapter.") from None
    with source:
        yield source


def read_published_model(
    store: ArtifactStore, reference: ArtifactRef, attempt: RunAttempt,
) -> tuple[bytes, ModelArtifactManifest]:
    with _published_file(store, reference) as source:
        raw = _metadata(source, reference)
    manifest = _model_manifest(raw)
    if (manifest.run_id, manifest.attempt_id, manifest.resolved_config, manifest.runtime) != (
        attempt.run_id, attempt.attempt_id, attempt.resolved_config, attempt.runtime,
    ):
        raise ExportArtifactError("The published model does not match the saved training attempt.")
    return raw, manifest


def check_export_readiness(store: ArtifactStore, manifest: ModelArtifactManifest) -> None:
    """Check small metadata and file availability without reading the model weights."""
    for file in manifest.files:
        with _published_file(store, file.artifact) as source:
            if fstat(source.fileno()).st_size != file.artifact.size_bytes:
                raise ExportArtifactError("A model file size differs from its published reference.")
            if file.path in _MODEL_CONFIGS:
                _check_model_config(file.path, _metadata(source, file.artifact), manifest.base_model)


def _entry(name: str, size: int) -> ZipInfo:
    info = ZipInfo(name)  # Fixed timestamp and ZIP_STORED by default.
    info.create_system = 3  # Unix attributes on every platform.
    info.external_attr = 0o100600 << 16
    info.file_size = size
    return info


def build_export(
    store: ArtifactStore, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest,
) -> tuple[BinaryIO, int, str]:
    """Finish a verified archive before sending it, then transfer ownership of its file."""
    metadata = {
        _README: _GUIDE.encode(),
        _INDEX: ExportIndex(schema_version=1, model_manifest=reference).model_dump_json().encode(),
        MODEL_MANIFEST: raw,
    }
    # On POSIX the temporary file has no directory entry, even if the controller is killed.
    stream = TemporaryFile(mode="w+b", dir=store.staging)
    try:
        with ZipFile(stream, mode="w", compression=ZIP_STORED) as archive:
            for name, data in sorted(metadata.items()):
                archive.writestr(_entry(name, len(data)), data)
            for file in sorted(manifest.files, key=lambda item: item.path):
                ref = file.artifact
                entry = _entry(f"{MODEL}/{file.path}", ref.size_bytes)
                with _published_file(store, ref) as source:
                    if file.path in _MODEL_CONFIGS:
                        config = _metadata(source, ref)
                        _check_model_config(file.path, config, manifest.base_model)
                        archive.writestr(entry, config)
                    else:
                        with archive.open(entry, "w") as target:
                            _copy_checked(source, target, ref)
        size = stream.tell()
        stream.seek(0)
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        return stream, size, digest
    except BaseException:
        stream.close()
        raise


def unpack_export(path: Path | BinaryIO, model: Path) -> ModelArtifactManifest:
    """Check the v1 contract and write verified model files into a new private directory."""
    with ZipFile(path) as archive:
        entries = archive.infolist()
        names = {entry.filename for entry in entries}
        if len(names) != len(entries) or any(
            entry.compress_type != ZIP_STORED or entry.compress_size != entry.file_size
            or entry.filename != entry.orig_filename or entry.is_dir() or entry.flag_bits & 1 for entry in entries
        ) or not {_INDEX, _README, MODEL_MANIFEST} <= names:
            raise ExportArtifactError("The archive's entries are invalid.")

        for name in (_INDEX, _README):
            if archive.getinfo(name).file_size > _METADATA_LIMIT:
                raise ExportArtifactError("The export metadata is too large.")
        archive.read(_README)  # Check its ZIP CRC too.
        index = ExportIndex.model_validate_json(archive.read(_INDEX))
        with archive.open(MODEL_MANIFEST) as source:
            manifest = _model_manifest(_metadata(source, index.model_manifest))
        if names != {_INDEX, _README, MODEL_MANIFEST, *(f"{MODEL}/{file.path}" for file in manifest.files)}:
            raise ExportArtifactError("The archive contains missing or unexpected files.")

        model.mkdir(mode=0o700)
        for file in manifest.files:
            with archive.open(f"{MODEL}/{file.path}") as source, (model / file.path).open("xb") as target:
                if file.path in _MODEL_CONFIGS:
                    config = _metadata(source, file.artifact)
                    _check_model_config(file.path, config, manifest.base_model)
                    target.write(config)
                else:
                    _copy_checked(source, target, file.artifact)
    return manifest
