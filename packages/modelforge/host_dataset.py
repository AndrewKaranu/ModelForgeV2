"""Stage an operator-selected JSONL on the controller; browser clients never supply a host path."""

import argparse
import os
import shutil
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .artifact_store import _sync_directory
from .dataset_contracts import ArtifactRef, ColumnMapping
from .dataset_store import DatasetStore
from .process_lock import try_lock

MIB = 1024 * 1024
MAX_BYTES = 2 * 1024 * MIB
MAX_LINE_BYTES = MIB
MAX_LINES = 1_000_000
FREE_RESERVE = 256 * MIB


def add_dataset_commands(commands):
    dataset = commands.add_parser("dataset", help="Stage a JSONL on the machine running ModelForge.")
    stage = dataset.add_subparsers(dest="dataset_command", required=True).add_parser("stage")
    stage.add_argument("file", type=Path, help="A regular .jsonl or .ndjson file on this machine.")
    stage.add_argument("--data-dir", help="Use the same data directory as the running ModelForge controller.")
    stage.add_argument("--format", choices=("auto", "messages_jsonl", "alpaca_jsonl"), default="auto")
    for name in ("prompt", "response", "system", "context", "messages"):
        stage.add_argument("--" + name, help=f"Map the top-level {name} field by its literal column name.")


def _space(folder: Path, required: int) -> None:
    if shutil.disk_usage(folder).free < required + FREE_RESERVE:
        raise ValueError("Not enough disk space for a private snapshot and validation. Free space and retry.")


def stage_file(store: DatasetStore, source: Path, hint: str | ColumnMapping, progress: TextIO) -> str:
    if source.suffix.lower() not in (".jsonl", ".ndjson"):
        raise ValueError("Only JSONL or NDJSON is supported by host staging.")
    # Dedicated staging slot. A killed writer leaves at most this one bounded partial,
    # removed by the next operator import after acquiring the OS-released lock.
    folder = store.artifacts.root / "host-import"
    folder.mkdir(mode=0o700, exist_ok=True)
    lock = try_lock(folder / "writer.lock")
    if lock is None:
        raise ValueError("Another host dataset is being staged. Wait for that copy to finish.")
    partial = folder / "source.partial"
    try:
        partial.unlink(missing_ok=True)
        descriptor = os.open(source.expanduser(), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES:
                raise ValueError("Choose a non-empty regular JSONL file no larger than 2 GiB.")
            _space(folder, 4 * info.st_size)
            size = rows = 0
            digest = sha256()
            checkpoint = 0
            with partial.open("xb") as target:
                while line := stream.readline(MAX_LINE_BYTES + 1):
                    size += len(line)
                    rows += 1
                    if len(line) > MAX_LINE_BYTES or size > info.st_size or rows > MAX_LINES:
                        raise ValueError("Source changed or exceeded the staging bounds: 1 MiB per line, 1 million lines.")
                    if size >= checkpoint:
                        _space(folder, max(0, 4 * info.st_size - size))
                        print(f"Staging {size:,} / {info.st_size:,} bytes", file=progress, flush=True)
                        checkpoint = size + 32 * MIB
                    target.write(line)
                    digest.update(line)
                final = os.fstat(descriptor)
                if size != info.st_size or (info.st_mtime_ns, info.st_ctime_ns) != (final.st_mtime_ns, final.st_ctime_ns):
                    raise ValueError("The selected file changed while being copied. Retry with a stable file.")
                _space(folder, 3 * size + rows * 1024)
                target.flush()
                os.fsync(target.fileno())
        ref = ArtifactRef(sha256=digest.hexdigest(), size_bytes=size)
        try:
            os.link(partial, store.artifacts.objects / ref.sha256)
        except FileExistsError:
            with store.artifacts.open(ref):
                pass
        _sync_directory(store.artifacts.objects)
        import_id = uuid4().hex
        expiry = (datetime.now(UTC) + timedelta(days=1)).isoformat(timespec="microseconds")
        with store.connection() as connection, connection:
            connection.execute("""
                INSERT INTO dataset_imports (
                    import_id, filename, format_hint, source_sha256, source_size_bytes, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (import_id, source.name, hint.model_dump_json() if isinstance(hint, ColumnMapping) else hint,
                  ref.sha256, ref.size_bytes, expiry))
        return import_id
    finally:
        try:
            partial.unlink(missing_ok=True)
        finally:
            os.close(lock)


def run_dataset_command(args: argparse.Namespace, data_dir: Path, out: TextIO, err: TextIO) -> int:
    try:
        hint = args.format
        if any(getattr(args, key) is not None for key in ("prompt", "response", "system", "context", "messages")):
            if hint != "auto":
                raise ValueError("Do not combine a column mapping with --format.")
            hint = ColumnMapping(container="jsonl", prompt=args.prompt, response=args.response,
                                 system=args.system, context=args.context, messages=args.messages)
        import_id = stage_file(DatasetStore(data_dir), args.file, hint, err)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f"Could not stage the dataset: {error}", file=err)
        return 1
    print(f"Staged. In Import dataset → On the training machine, open this review ID (valid for 24 h):\n{import_id}", file=out)
    return 0
