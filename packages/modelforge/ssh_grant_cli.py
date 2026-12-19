"""Operator-only CLI for preparing and installing one remote attempt receipt."""

import argparse
import os
import sqlite3
from pathlib import Path
from typing import TextIO

from .artifact_store import ArtifactIntegrityError, ArtifactStore
from .chat_rendering import RecipeRefusedError
from .checkpoint_store import CheckpointError
from .job_ledger import JobError, JobLedger
from .sft_jobs import _InputError, queued_remote_spec
from .ssh_enrollment import EnrollmentError, _directory
from .ssh_grants import exact_grant, install_grant, read_request, write_request
from .ssh_launch_preview import LAUNCH_DIR, describe_target
from .worker_protocol import UnsafeFileError


def add_commands(commands) -> None:
    request = commands.add_parser(
        "grant-request", help="Describe one queued SSH run without claiming or contacting its worker.", allow_abbrev=False,
    )
    request.add_argument("--run-id", required=True)
    request.add_argument("--attempt-id", required=True)
    request.add_argument("--worker-id", required=True)
    request.add_argument("--out", required=True, type=Path, help="New receipt file inside an owner-only directory.")
    request.add_argument("--data-dir")

    install = commands.add_parser(
        "grant-install", help="Install receipts for one reviewed attempt without replacing older ones.", allow_abbrev=False,
    )
    install.add_argument("--request", required=True, type=Path, help="Receipt file inside an owner-only directory.")
    install.add_argument("--worker-id", required=True, help="Expected worker ID confirmed independently by the operator.")
    role = install.add_mutually_exclusive_group(required=True)
    role.add_argument("--controller-data-dir", type=Path)
    role.add_argument("--worker-grant-dir", type=Path)
    install.add_argument("--worker-scratch", type=Path, help="Required on the worker. Grants must be outside scratch.")


def run_command(options: argparse.Namespace, data_dir: Path, out: TextIO, err: TextIO) -> int:
    if os.name != "posix":
        print("Run these operator commands on a POSIX host or in WSL.", file=err)
        return 1
    try:
        if options.worker_command == "grant-request":
            required = (data_dir / "runs.sqlite3", data_dir / "objects", data_dir / "staging")
            with _directory(data_dir):
                if not required[0].is_file() or not all(path.is_dir() for path in required[1:]):
                    raise ValueError("No initialized controller data")
            target = describe_target(data_dir, options.worker_id)
            ledger = JobLedger(ArtifactStore(data_dir), read_only=True)
            spec = queued_remote_spec(ledger, options.run_id, options.attempt_id, options.worker_id)
            write_request(options.out.expanduser().absolute(), exact_grant(spec, options.worker_id, target))
            print("Saved one private attempt receipt. Install it on the worker first, then on this controller.", file=out)
            return 0

        request = read_request(options.request.expanduser().absolute())
        if request.worker_id != options.worker_id:
            raise ValueError("Receipt is for another worker")
        if options.controller_data_dir is not None:
            if options.worker_scratch is not None:
                raise ValueError("Worker scratch is only used on the worker")
            target = options.controller_data_dir.expanduser().absolute()
            if request.target_sha256 != describe_target(target, options.worker_id):
                raise ValueError("Receipt is for another pinned SSH endpoint")
            install_grant(target / LAUNCH_DIR / "grants", request, scopes=("start",))
        else:
            scratch = options.worker_scratch
            if scratch is None:
                raise ValueError("Worker scratch is required")
            scratch = scratch.expanduser().absolute()
            target = options.worker_grant_dir.expanduser().absolute()
            if not scratch.is_dir() or scratch.resolve(strict=True) != scratch or target.is_relative_to(scratch):
                raise ValueError("Worker grants must be outside canonical scratch")
            install_grant(target, request, scopes=("read", "start"))
        print("Installed the exact attempt receipt. Existing receipts were not replaced.", file=out)
        return 0
    except (_InputError, ArtifactIntegrityError, CheckpointError, EnrollmentError, JobError, OSError,
            RecipeRefusedError, UnsafeFileError, ValueError, RecursionError, sqlite3.Error):
        print(
            "Could not provision this attempt. Check the current queued run, worker ID, verified profile, "
            "and private receipt directories. Existing receipts are not overwritten.",
            file=err,
        )
        return 1
