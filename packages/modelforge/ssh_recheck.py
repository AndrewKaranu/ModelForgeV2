"""Recheck one saved SSH worker with its enrolled pin and the read-only handshake."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .compute_workers import PROFILE_DIR, SshWorkerSummary, _WORKER_ID, _parse_profile, _read_profile
from .ssh_enrollment import EnrollmentError, _absolute_path, _check_identity, _directory, _pin_snapshot, _store_directory
from .ssh_worker import SshTimedOut, SshWorkerConfig, SshWorkerError, SshWorkerTransport


RecheckState = Literal["verified", "profile_unavailable", "verification_failed", "verification_changed", "timed_out"]


@dataclass(frozen=True)
class SshWorkerRecheck:
    state: RecheckState
    worker: SshWorkerSummary | None = None


def recheck_ssh_worker(data_dir: Path, worker_id: str) -> SshWorkerRecheck:
    """Use only the exact enrolled ID. Return fresh evidence only if it agrees with enrollment."""
    unavailable = SshWorkerRecheck("profile_unavailable")
    if os.name != "posix" or not isinstance(worker_id, str) or not _WORKER_ID.fullmatch(worker_id):
        return unavailable
    if worker_id.lower() == "local":
        return unavailable
    name = f"{worker_id.lower()}.json"
    try:
        _absolute_path(data_dir)
        if not data_dir.name:
            return unavailable
        with _directory(data_dir.parent) as parent:
            with _store_directory(parent, data_dir.name, private=False, create=False) as data:
                with _store_directory(data, PROFILE_DIR, private=True, create=False) as store:
                    raw = _read_profile(store, name)
        record = _parse_profile(name, raw) if raw is not None else None
        if record is None or record.host_id != worker_id:
            return unavailable
        identity = Path(record.identity_file)
        _check_identity(identity)
        with _pin_snapshot(record.host_key_pin) as pin:
            config = SshWorkerConfig(
                host=record.host, port=record.port, user=record.user, host_id=record.host_id,
                identity_file=identity, known_hosts=pin, timeout=record.timeout,
            )
            verified = SshWorkerTransport(config).verify_profile()
    except SshTimedOut:
        return SshWorkerRecheck("timed_out")
    except SshWorkerError:
        return SshWorkerRecheck("verification_failed")
    except (EnrollmentError, OSError, ValueError):
        return unavailable

    if (verified.host_id != record.host_id or verified.protocol_version != record.protocol_version
            or verified.agent_version != record.agent_version or verified.capabilities != tuple(record.capabilities)):
        return SshWorkerRecheck("verification_changed")
    return SshWorkerRecheck("verified", record.summary())
