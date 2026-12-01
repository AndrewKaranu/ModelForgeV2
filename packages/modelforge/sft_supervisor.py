"""Run one training attempt in its own processes, separately from the controller.

The controller starts this in a new session with the locked runtime's Python. It doesn't
import torch. Each stage is a separate process, so a crash can't take the supervisor with it,
and verification loads the model cleanly.

    python -m modelforge.sft_supervisor ATTEMPT_FOLDER SPEC_SHA256 STAGE_COMMAND...

The controller builds the spec from its database. Its checksum shows that spec.json hasn't changed.

The supervisor runs each stage as `STAGE_COMMAND... STAGE ATTEMPT_FOLDER`. It's the only
writer of the attempt's journal and never opens the run database.

Before taking any locks, it starts a guard in its own process group. The guard is the only
process that can end an attempt without a handle on it. It can only signal its own group, so
it can't reach another process, even if an ID is reused.
"""

import json
import os
import queue
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveInt, ValidationError

from .checkpoint_store import CheckpointError, check_resume, checkpoint_id, matches
from .dataset_contracts import ArtifactRef
from .process_lock import gpu_lock_path, try_lock, wait_for_lock
from .run_contracts import PreflightReport
from .training_contracts import (
    ArtifactFile,
    CheckpointManifest,
    EvalProgress,
    LogLine,
    MetricPoint,
    ModelArtifactManifest,
    ResolvedSftConfig,
    RunError,
    RuntimeFingerprint,
    WorkerIssue,
    check_model_files,
    finalize_precision,
)
from .worker_protocol import (
    ATTEMPT_LOCK,
    ATTEMPT_SPEC,
    CHECKPOINTS,
    CONFIG,
    EVAL_DIAGNOSTICS,
    HEARTBEAT,
    JOURNAL,
    KILL,
    MODEL,
    MODEL_MANIFEST,
    OUTBOX,
    PREFLIGHT_REPORT,
    RUNTIME,
    SPEC,
    STAGE_CHANNEL,
    STAGE_MESSAGE,
    START_CHECKPOINT,
    START_SECONDS,
    STARTED,
    STOP,
    SUPERVISOR_LOCK,
    AttemptFailed,
    AttemptSpec,
    EvalAttemptSpec,
    EvaluationDone,
    EvaluationSaved,
    EvalValuesPinned,
    CheckpointReported,
    CheckpointWritten,
    Heartbeat,
    JournalBody,
    ModelSaved,
    PreflightOutcome,
    PreflightReported,
    StageFailed,
    StageMessage,
    StageName,
    StateEntered,
    SupervisorStart,
    TrainingDone,
    UnsafeFileError,
    ValuesPinned,
    VerificationDone,
    WorkerMessage,
    evaluation_trace,
    measure_files,
    open_worker_file,
    read_json_file,
    sync_directory,
    write_latest,
    write_new,
)


_POLL_SECONDS = 0.2
_HEARTBEAT_SECONDS = 5.0
_LOCK_SECONDS = 10.0
# After SIGTERM, how long a stage has to exit before SIGKILL.
_STOP_SECONDS = 10.0
# After a stage exits, how long to wait for its last messages if another process holds the pipe.
_DRAIN_SECONDS = 10.0
_GPU_BUSY = WorkerIssue(
    code="gpu_busy", message="Another ModelForge job is using the GPU. Wait for it to finish, then retry.",
)


class _TrainerState(BaseModel):
    """The values Trainer resumes from. Its other values are ignored.

    Types must match exactly. Python treats 2.0 and true as integers when it compares them, but
    Trainer can't resume from them.
    """

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    global_step: PositiveInt
    epoch: NonNegativeFloat


class _Stopped(Exception):
    """The controller asked this attempt to stop."""


class _Failed(Exception):
    def __init__(self, error: RunError):
        super().__init__(error.message)
        self.error = error


def _crashed(message: str) -> _Failed:
    # Retryable, so any saved checkpoints can still be used.
    return _Failed(RunError(code="runtime_error", message=message, retryable=True))


def leads_session() -> bool:
    """Whether this process leads its own session, as `start_new_session` ensures.

    Leading a group isn't enough, because any program in the same session can join it. Only
    processes started from a session can be in it. Its leader also always leads its own group.
    """
    return os.getsid(0) == os.getpid()


@dataclass(frozen=True)
class Guard:
    """A process that ends this whole group if the supervisor exits, stalls at startup, or must be killed."""

    pid: int
    pipe: int

    @classmethod
    def start(cls, folder: Path) -> "Guard":
        """Start the guard. Call this before starting any threads or taking any locks.

        The guard kills its whole group, so refuse to start one unless this process leads its
        own session. Otherwise, the group could include other programs, such as a shell or a
        test run.
        """
        if not leads_session():
            raise RuntimeError("A guard needs a session that contains only its own attempt")
        # Only the supervisor keeps the write end. It closes when the supervisor exits for any reason.
        receive, send = os.pipe()
        if (pid := os.fork()) == 0:
            try:
                os.close(send)
                _watch(folder, receive)
            finally:
                # This ends the guard and everything else in its group, and nothing outside it.
                os.killpg(0, signal.SIGKILL)
        os.close(receive)
        return cls(pid=pid, pipe=send)

    def mark_started(self) -> None:
        """The attempt has recorded its start, so the startup limit no longer applies."""
        os.write(self.pipe, b"1")

    def is_running(self) -> bool:
        try:
            return os.waitpid(self.pid, os.WNOHANG) == (0, 0)
        except ChildProcessError:
            return False


def _watch(folder: Path, receive: int) -> None:
    """Return when the guard must end its group."""
    for ignored in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(ignored, signal.SIG_IGN)
    deadline: float | None = time.monotonic() + START_SECONDS
    while deadline is None or time.monotonic() < deadline:
        if select.select([receive], [], [], _POLL_SECONDS)[0]:
            if not os.read(receive, 1):
                return
            deadline = None
        if os.path.lexists(folder / KILL):
            return


class Journal:
    """Append numbered messages. Each one is on disk before the supervisor continues."""

    def __init__(self, folder: Path, spec: AttemptSpec | EvalAttemptSpec):
        self._spec = spec
        self._number = 0
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_NOFOLLOW
        self._stream = os.fdopen(os.open(folder / JOURNAL, flags, 0o600), "wb")
        sync_directory(folder)

    def write(self, body: JournalBody) -> None:
        self._number += 1
        message = WorkerMessage(
            schema_version=1, attempt_id=self._spec.attempt_id, fence=self._spec.fence,
            number=self._number, at=datetime.now(UTC), body=body,
        )
        self._stream.write(message.model_dump_json().encode("utf-8") + b"\n")
        self._stream.flush()
        os.fsync(self._stream.fileno())


class Supervisor:
    def __init__(
        self, folder: Path, spec: AttemptSpec | EvalAttemptSpec, content: bytes, command: Sequence[str], attempt_lock: int,
        guard: Guard,
    ):
        """`content` is the verified contents of spec.json."""
        self.folder, self.spec, self.command, self.guard = folder, spec, tuple(command), guard
        # Stages read these files, so they're checked before each one starts.
        self._saved_files = {SPEC: content}
        self.outbox = folder / OUTBOX
        # Stages inherit these locks.
        self._locks = [attempt_lock]
        # The latest step with a checkpoint, including the one this attempt starts from.
        start = spec.start_checkpoint if isinstance(spec, AttemptSpec) else None
        self._saved_step = start.global_step if start is not None else 0
        self._journal = Journal(folder, spec)

    def run(self) -> None:
        try:
            self._run()
        except _Stopped:
            # A cancelled run ignores this. Otherwise, it can be retried.
            self._journal.write(AttemptFailed(error=RunError(
                code="worker_disconnected", message="The training worker was asked to stop.", retryable=True,
            )))
        except _Failed as failure:
            self._journal.write(AttemptFailed(error=failure.error))
        except Exception as error:
            if isinstance(self.spec, AttemptSpec):
                # This goes to the private training log.
                traceback.print_exc()
                message = "The training worker had an unexpected problem."
            else:
                with suppress(OSError):
                    print(evaluation_trace(error), file=sys.stderr, end="", flush=True)
                message = "The evaluation worker had an unexpected problem."
            self._journal.write(AttemptFailed(error=_crashed(message).error))

    def _run(self) -> None:
        self._check_stop()
        folder = self.outbox / CHECKPOINTS if isinstance(self.spec, AttemptSpec) else self.outbox
        folder.mkdir(mode=0o700, parents=True)
        sync_directory(self.outbox)
        sync_directory(self.folder)
        if (gpu := try_lock(gpu_lock_path())) is None:
            outcome = PreflightOutcome(worker_issues=(_GPU_BUSY,))
        else:
            self._locks.append(gpu)
            outcome = self._stage("preflight", PreflightOutcome)
        self._report_preflight(outcome)
        if isinstance(self.spec, EvalAttemptSpec):
            self._run_evaluation(self.spec, outcome)
            return
        config, runtime = self._pin(self.spec, outcome)

        self._check_stop()
        self._journal.write(StateEntered(state="running"))
        trained = self._stage(
            "train", TrainingDone, lambda written: self._save_checkpoint(config, runtime, written.global_step),
        )
        self._journal.write(StateEntered(state="finalizing"))
        saved = self._measure_model()
        verified = self._stage("verify", VerificationDone)
        if self._measure_model() != saved:
            raise _Failed(RunError(
                code="artifact_invalid", message="The model files changed during verification.", retryable=True,
            ))
        self._check_stop()
        self._save_model(config, runtime, trained, verified, saved)

    def _run_evaluation(self, spec: EvalAttemptSpec, outcome: PreflightOutcome) -> None:
        runtime, precision = outcome.runtime, outcome.precision
        assert runtime is not None and precision is not None
        try:
            protocol = spec.config.protocol(precision)
        except ValueError:
            raise _Failed(RunError(
                code="worker_incompatible", message="The worker cannot use this evaluation's pinned precision.",
                retryable=True,
            )) from None
        self._save_values(protocol, runtime)
        self._journal.write(EvalValuesPinned(protocol=protocol, runtime=runtime))
        self._check_stop()
        self._journal.write(StateEntered(state="running"))
        evaluated = self._stage("evaluate", EvaluationDone)
        self._check_stop()
        self._journal.write(StateEntered(state="finalizing"))
        self._journal.write(EvaluationSaved(output=evaluated.output))

    def _check_stop(self) -> None:
        if os.path.lexists(self.folder / STOP):
            raise _Stopped
        if not self.guard.is_running():
            # Without it, nothing could end this attempt if the supervisor failed.
            raise _crashed("The process that protects this training attempt stopped. Retry the run.")

    def _check_saved_files(self) -> None:
        for name, content in self._saved_files.items():
            if read_json_file(self.folder, name) != content:
                raise _crashed("The training worker's saved settings changed. Retry the run.")

    def _save(self, name: str, content: bytes) -> ArtifactFile:
        write_new(self.outbox / name, content)
        return ArtifactFile(path=name, artifact=ArtifactRef.from_bytes(content))

    def _report_preflight(self, outcome: PreflightOutcome) -> None:
        """Persist the preflight report before reporting refusal or pinning settings."""
        report = PreflightReport(
            schema_version=1, run_id=self.spec.run_id, attempt_id=self.spec.attempt_id,
            created_at=datetime.now(UTC), passed=outcome.passed,
            worker_issues=outcome.worker_issues, dataset_issues=outcome.dataset_issues,
        )
        content = report.model_dump_json().encode("utf-8")
        self._journal.write(PreflightReported(report=self._save(PREFLIGHT_REPORT, content)))
        if outcome.dataset_issues:
            # Retrying can't fix the dataset, even if the worker has problems too.
            rows = len({(issue.row.split, issue.row.row_id) for issue in outcome.dataset_issues if issue.row})
            found = f"{rows} {'row' if rows == 1 else 'rows'}" if rows else "The dataset"
            raise _Failed(RunError(
                code="dataset_incompatible", retryable=False,
                message=f"{found} can't be used with this recipe. See the preflight report, then start a new run.",
            ))
        if outcome.worker_issues:
            raise _Failed(RunError(
                code="worker_incompatible", retryable=True,
                message="The worker can't run this recipe. Fix the problems in the preflight report, then retry.",
            ))

    def _pin(self, spec: AttemptSpec, outcome: PreflightOutcome) -> tuple[ResolvedSftConfig, RuntimeFingerprint]:
        config, runtime = spec.config, outcome.runtime
        assert runtime is not None and outcome.precision is not None
        if config.precision is None:
            config = finalize_precision(config, outcome.precision)
        elif config.precision != outcome.precision:
            raise _Failed(RunError(
                code="worker_incompatible", retryable=True,
                message=(
                    f"This run uses {config.precision}, but the worker would use {outcome.precision}. "
                    "Use the original worker, or start a new run."
                ),
            ))
        start = spec.start_checkpoint
        if start is not None:
            # The controller checked the stored files. Check this copy too, after preflight has
            # measured this worker's runtime, and before saving any values.
            try:
                check_resume(start, config, runtime)
            except CheckpointError as problem:
                raise _Failed(problem.error) from None
            if not matches(self.folder, START_CHECKPOINT, start.files):
                raise _Failed(RunError(
                    code="checkpoint_invalid", retryable=True,
                    message="The worker's copy of the checkpoint is damaged. Retry the run to make a new copy.",
                ))
        self._save_values(config, runtime)
        self._journal.write(ValuesPinned(
            config=config, runtime=runtime, start_checkpoint_id=start.checkpoint_id if start is not None else None,
        ))
        return config, runtime

    def _save_values(self, config: BaseModel, runtime: RuntimeFingerprint) -> None:
        for name, value in ((CONFIG, config), (RUNTIME, runtime)):
            self._saved_files[name] = value.model_dump_json().encode("utf-8")
            write_new(self.folder / name, self._saved_files[name])

    def _save_checkpoint(self, config: ResolvedSftConfig, runtime: RuntimeFingerprint, step: int) -> None:
        if step <= self._saved_step:
            raise _crashed("The train process saved its checkpoints out of order.")
        name = f"{CHECKPOINTS}/{step}"
        try:
            files = measure_files(self.folder, f"{OUTBOX}/{name}")
            # Use the step that Trainer would resume from, and read it the same way.
            with open_worker_file(self.folder, f"{OUTBOX}/{name}/trainer_state.json") as stream:
                state = _TrainerState.model_validate(json.loads(stream.read().decode("utf-8")))
            if state.global_step != step:
                raise ValueError("The trainer state is from another step")
            manifest = CheckpointManifest(
                schema_version=1, checkpoint_id=checkpoint_id(self.spec.attempt_id, step),
                run_id=self.spec.run_id, attempt_id=self.spec.attempt_id, global_step=step,
                epoch=state.epoch, created_at=datetime.now(UTC), kind="resumable",
                config_sha256=config.config_sha256, train_dataset=config.train_dataset, runtime=runtime,
                files=files,
            )
        except (UnsafeFileError, FileNotFoundError, NotADirectoryError, ValueError):
            raise _Failed(RunError(
                code="checkpoint_invalid", retryable=True,
                message="Training saved a checkpoint that's incomplete or can't be read. Retry the run.",
            )) from None
        content = manifest.model_dump_json().encode("utf-8")
        self._journal.write(CheckpointReported(manifest=self._save(f"{name}.manifest.json", content)))
        self._saved_step = step

    def _measure_model(self) -> tuple[ArtifactFile, ...]:
        try:
            files = measure_files(self.folder, f"{OUTBOX}/{MODEL}")
            # Check this before verification, which would use the GPU on a model that can't be published.
            check_model_files(files)
            return files
        except (UnsafeFileError, FileNotFoundError, NotADirectoryError, ValueError):
            raise _Failed(RunError(
                code="artifact_invalid", message="Training didn't save a usable model.", retryable=True,
            )) from None

    def _save_model(
        self, config: ResolvedSftConfig, runtime: RuntimeFingerprint, trained: TrainingDone,
        verified: VerificationDone, files: tuple[ArtifactFile, ...],
    ) -> None:
        try:
            manifest = ModelArtifactManifest(
                schema_version=1, artifact_id=f"model_{self.spec.attempt_id}", kind="lora_adapter",
                run_id=self.spec.run_id, attempt_id=self.spec.attempt_id, created_at=datetime.now(UTC),
                resolved_config=config, runtime=runtime, metrics=trained.metrics,
                verification=verified.verification, files=files,
            )
        except ValidationError:
            raise _Failed(RunError(
                code="artifact_invalid", message="The saved model is incomplete or has unexpected files.",
                retryable=True,
            )) from None
        content = manifest.model_dump_json().encode("utf-8")
        self._journal.write(ModelSaved(manifest=self._save(MODEL_MANIFEST, content)))

    def _stage[T](
        self, name: StageName, result_type: type[T],
        save_checkpoint: Callable[[CheckpointWritten], None] | None = None,
    ) -> T:
        """Run a stage, forward its progress, and return its result. Nothing it starts is trusted to exit."""
        self._check_stop()
        self._check_saved_files()
        environment = dict(os.environ)
        if name != "preflight":
            # Only preflight may download anything.
            environment["HF_HUB_OFFLINE"] = "1"
        receive, send = os.pipe()
        environment[STAGE_CHANNEL] = str(send)
        diagnostics = None
        try:
            output = None
            pass_fds = (send, *self._locks)
            if isinstance(self.spec, EvalAttemptSpec):
                # Library output can contain raw prompts. Only explicit, sanitized traces go to the log.
                output = subprocess.DEVNULL
                diagnostics = os.dup(sys.stderr.fileno())
                environment[EVAL_DIAGNOSTICS] = str(diagnostics)
                pass_fds += (diagnostics,)
            process = subprocess.Popen(
                [*self.command, name, str(self.folder)], stdin=subprocess.DEVNULL, env=environment,
                stdout=output, stderr=output, pass_fds=pass_fds,
            )
        except OSError:
            os.close(receive)
            raise _crashed(f"The {name} process couldn't start.") from None
        finally:
            os.close(send)
            if diagnostics is not None:
                os.close(diagnostics)

        lines: queue.Queue[bytes | None] = queue.Queue(maxsize=1000)

        def read() -> None:
            with os.fdopen(receive, "rb") as pipe:
                for line in pipe:
                    lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        result: T | None = None
        failure: RunError | None = None
        exited_at: float | None = None
        try:
            while True:
                self._check_stop()
                if exited_at is None and process.poll() is not None:
                    exited_at = time.monotonic()
                try:
                    line = lines.get(timeout=_POLL_SECONDS)
                except queue.Empty:
                    if exited_at is not None and time.monotonic() - exited_at > _DRAIN_SECONDS:
                        break
                    continue
                if line is None:
                    break
                message = self._parse(name, line)
                if isinstance(message, StageFailed):
                    failure = message.error
                elif isinstance(message, result_type):
                    if result is not None:
                        raise _crashed(f"The {name} process sent two results.")
                    result = message
                elif isinstance(message, CheckpointWritten) and save_checkpoint is not None and result is None:
                    save_checkpoint(message)
                elif (
                    isinstance(self.spec, AttemptSpec)
                    and (isinstance(message, LogLine) or (name == "train" and isinstance(message, MetricPoint)))
                ) or (name == "evaluate" and isinstance(message, EvalProgress) and result is None):
                    self._journal.write(message)
                else:
                    raise _crashed(f"The {name} process sent an unexpected message.")
            while process.poll() is None:
                self._check_stop()
                time.sleep(_POLL_SECONDS)
        finally:
            _end_process(process)
        if failure is not None:
            raise _Failed(failure)
        if process.returncode != 0 or result is None:
            output_name = "worker output" if isinstance(self.spec, EvalAttemptSpec) else "training output"
            raise _crashed(f"The {name} process stopped unexpectedly. See the {output_name}, then retry.")
        return result

    @staticmethod
    def _parse(name: StageName, line: bytes) -> StageMessage:
        try:
            return STAGE_MESSAGE.validate_json(line)
        except ValidationError:
            raise _crashed(f"The {name} process sent a message that couldn't be read.") from None


def _end_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _send_heartbeats(folder: Path) -> None:
    while True:
        try:
            write_latest(folder / HEARTBEAT, Heartbeat(at=datetime.now(UTC)).model_dump_json().encode("utf-8"))
        except OSError:
            # A full disk makes last contact look old, but the locks still show the process is running.
            pass
        time.sleep(_HEARTBEAT_SECONDS)


def main(arguments: Sequence[str]) -> int:
    if len(arguments) < 3:
        print("Usage: python -m modelforge.sft_supervisor ATTEMPT_FOLDER SPEC_SHA256 STAGE_COMMAND...", file=sys.stderr)
        return 2
    if not leads_session():
        # The guard can kill the whole group, so it must contain only this attempt.
        print("The supervisor must start in its own session.", file=sys.stderr)
        return 2
    os.umask(0o077)
    folder, spec_sha256, command = Path(arguments[0]), arguments[1], arguments[2:]
    # If this process stalls after taking a lock, the guard still ends it.
    guard = Guard.start(folder)
    # Take the supervisor lock first. The controller checks the attempt lock first, so it can't
    # mistake a starting supervisor for leftover processes.
    supervisor_lock = wait_for_lock(folder / SUPERVISOR_LOCK, _LOCK_SECONDS)
    if supervisor_lock is None:
        return 3
    attempt_lock = wait_for_lock(folder / ATTEMPT_LOCK, _LOCK_SECONDS)
    if attempt_lock is None:
        return 3
    content = read_json_file(folder, SPEC)
    if content is None or sha256(content).hexdigest() != spec_sha256:
        # Stop before recording a start. The controller checks the file again and interrupts the run.
        print("The attempt's spec isn't the one it was launched with.", file=sys.stderr)
        return 2
    spec = ATTEMPT_SPEC.validate_json(content)
    if spec.attempt_id != folder.name:
        print("The attempt folder doesn't match its spec.", file=sys.stderr)
        return 2
    try:
        write_new(folder / STARTED, SupervisorStart(pid=os.getpid()).model_dump_json().encode("utf-8"))
    except FileExistsError:
        # The attempt was launched twice. Only the first launch may run.
        return 0
    guard.mark_started()
    threading.Thread(target=_send_heartbeats, args=(folder,), daemon=True).start()
    Supervisor(folder, spec, content, command, attempt_lock, guard).run()
    # When this process exits, the guard ends anything a stage left behind.
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
