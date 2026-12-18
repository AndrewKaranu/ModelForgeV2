"""Local-only exploratory adapter vs. base prompt comparison."""

import asyncio
import os
import signal
import sqlite3
import subprocess
from _thread import LockType
from contextlib import suppress
from threading import Event
from time import monotonic
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .adapter_export import ExportArtifactError, check_export_readiness, read_published_model
from .artifact_store import ArtifactIntegrityError
from .job_ledger import JobError, JobLedger
from .local_attempt_host import LocalAttemptHost, copy_new, worker_environment
from .playground_contracts import (
    PLAYGROUND_INPUT_BYTES, PLAYGROUND_REPLY_BYTES, PLAYGROUND_SPEC_BYTES, PLAYGROUND_TIMEOUT,
    PlaygroundFailure, PlaygroundPrompt, PlaygroundResult, PlaygroundSpec,
)
from .process_lock import gpu_lock_path, try_lock
from .training_contracts import ADAPTER_FILES

_REPLY = TypeAdapter(PlaygroundResult | PlaygroundFailure)
_MESSAGES = {
    "unavailable": "Install the matching local GPU runtime to compare prompts.",
    "gpu_busy": "The local GPU is busy. Try again after the current work finishes.",
    "adapter_unavailable": "Choose a succeeded training run with its published adapter files present.",
    "invalid_prompt": "Enter one non-blank prompt up to 8,000 characters and a reply limit from 1 to 512.",
    "runtime_mismatch": "The local runtime or available GPU precision does not match this adapter’s recipe.",
    "base_unavailable": "This adapter’s pinned base model is not cached. Run a local evaluation first.",
    "prompt_too_long": "The prompt and requested reply don’t fit this model. Shorten one and try again.",
    "no_reply": "One of the models returned no response. Try another prompt.",
    "generation_failed": "Local generation failed. Verify the runtime and free GPU memory before retrying.",
    "timed_out": "Local generation timed out. Try a shorter reply or wait for the GPU to be free.",
    "recipe_unavailable": "This adapter’s pinned recipe or tokenizer isn’t supported by the installed runtime.",
    "prompt_not_renderable": "The selected recipe couldn’t render this prompt. Try a shorter, plain-text prompt.",
    "configuration_too_large": "This adapter’s saved configuration is too large to use in the prompt playground.",
    "cancelled": "Local prompt generation was stopped.",
}
_STATUS = {
    "unavailable": 503, "gpu_busy": 409, "adapter_unavailable": 404,
    "invalid_prompt": 422, "runtime_mismatch": 409, "base_unavailable": 409,
    "prompt_too_long": 422, "no_reply": 422, "generation_failed": 503, "timed_out": 504,
    "recipe_unavailable": 409, "prompt_not_renderable": 422, "configuration_too_large": 409, "cancelled": 409,
}
_HEADERS = {"Cache-Control": "no-store"}


def _stop_process(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    # The inherited file-lock descriptor stays held by any lingering process.
    # Returning a refusal must not imply that a blocked CUDA driver released it.
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=2)


def _run_process(process: subprocess.Popen, data: bytes, stopped: Event) -> PlaygroundFailure | None:
    deadline = monotonic() + PLAYGROUND_TIMEOUT
    initial_data: bytes | None = data
    while True:
        if stopped.is_set():
            _stop_process(process)
            return PlaygroundFailure(code="cancelled")
        remaining = deadline - monotonic()
        if remaining <= 0:
            _stop_process(process)
            return PlaygroundFailure(code="timed_out")
        try:
            process.communicate(initial_data, timeout=min(remaining, 0.25))
            break
        except subprocess.TimeoutExpired:
            # communicate() retains the pending input after a timeout; never resend it.
            initial_data = None
    if process.returncode == -signal.SIGALRM:
        _stop_process(process)
        return PlaygroundFailure(code="timed_out")
    if process.returncode:
        return PlaygroundFailure(code="generation_failed")
    return None


class PromptPlayground:
    def __init__(self, ledger: JobLedger, python: Path, runtime_dir: Path, gate: LockType):
        self.ledger, self.python, self.runtime_dir, self.gate = ledger, python, runtime_dir, gate

    def compare(self, run_id: str, prompt: PlaygroundPrompt, *, stopped: Event | None = None) -> PlaygroundResult | PlaygroundFailure:
        stopped = Event() if stopped is None else stopped
        if stopped.is_set():
            return PlaygroundFailure(code="cancelled")
        if not self.gate.acquire(blocking=False):
            return PlaygroundFailure(code="gpu_busy")
        try:
            if any(attempt.worker_id in (None, LocalAttemptHost.worker_id) for attempt in self.ledger.training_attempts()):
                return PlaygroundFailure(code="gpu_busy")
            return self._compare(run_id, prompt, stopped)
        except (ArtifactIntegrityError, ExportArtifactError):
            return PlaygroundFailure(code="adapter_unavailable")
        except (OSError, sqlite3.Error, ValueError):
            return PlaygroundFailure(code="generation_failed")
        finally:
            self.gate.release()

    def _compare(self, run_id: str, prompt: PlaygroundPrompt, stopped: Event) -> PlaygroundResult | PlaygroundFailure:
        try:
            run = self.ledger.get(run_id)
        except JobError as error:
            if error.code != "run_not_found":
                raise
            return PlaygroundFailure(code="adapter_unavailable")
        if run.state != "succeeded" or run.kind != "sft" or run.artifact is None:
            return PlaygroundFailure(code="adapter_unavailable")
        store = self.ledger.artifacts
        _, manifest = read_published_model(store, run.artifact, self.ledger.attempt(run_id, run.attempt_id))
        check_export_readiness(store, manifest)
        if (lock := try_lock(gpu_lock_path())) is None:
            return PlaygroundFailure(code="gpu_busy")
        try:
            with TemporaryDirectory(prefix="modelforge-prompt-") as folder, TemporaryFile("w+b") as reply:
                path = Path(folder)
                for item in manifest.files:
                    if item.path in ADAPTER_FILES:
                        with store.open(item.artifact) as source:
                            copy_new(source, path / item.path)
                spec = PlaygroundSpec(request=prompt, config=manifest.resolved_config)
                serialized = spec.model_dump_json().encode("utf-8")
                if len(serialized) > PLAYGROUND_SPEC_BYTES:
                    return PlaygroundFailure(code="configuration_too_large")
                if stopped.is_set():
                    return PlaygroundFailure(code="cancelled")
                process = subprocess.Popen(
                    [str(self.python), "-P", "-m", "modelforge.playground_worker",
                     str(self.runtime_dir), folder, str(reply.fileno())],
                    cwd=path, env={
                        **worker_environment(), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    },
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, pass_fds=(lock, reply.fileno()),
                )
                try:
                    if failure := _run_process(process, serialized, stopped):
                        return failure
                except BaseException:
                    _stop_process(process)
                    raise
                reply.seek(0)
                raw = reply.read(PLAYGROUND_REPLY_BYTES + 1)
                if len(raw) > PLAYGROUND_REPLY_BYTES:
                    return PlaygroundFailure(code="generation_failed")
                return _REPLY.validate_json(raw)
        finally:
            os.close(lock)


playground_router = APIRouter(prefix="/api/playground", tags=["playground"])


@playground_router.get("/availability")
def availability(request: Request) -> JSONResponse:
    return JSONResponse({"available": request.app.state.prompt_playground is not None}, headers=_HEADERS)


def _error(code: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": _MESSAGES[code]}, status_code=_STATUS[code], headers=_HEADERS)


@playground_router.post("/{run_id}", response_model=PlaygroundResult)
async def compare_prompt(run_id: str, request: Request) -> JSONResponse:
    service: PromptPlayground | None = request.app.state.prompt_playground
    if service is None:
        return _error("unavailable")
    # Bound bytes before parsing and don't echo rejected request data in error messages.
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        return _error("invalid_prompt")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > PLAYGROUND_INPUT_BYTES:
                return _error("invalid_prompt")
            body.extend(chunk)
    except ClientDisconnect:
        return _error("cancelled")
    try:
        prompt = PlaygroundPrompt.model_validate_json(body)
    except ValidationError:
        return _error("invalid_prompt")
    stopped = Event()

    async def watch_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass
        stopped.set()

    watcher = asyncio.create_task(watch_disconnect())
    try:
        outcome = await run_in_threadpool(service.compare, run_id, prompt, stopped=stopped)
    finally:
        stopped.set()
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher
    if isinstance(outcome, PlaygroundFailure):
        return _error(outcome.code)
    return JSONResponse(outcome.model_dump(mode="json"), headers=_HEADERS)
