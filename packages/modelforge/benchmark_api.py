"""Workbench interface for explicitly configured, curated local benchmark workers."""
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from .adapter_export import build_export
from .benchmark_canary import TASKS
from .benchmark_canary_errors import CanaryRefused
from .benchmark_canary_worker import _check_recipe
from .benchmark_jobs import save
from .job_api import Coordinator, _JobRoute, _published_export
from .process_lock import is_locked, try_lock

router = APIRouter(prefix="/api/runs/{run_id}/benchmarks", route_class=_JobRoute, tags=["benchmarks"])
ENV = ("MODELFORGE_BENCHMARK_PYTHON", "MODELFORGE_BENCHMARK_ARC", "MODELFORGE_BENCHMARK_IFEVAL", "MODELFORGE_BENCHMARK_LOCK")


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    task: Literal["both", "arc_challenge", "ifeval"] = "both"
    scope: Literal["diagnostic", "full"] = "diagnostic"


def paths():
    values = [Path(os.environ.get(k, "")) for k in ENV]
    return values if all(p.is_absolute() and p.is_file() for p in values) and os.access(values[0], os.X_OK) else None


def root(coordinator, run_id):
    # Validate the run ID through the ledger before using it as a directory name.
    run = coordinator.ledger.get(run_id)
    return coordinator.ledger.artifacts.root / "benchmarks" / run.run_id


def status(folder):
    spec = json.loads((folder / "spec.json").read_text())
    done = folder / "report.json"
    active = is_locked(folder / "worker.lock")
    state = {"status":"pausing" if (folder / "stop").exists() else "running"} if active else {"status":"interrupted"}
    if not active and (folder / "end.json").is_file():
        state = json.loads((folder / "end.json").read_text())
    if done.is_file():
        report = json.loads(done.read_text())
        state = {"status":"completed" if all(all(task["scores"] is not None for task in leg.values())
                                            for leg in report["summaries"].values()) else "incomplete",
                 "summaries":report["summaries"], "delta":report["adapter_minus_base"],
                 "changes_count":len(report.get("changed_cases",[])), "changes":report.get("changed_cases",[])[:20],
                 "protocol_sha256":report["protocol_sha256"]}
    count = 0
    if (folder / "progress.sqlite").exists():
        try:
            with sqlite3.connect((folder / "progress.sqlite").as_uri()+"?mode=ro", uri=True) as db:
                count = db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
        except sqlite3.OperationalError:
            pass  # Worker is initializing.
    return {**spec, **state, "completed_cases":count}


def launch(folder, config, fd):
    python, arc, ifeval, lock = config
    # The child keeps the inherited lock through completion; no PID guessing on restart.
    from threading import Thread
    allowed = {"HOME","PATH","LANG","LC_ALL","CUDA_VISIBLE_DEVICES","LD_LIBRARY_PATH","TMPDIR","CC","HF_HOME",
               "HF_HUB_CACHE","XDG_STATE_HOME","XDG_CACHE_HOME","NLTK_DATA"}
    env = {k:v for k,v in os.environ.items() if k in allowed}
    p = subprocess.Popen([str(python), "-I","-m","modelforge.benchmark_jobs", str(folder),str(arc),str(ifeval),str(lock)],
                         env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, pass_fds=(fd,))
    Thread(target=p.wait, daemon=True).start()


@router.get("", operation_id="getPublicBenchmarks")
def catalog(run_id: str, coordinator: Coordinator, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    _, _, _, manifest = _published_export(run_id, coordinator)
    folder = root(coordinator, run_id)
    reason = None
    try:
        _check_recipe(manifest)
    except CanaryRefused as e:
        reason = str(e)
    if not paths() and not reason:
        reason = "Set up the separate pinned harness environment and local benchmark inputs on the GPU machine."
    jobs = [status(f) for f in sorted(folder.iterdir()) if (f / "spec.json").is_file()] if folder.is_dir() else []
    return {"ready":reason is None,"reason":reason,"jobs":jobs}


@router.post("", operation_id="startPublicBenchmark", status_code=202)
def start(run_id: str, body: Start, coordinator: Coordinator) -> dict:
    store, ref, raw, manifest = _published_export(run_id, coordinator)
    try:
        _check_recipe(manifest)
    except CanaryRefused as e:
        raise HTTPException(409, str(e)) from e
    config = paths()
    if not config:
        raise HTTPException(409, "Configure the benchmark environment and pinned files first.")
    folder = root(coordinator,run_id) / str(body.request_id)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = try_lock(folder / "worker.lock")
    spec = {"id":str(body.request_id), "tasks":list(TASKS) if body.task=="both" else [body.task],"scope":body.scope,
            "manifest_sha256":ref.sha256}
    try:
        if (folder / "spec.json").exists():
            if json.loads((folder / "spec.json").read_text()) != spec:
                raise HTTPException(409, "Request ID is already bound to a different protocol.")
            return status(folder)
        if fd is None:
            raise HTTPException(409, "This benchmark is being prepared.")
        handle, _, _ = build_export(store, ref, raw, manifest)
        with handle, (folder / "adapter.zip").open("wb") as out:
            shutil.copyfileobj(handle, out, 1024*1024)
        save(folder / "spec.json",spec)
        launch(folder,config,fd)
        return status(folder)
    finally:
        if fd is not None:
            os.close(fd)


@router.post("/{job_id}/{action}", operation_id="controlPublicBenchmark")
def control(run_id: str, job_id: UUID, action: Literal["pause","resume"], coordinator: Coordinator) -> dict:
    folder = root(coordinator,run_id) / str(job_id)
    if not (folder / "spec.json").is_file():
        raise HTTPException(404, "Benchmark not found.")
    fd = try_lock(folder / "worker.lock")
    try:
        if (folder / "report.json").exists():
            return status(folder)
        if action == "pause" and fd is None:
            (folder / "stop").touch()
        elif action == "resume" and fd is not None:
            config = paths()
            if not config:
                raise HTTPException(409, "Restore the pinned benchmark environment before resuming.")
            (folder / "stop").unlink(missing_ok=True)
            (folder / "end.json").unlink(missing_ok=True)
            launch(folder, config, fd)
        return status(folder)
    finally:
        if fd is not None:
            os.close(fd)


@router.get("/{job_id}/report", operation_id="downloadPublicBenchmark")
def report(run_id: str, job_id: UUID, coordinator: Coordinator) -> FileResponse:
    p = root(coordinator,run_id) / str(job_id) / "report.json"
    if not p.is_file():
        raise HTTPException(404, "No published report.")
    return FileResponse(p, media_type="application/json",filename=f"benchmark-{job_id}.json",headers={"Cache-Control":"no-store"})
