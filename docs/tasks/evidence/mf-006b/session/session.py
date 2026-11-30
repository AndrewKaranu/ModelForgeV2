"""Run MF-006b's GPU acceptance checks through the app's HTTP API.

    python3 session.py CHECK [CHECK ...]

Uses only the standard library. SESSION is the session folder, and SOURCE is the checkout in it.
Each check saves its named results in evidence/results/CHECK.json. A check passes only if
every result does. Raw output goes in evidence/private, and must never be committed.

Set REHEARSAL to use stand-in ML libraries without a GPU. A rehearsal only tests this script.
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

SESSION, SOURCE = Path(os.environ["SESSION"]), Path(os.environ["SOURCE"])
REHEARSAL = os.environ.get("REHEARSAL")
EVIDENCE = SESSION / "evidence"
PRIVATE, RESULTS, RUNS = EVIDENCE / "private", EVIDENCE / "results", EVIDENCE / "runs"
FIXTURES = SOURCE / "runtimes/unsloth/fixtures"
RUNTIME = SOURCE / "runtimes/unsloth"
MF003A = SOURCE / "docs/tasks/evidence/mf-003a"
GPU_LOCK = Path(os.environ["XDG_STATE_HOME"]) / "modelforge/gpu-0.lock"
RECIPE = {"recipe_id": "llama-3.2-1b-instruct-qlora", "recipe_version": 2}
ENDED = {"succeeded", "failed", "cancelled", "interrupted"}
LONG = {"max_steps": 120, "save_every_steps": 10, "eval_every_steps": 10}
TRUNCATED = "We shall truncate"


def as_json(value, indent=None):
    """A failed condition can hold a set or another type that JSON doesn't have."""
    return json.dumps(value, indent=indent, default=lambda item: sorted(item) if isinstance(item, set) else repr(item))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(as_json(value, indent=1) + "\n")


def load(path):
    return json.loads(path.read_text())


def wait_for(condition, seconds, what):
    deadline = time.monotonic() + seconds
    while not (found := condition()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for {what}")
        time.sleep(0.1)
    return found


def tested_code():
    """The exact commit and scripts behind a result, so a change partway through can't be missed."""
    git = lambda *arguments: subprocess.run(
        ["git", *arguments], cwd=SOURCE, capture_output=True, text=True, check=True).stdout.strip()
    scripts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(Path(__file__).resolve().parent.glob("*.py"))}
    if REHEARSAL:
        return {"scripts": scripts, "commit": None, "changed_files": None}
    # This includes any file that was changed, but not new files. Unsloth can add its generated code.
    return {"scripts": scripts, "commit": git("rev-parse", "HEAD"),
            "changed_files": git("status", "--short", "--untracked-files=no").splitlines()}


class Check:
    """Named conditions. Anything unexpected, including an error, fails the check."""

    def __init__(self, name):
        self.name, self.conditions, self.details, self.code = name, {}, {}, tested_code()

    def expect(self, condition, found, wanted=True):
        assert condition not in self.conditions, condition
        self.conditions[condition] = found == wanted
        if found != wanted:
            self.details[f"FAILED {condition}"] = {"found": found, "wanted": wanted}

    def finish(self, error=None):
        if error is None and tested_code() != self.code:
            error = "The scripts or the checkout changed during this check"
        passed = error is None and bool(self.conditions) and all(self.conditions.values())
        save(RESULTS / f"{self.name}.json", {
            "check": self.name, "passed": passed, "rehearsal": bool(REHEARSAL), "error": error, **self.code,
            "conditions": self.conditions, "details": self.details,
        })
        print(f"{'PASS' if passed else 'FAIL'} {self.name} "
              f"({sum(self.conditions.values())}/{len(self.conditions)})", error or "", flush=True)
        for name, found in self.conditions.items():
            if not found:
                print("   ", name, as_json(self.details.get(f"FAILED {name}"))[:600], flush=True)
        return passed


# ==================== Processes and locks ====================


def processes(attempt):
    """This attempt's processes, found by its folder in their commands."""
    listing = subprocess.run(["ps", "-axo", "pid=,pgid=,command="], capture_output=True, text=True, check=True).stdout
    found = []
    for line in listing.splitlines():
        pid, pgid, command = line.split(None, 2)
        if f"/attempts/{attempt}" in command and "sft_" + "supervisor" in command or re.search(
                rf"(sft_stage|fake_stage)\.py .*/attempts/{attempt}$", command):
            found.append((int(pid), int(pgid), command))
    return found


def supervisor(attempt):
    """The supervisor leads the attempt's process group. Its guard has the same command."""
    (found,) = [pid for pid, pgid, command in processes(attempt) if pid == pgid and "sft_supervisor" in command]
    return found


def stage(attempt, name):
    found = [pid for pid, _, command in processes(attempt)
             if re.search(rf"(sft_stage|fake_stage)\.py (\S+ )?{name} \S*/attempts/{attempt}$", command)]
    return found[0] if len(found) == 1 else None


def held(path):
    """Whether any process holds a lock. A lock file that doesn't exist isn't held."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)


def digest(folder):
    """One hash of every path, link target, and file in a folder."""
    total = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        total.update(str(path.relative_to(folder)).encode() + b"\0")
        if path.is_symlink():
            total.update(os.readlink(path).encode())
        elif path.is_file():
            with path.open("rb") as stream:
                total.update(hashlib.file_digest(stream, "sha256").digest())
    return total.hexdigest()


# ==================== Controller and API ====================


class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {json.dumps(body)[:500]}")
        self.status, self.body = status, body


class App:
    """One controller. Using it with `with` always stops the controller, but never its workers."""

    def __init__(self, label, data="data", port=8010, runtime=RUNTIME, wrapper=(), environment=None):
        self.label, self.data, self.port, self.runtime = label, SESSION / data, port, runtime
        self.wrapper, self.environment, self.process = tuple(wrapper), environment or {}, None

    def start(self):
        factory = "rehearsal_app:create" if REHEARSAL else "modelforge.api:local_app"
        command = [*self.wrapper, str(SOURCE / ".venv/bin/python"), "-m", "uvicorn", factory, "--factory",
                   "--host", "127.0.0.1", "--port", str(self.port)]
        environment = {**os.environ, "MODELFORGE_DATA_DIR": str(self.data),
                       "MODELFORGE_SFT_RUNTIME": str(self.runtime), **self.environment}
        PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (PRIVATE / f"controller-{self.label}.log").open("ab") as log:
            self.process = subprocess.Popen(
                command, cwd=SOURCE, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True)
        wait_for(self._healthy, 60, f"the {self.label} controller")
        return self

    def _healthy(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"The {self.label} controller stopped. See its private log.")
        try:
            return self.call("GET", "/health")["status"] == "ok"
        except OSError:
            return False

    def stop(self, how=signal.SIGTERM):
        if self.process is not None and self.process.poll() is None:
            # Popen hasn't collected this process, so its ID can't belong to anything else.
            self.process.send_signal(how)
            self.process.wait(timeout=60)

    __enter__ = start

    def __exit__(self, *_):
        self.stop()

    def call(self, method, path, body=None, headers=None, raw=None):
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        kind = {"Content-Type": "application/json"} if body is not None else {}
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api{path}", data=data, method=method, headers={**kind, **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ApiError(error.code, json.loads(error.read() or b"null")) from None

    def import_dataset(self, path, name):
        """Import and publish a file, then get its reference, all through the API."""
        boundary = uuid.uuid4().hex
        raw = (f'--{boundary}\r\nContent-Disposition: form-data; name="format_hint"\r\n\r\nmessages_jsonl\r\n'
               f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{Path(path).name}"\r\n'
               "Content-Type: application/octet-stream\r\n\r\n").encode()
        raw += Path(path).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        route = "/datasets/imports/" + self.call(
            "POST", "/datasets/imports", raw=raw,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})["import_id"]
        status = wait_for(lambda: (s := self.call("GET", route))["state"] != "validating" and s, 60, f"the {name} import")
        if status["state"] != "ready" or status["validation"]["rejected_rows"]:
            raise RuntimeError(f"The {name} import has problems: {json.dumps(status)[:500]}")
        manifest = self.call("POST", f"{route}/publish", {"name": name}, {"Idempotency-Key": f"import-{name}"})
        return self.call("GET", f"/datasets/{manifest['dataset_id']}/versions/{manifest['version_id']}/ref")

    def submit(self, key, train, validation, settings):
        sft = {"schema_version": 1, "method": "sft_lora", "recipe": RECIPE, "train_dataset": train, "settings": settings}
        if validation is not None:
            sft["validation_dataset"] = validation
        return self.call("POST", "/runs", {"kind": "sft", "sft": sft}, {"Idempotency-Key": key})

    def run(self, run_id):
        return self.call("GET", f"/runs/{run_id}")

    def retry(self, run_id, start=None):
        return self.call("POST", f"/runs/{run_id}/retry", start)

    def finish(self, run_id, seconds=900):
        """Wait until the run has ended and every worker process is confirmed gone."""
        def ended():
            run = self.run(run_id)
            return run if run["state"] in ENDED and not run["worker_active"] else None
        return wait_for(ended, seconds, f"run {run_id}")

    def pages(self, path, name):
        found, cursor = [], 0
        while True:
            page = self.call("GET", f"{path}?{'after' if name == 'events' else 'offset'}={cursor}&limit=100")
            found += page[name]
            if name == "events":
                if not page["has_more"]:
                    return found
                cursor = page["next_after"]
            elif page["next_offset"] is None:
                return found
            else:
                cursor = page["next_offset"]

    def events(self, run_id):
        return self.pages(f"/runs/{run_id}/events", "events")

    def attempts(self, run_id):
        """Oldest first. The API lists the newest first."""
        return sorted(self.pages(f"/runs/{run_id}/attempts", "attempts"), key=lambda attempt: attempt["number"])

    def checkpoints(self, run_id, available=True):
        """Oldest step first."""
        found = self.pages(f"/runs/{run_id}/checkpoints", "checkpoints")
        return sorted((c for c in found if c["available"] or not available), key=lambda c: c["global_step"])

    def model(self, run_id):
        return self.call("GET", f"/runs/{run_id}/artifact")

    def output(self, run_id, attempt_id, offset=0):
        text = ""
        while True:
            page = self.call("GET", f"/runs/{run_id}/attempts/{attempt_id}/output?offset={offset}")
            text += page["text"]
            if page["next_offset"] == offset:
                return text, offset, page["complete"]
            offset = page["next_offset"]

    def wait_for_step(self, run_id, step, checkpoint=None):
        def ready():
            if (run := self.run(run_id))["state"] in ENDED:
                raise RuntimeError(f"The run ended too early: {run['state']} {run['error']}")
            saved = checkpoint is None or any(c["global_step"] >= checkpoint for c in self.checkpoints(run_id, False))
            return saved and max(losses(self.events(run_id)), default=0) >= step
        wait_for(ready, 300, f"step {step}")

    def export(self, label, run_id):
        """Save what the API shows about a run. Worker output goes in the private folder."""
        folder, run, attempts = RUNS / label, self.run(run_id), self.attempts(run_id)
        shutil.rmtree(folder, ignore_errors=True)
        save(folder / "run.json", run)
        save(folder / "events.json", self.events(run_id))
        save(folder / "attempts.json", attempts)
        save(folder / "checkpoints.json", self.checkpoints(run_id, False))
        if run["state"] == "succeeded":
            save(folder / "model.json", self.model(run_id))
        for attempt in attempts:
            route = f"/runs/{run_id}/attempts/{attempt['attempt_id']}"
            try:
                save(folder / f"preflight-{attempt['number']}.json", self.call("GET", f"{route}/preflight"))
            except ApiError as error:
                if error.body["code"] != "preflight_not_found":
                    raise
            try:
                text = self.output(run_id, attempt["attempt_id"])[0]
            except ApiError as error:
                if error.body["code"] != "output_not_found":
                    raise
            else:
                (PRIVATE / f"output-{label}-{attempt['number']}.log").write_text(text)


# ==================== Comparing runs ====================


def payloads(events, kind, attempt=None):
    return [e["payload"] for e in events
            if e["payload"]["type"] == kind and attempt in (None, e["attempt_id"])]


def losses(events, name="loss", attempt=None):
    """The latest value for each step."""
    return {p["step"]: p[name] for p in payloads(events, "metric", attempt) if p.get(name) is not None}


def in_order(events):
    numbers = [e["sequence"] for e in events]
    return bool(numbers) and numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def files(model):
    return {f["path"]: f["artifact"]["sha256"] for f in model["files"]}


def adapter(model):
    return files(model)["adapter_model.safetensors"]


def prompt_checks(events):
    found = {}
    for payload in payloads(events, "log"):
        if match := re.fullmatch(r"Prompt check \((\w+)\): (\{.*\})", payload["text"]):
            found.setdefault(match[1], []).append(json.loads(match[2]))
    return found


def refs():
    return load(SESSION / "refs.json")


def expect_complete(check, app, label, run_id, steps):
    """What every successful run must show. Returns its events and model."""
    run, events, model, attempts = app.run(run_id), app.events(run_id), app.model(run_id), app.attempts(run_id)
    last = attempts[-1]
    check.expect(f"{label}: succeeded", (run["state"], run["error"]), ("succeeded", None))
    check.expect(f"{label}: no missing or repeated events", in_order(events))
    check.expect(f"{label}: every step has a loss", sorted(losses(events)), list(range(1, steps + 1)))
    check.expect(f"{label}: published once", len(payloads(events, "artifact_ready")), 1)
    check.expect(f"{label}: the model is linked to the last attempt",
                 (model["run_id"], model["attempt_id"]), (run_id, last["attempt_id"]))
    check.expect(f"{label}: the model has that attempt's saved config and runtime",
                 (model["resolved_config"], model["runtime"]), (last["resolved_config"], last["runtime"]))
    prompts = prompt_checks(events)
    check.expect(f"{label}: both stages checked the prompt", sorted(prompts), ["train", "verify"])
    records = [record for found in prompts.values() for record in found]
    check.expect(f"{label}: every prompt check is the same", all(r == records[0] for r in records))
    check.expect(f"{label}: the model has the same prompt hash",
                 model["verification"]["prompt_sha256"], records[0]["prompt_sha256"])
    app.export(label, run_id)
    return events, model


def expect_same(check, label, reference, result, start=0):
    """Compare every loss after `start`, the final metrics, and the adapter with an uninterrupted run."""
    (events, model), (new_events, new_model) = reference, result
    for name in ("loss", "eval_loss"):
        old, new = ({s: v for s, v in losses(found, name).items() if s > start} for found in (events, new_events))
        check.expect(f"{label}: every {name} after step {start} matches", new, old)
    for name in ("final_train_loss", "final_eval_loss", "global_steps", "supervised_tokens"):
        check.expect(f"{label}: {name} matches", new_model["metrics"][name], model["metrics"][name])
    check.expect(f"{label}: the adapter is identical", adapter(new_model), adapter(model))


def saved_run(label):
    return load(RUNS / label / "events.json"), load(RUNS / label / "model.json")


def wait_until_stopped(check, label, attempt):
    """Wait until every process has exited and both locks are free. Do this before any retry.

    A killed process loses its command before it closes its files, so it can hold its locks for a
    moment after `processes` stops finding it. Returns the last time a lock was seen held.
    """
    locks = (SESSION / "data/attempts" / attempt / "attempt.lock", GPU_LOCK)
    started, last_held = time.monotonic(), None

    def stopped():
        nonlocal last_held
        now = datetime.now(UTC)
        if any(held(path) for path in locks):
            # The lock was still held after this time, so the comparison can't be too strict.
            last_held = now
            return False
        return not processes(attempt)

    wait_for(stopped, 30, "the attempt's processes and locks")
    check.details[f"{label}: seconds until every process exited and both locks were free"] = round(
        time.monotonic() - started, 2)
    for name, path in zip(("attempt", "GPU"), locks, strict=True):
        check.expect(f"{label}: the {name} lock is free before any retry", held(path), False)
    return last_held


def expect_released_after(check, label, app, run_id, last_held):
    """The app must wait for the locks, not just for processes to disappear."""
    released = datetime.fromisoformat(app.attempts(run_id)[0]["released_at"])
    check.expect(f"{label}: the attempt was released only after its locks were free",
                 last_held is None or released > last_held)
    check.details[f"{label}: a lock was seen held after the kill"] = last_held is not None


# ==================== Checks ====================


def setup(check):
    """Import both datasets through the API, the way the web app would."""
    with App("setup") as app:
        found = {name: app.import_dataset(FIXTURES / f"spike-{name}.messages.jsonl", name)
                 for name in ("train", "validation")}
        save(SESSION / "refs.json", found)
        for name, rows in (("train", 96), ("validation", 16)):
            ref = found[name]
            manifest = app.call("GET", f"/datasets/{ref['dataset_id']}/versions/{ref['version_id']}")
            check.expect(f"every {name} row was imported", manifest["validation"],
                         {"total_rows": rows, "accepted_rows": rows, "rejected_rows": 0})


def g1(check):
    """A missing compiler or missing headers are reported before training. G3 covers normal preflight."""
    if REHEARSAL:
        check.expect("skipped in rehearsals, because it needs Linux", True)
        return
    include = subprocess.run(
        [str(RUNTIME / ".venv/bin/python"), "-c",
         "from modelforge.worker_preflight import python_include; print(python_include())"],
        capture_output=True, text=True, check=True).stdout.strip()
    empty = SESSION / "tools/empty"
    empty.mkdir(parents=True, exist_ok=True)
    # Only this controller and its workers see the mount. System files don't change.
    hide = ("unshare", "-rm", "/bin/bash", "-c", 'mount --bind "$0" "$1" && shift && exec "$@"', str(empty), include)
    for label, code, wrapper in (
        ("no-compiler", "compiler_missing", ("env", f"PATH={empty}")), ("no-headers", "python_headers_missing", hide),
    ):
        with App(f"g1-{label}", wrapper=wrapper) as app:
            run = app.finish(app.submit(f"g1-{label}", *refs().values(), {})["run_id"])
            events, (attempt,) = app.events(run["run_id"]), app.attempts(run["run_id"])
            report = app.call("GET", f"/runs/{run['run_id']}/attempts/{attempt['attempt_id']}/preflight")
            app.export(f"g1-{label}", run["run_id"])
        check.expect(f"{label}: interrupted", (run["state"], run["error"]["code"]), ("interrupted", "worker_incompatible"))
        check.expect(f"{label}: only that problem is reported", [i["code"] for i in report["worker_issues"]], [code])
        check.expect(f"{label}: no values were saved", payloads(events, "attempt_pinned"), [])
    check.expect("the headers are still there outside the mount", (Path(include) / "Python.h").is_file())


def g3(check):
    """A standard 30-step run. On the GPU, it must match MF-003a exactly."""
    with App("g3") as app:
        run_id = app.submit("g3", *refs().values(), {})["run_id"]
        app.finish(run_id)
        events, model = expect_complete(check, app, "g3", run_id, 30)
        (attempt,) = app.attempts(run_id)
        route = f"/runs/{run_id}/attempts/{attempt['attempt_id']}"
        check.expect("preflight passed", app.call("GET", f"{route}/preflight")["passed"])
    kinds = [e["payload"]["type"] for e in events]
    check.expect("the saved values come before any metric", kinds.index("attempt_pinned") < kinds.index("metric"))
    check.expect("checkpoints were saved at steps 10, 20, and 30",
                 [p["global_step"] for p in payloads(events, "checkpoint_saved")], [10, 20, 30])
    if REHEARSAL:
        return
    metrics = [json.loads(line) for line in (MF003A / "run_a-metrics.jsonl").read_text().splitlines()]
    for name in ("loss", "eval_loss"):
        check.expect(f"every {name} matches MF-003a", losses(events, name),
                     {m["step"]: m[name] for m in metrics if m.get(name) is not None})
    before = load(MF003A / "model-artifact.manifest.json")
    check.expect("the adapter is identical to MF-003a's", adapter(model), adapter(before))
    check.expect("the runtime ID is the same as MF-003a's", model["runtime"]["runtime_id"], before["runtime"]["runtime_id"])
    check.details["model files identical to MF-003a's"] = {
        path: value == files(before).get(path) for path, value in files(model).items()}


def g4(check):
    """Kill the controller during training. Compare the result with an uninterrupted run."""
    with App("g4") as app:
        reference = app.submit("g4-reference", *refs().values(), LONG)["run_id"]
        app.finish(reference)
        expected = expect_complete(check, app, "g4-reference", reference, 120)

        run_id = app.submit("g4", *refs().values(), LONG)["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        # A client that keeps reading events, as a browser would.
        client = subprocess.Popen([sys.executable, "-c", (
            "import sys, time, urllib.request\n"
            "while True: urllib.request.urlopen(sys.argv[1]).read(); time.sleep(0.2)"
        ), f"http://127.0.0.1:{app.port}/api/runs/{run_id}/events"], stderr=subprocess.DEVNULL)
        try:
            app.wait_for_step(run_id, 25)
        finally:
            client.kill()
            client.wait()
        before, workers = app.events(run_id), sorted(pid for pid, *_ in processes(attempt))
        app.stop(signal.SIGKILL)
        journal = SESSION / "data/attempts" / attempt / "journal.jsonl"
        steps = lambda: journal.read_bytes().count(b'"type":"metric"')
        at_kill = steps()
        wait_for(lambda: steps() >= at_kill + 20, 120, "training to continue without a controller")
        check.expect("the same workers kept running", sorted(pid for pid, *_ in processes(attempt)), workers)
        app.start()
        app.finish(run_id)
        result = expect_complete(check, app, "g4", run_id, 120)
        check.expect("the same attempt finished", [a["attempt_id"] for a in app.attempts(run_id)], [attempt])
        check.expect("earlier events didn't change", result[0][:len(before)], before)
        reported = [p["step"] for p in payloads(result[0], "metric") if p.get("loss") is not None]
        check.expect("each step was reported once, in order", reported, list(range(1, 121)))
        expect_same(check, "g4", expected, result)


def g5(check):
    """Kill every worker process after a checkpoint, then retry."""
    with App("g5") as app:
        run_id = app.submit("g5", *refs().values(), LONG)["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        app.wait_for_step(run_id, 33, checkpoint=30)
        leader = supervisor(attempt)
        groups = {pgid for _, pgid, _ in processes(attempt)}
        check.expect("every worker process is in the supervisor's group", groups, {leader})
        os.killpg(leader, signal.SIGKILL)
        last_held = wait_until_stopped(check, "g5", attempt)
        run = app.finish(run_id)
        expect_released_after(check, "g5", app, run_id, last_held)
        check.expect("interrupted, and can be retried", (run["state"], run["error"]["code"], run["error"]["retryable"]),
                     ("interrupted", "worker_disconnected", True))
        before, newest = app.events(run_id), app.checkpoints(run_id)[-1]
        check.details["last step before the kill"] = max(losses(before))
        check.details["newest checkpoint"] = newest["global_step"]

        second = app.retry(run_id)["attempt_id"]
        app.finish(run_id)
        result = expect_complete(check, app, "g5", run_id, 120)
        first_saved, second_saved = app.attempts(run_id)
        check.expect("the retry started from the newest checkpoint", second_saved["start_checkpoint_id"], newest["checkpoint_id"])
        (pinned,) = payloads(result[0], "attempt_pinned", second)
        check.expect("the retry started at that checkpoint's step", pinned["start_step"], newest["global_step"])
        check.expect("the retry trained only the later steps", sorted(losses(result[0], attempt=second)),
                     list(range(newest["global_step"] + 1, 121)))
        for name in ("resolved_config", "runtime"):
            check.expect(f"both attempts have the same saved {name}", second_saved[name], first_saved[name])
        check.expect("the first attempt's events didn't change", result[0][:len(before)], before)
        expect_same(check, "g5", saved_run("g4-reference"), result)


def g6(check):
    """Kill only the supervisor. Separately, let a run finish while the controller is stopped."""
    with App("g6") as app:
        run_id = app.submit("g6-supervisor", *refs().values(), {})["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        app.wait_for_step(run_id, 12, checkpoint=10)
        check.expect("the train stage was running", stage(attempt, "train") is not None)
        check.expect("the GPU lock was held", held(GPU_LOCK))
        os.kill(supervisor(attempt), signal.SIGKILL)
        last_held = wait_until_stopped(check, "supervisor", attempt)
        run = app.finish(run_id)
        expect_released_after(check, "supervisor", app, run_id, last_held)
        check.expect("supervisor: interrupted, and can be retried",
                     (run["state"], run["error"]["code"], run["error"]["retryable"]),
                     ("interrupted", "worker_disconnected", True))
        app.retry(run_id)
        app.finish(run_id)
        expect_same(check, "supervisor", saved_run("g3"), expect_complete(check, app, "g6-supervisor", run_id, 30))

        run_id = app.submit("g6-finished", *refs().values(), {})["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        app.wait_for_step(run_id, 5)
        app.stop()
        journal = SESSION / "data/attempts" / attempt / "journal.jsonl"
        wait_for(lambda: not processes(attempt), 300, "the worker to finish")
        last = json.loads(journal.read_text().splitlines()[-1])["body"]["type"]
        check.expect("the worker finished while the controller was stopped", last, "model_saved")
        app.start()
        app.finish(run_id)
        result = expect_complete(check, app, "g6-finished", run_id, 30)
        check.expect("no other attempt was started", [a["attempt_id"] for a in app.attempts(run_id)], [attempt])
        expect_same(check, "finished", saved_run("g3"), result)


def g7(check):
    """Cancel while another run is queued. Separately, use the GPU from two controllers."""
    with App("g7") as app:
        cancelled = app.submit("g7-cancelled", *refs().values(), LONG)["run_id"]
        queued = app.submit("g7-queued", *refs().values(), {"max_steps": 5, "save_every_steps": 5})["run_id"]
        attempt = app.run(cancelled)["attempt_id"]
        app.wait_for_step(cancelled, 12, checkpoint=10)
        check.expect("the second run waited", app.run(queued)["state"], "queued")
        check.expect("cancelling took effect immediately",
                     app.call("POST", f"/runs/{cancelled}/cancel")["state"], "cancelled")
        before, saved = app.events(cancelled), app.checkpoints(cancelled, False)
        wait_for(lambda: not app.run(cancelled)["worker_active"], 120, "the cancelled worker to stop")
        app.finish(queued)
        expect_complete(check, app, "g7-queued", queued, 5)
        check.expect("no events were added after cancelling", app.events(cancelled), before)
        check.expect("no checkpoints were added after cancelling", app.checkpoints(cancelled, False), saved)
        check.expect("the cancelled run has no model", app.run(cancelled)["artifact"], None)
        (old,), (new,) = app.attempts(cancelled), app.attempts(queued)
        check.expect("the next worker started only after the cancelled one had exited", old["released_at"] <= new["launched_at"])
        check.expect("the cancelled attempt has no processes left", processes(attempt), [])
        app.export("g7-cancelled", cancelled)

        with App("g7-second", data="data-second", port=8011) as second:
            other = [second.import_dataset(FIXTURES / f"spike-{name}.messages.jsonl", name)
                     for name in ("train", "validation")]
            first_id = app.submit("g7-first", *refs().values(), LONG)["run_id"]
            app.wait_for_step(first_id, 2)
            busy_id = second.submit("g7-busy", *other, {"max_steps": 5, "save_every_steps": 5})["run_id"]
            busy = second.finish(busy_id)
            (attempt,) = second.attempts(busy_id)
            report = second.call("GET", f"/runs/{busy_id}/attempts/{attempt['attempt_id']}/preflight")
            check.expect("the second controller's run was interrupted",
                         (busy["state"], busy["error"]["code"]), ("interrupted", "worker_incompatible"))
            check.expect("it only reports that the GPU is busy", [i["code"] for i in report["worker_issues"]], ["gpu_busy"])
            check.expect("the first run wasn't affected", app.run(first_id)["state"], "running")
            app.call("POST", f"/runs/{first_id}/cancel")
            app.finish(first_id)
            second.retry(busy_id)
            second.finish(busy_id)
            expect_complete(check, second, "g7-busy", busy_id, 5)


def interrupted_source():
    """A run stopped after checkpoints 10 and 20. G8 and G9 use copies of it."""
    path = SESSION / "source.json"
    if not path.exists():
        with App("source") as app:
            run_id = app.submit("source", *refs().values(), {})["run_id"]
            attempt = app.run(run_id)["attempt_id"]
            app.wait_for_step(run_id, 21, checkpoint=20)
            os.kill(stage(attempt, "train"), signal.SIGKILL)
            run = app.finish(run_id)
            steps = [c["global_step"] for c in app.checkpoints(run_id)]
            if run["state"] != "interrupted" or steps != [10, 20]:
                raise RuntimeError(f"The source run isn't usable: {run['state']}, checkpoints {steps}")
            save(path, {"run_id": run_id, "checkpoints": {c["global_step"]: c for c in app.checkpoints(run_id)}})
    found = load(path)
    return found["run_id"], found["checkpoints"]["10"], found["checkpoints"]["20"]


def copy_data(name):
    """No controller is running, so this copy is complete. Nothing is linked to the original."""
    target = SESSION / name
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(SESSION / "data", target, symlinks=True)
    return target


def expect_refused(check, label, app, run_id, wanted, launched):
    """Retry from the newest checkpoint. It must be refused, and nothing may be used in its place."""
    newest = app.checkpoints(run_id)[-1]["checkpoint_id"]
    attempt = app.retry(run_id)["attempt_id"]
    run = app.finish(run_id)
    saved = app.attempts(run_id)[-1]
    events = app.events(run_id)
    check.expect(f"{label}: refused", (run["state"], run["error"]["code"], run["error"]["retryable"]),
                 ("interrupted", wanted, True))
    check.expect(f"{label}: no other checkpoint was used", saved["start_checkpoint_id"], newest)
    check.expect(f"{label}: a worker was launched", saved["launched_at"] is not None, launched)
    check.expect(f"{label}: no values were saved", payloads(events, "attempt_pinned", attempt), [])
    check.expect(f"{label}: training never started",
                 [p["to_state"] for p in payloads(events, "state_changed", attempt) if p["to_state"] == "running"], [])
    check.expect(f"{label}: no new metrics or checkpoints",
                 payloads(events, "metric", attempt) + payloads(events, "checkpoint_saved", attempt), [])
    return attempt


def g8(check):
    """Damage the newest checkpoint in a copy. An older one still works."""
    run_id, older, newest = interrupted_source()
    original = digest(SESSION / "data")
    data = copy_data("data-g8")
    damaged = data / "checkpoints" / newest["checkpoint_id"] / "optimizer.pt"
    content = bytearray(damaged.read_bytes())
    content[len(content) // 2] ^= 1
    damaged.write_bytes(content)
    with App("g8", data="data-g8", port=8012) as app:
        expect_refused(check, "damaged", app, run_id, "checkpoint_invalid", launched=False)
        app.retry(run_id, {"start_from": "checkpoint", "checkpoint_id": older["checkpoint_id"]})
        app.finish(run_id)
        expect_same(check, "older checkpoint", saved_run("g3"), expect_complete(check, app, "g8", run_id, 30))
        check.expect("it started from the older checkpoint",
                     app.attempts(run_id)[-1]["start_checkpoint_id"], older["checkpoint_id"])
    check.expect("the original data didn't change", digest(SESSION / "data"), original)


def changed_runtime(name):
    """A second runtime folder that uses the same installed packages."""
    target = SESSION / "tools" / name
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(RUNTIME, target, ignore=shutil.ignore_patterns(".venv", "__pycache__", "unsloth_compiled_cache"))
    return target


def g9(check):
    """Change the trainer source, an installed package, and a checkpoint's details, each in its own copy."""
    run_id, _, newest = interrupted_source()
    originals = {name: digest(path) for name, path in (("data", SESSION / "data"), ("source", SOURCE / "packages"))}
    stage_source = (RUNTIME / "sft_stage.py").read_bytes()

    copy_data("data-g9-source")
    runtime = changed_runtime("runtime-source")
    (runtime / ".venv").symlink_to(RUNTIME / ".venv", target_is_directory=True)
    with (runtime / "sft_stage.py").open("a") as source:
        source.write("\n# This comment changes the trainer source.\n")
    with App("g9-source", data="data-g9-source", port=8012, runtime=runtime,
             environment={"REHEARSAL_CHANGE": "trainer"}) as app:
        attempt = expect_refused(check, "trainer source", app, run_id, "checkpoint_incompatible", launched=True)
        report = app.call("GET", f"/runs/{run_id}/attempts/{attempt}/preflight")
        check.expect("trainer source: preflight passed, so the checkpoint check refused it", report["passed"])
        app.export("g9-source", run_id)

    copy_data("data-g9-package")
    runtime = changed_runtime("runtime-package")
    if not REHEARSAL:
        change_package(runtime)
    with App("g9-package", data="data-g9-package", port=8012, runtime=runtime,
             environment={"REHEARSAL_CHANGE": "package"}) as app:
        attempt = expect_refused(check, "package", app, run_id, "worker_incompatible", launched=True)
        report = app.call("GET", f"/runs/{run_id}/attempts/{attempt}/preflight")
        check.expect("package: only the runtime is reported",
                     [i["code"] for i in report["worker_issues"]], ["runtime_mismatch"])
        app.export("g9-package", run_id)

    data = copy_data("data-g9-details")
    subprocess.run([str(SOURCE / ".venv/bin/python"), str(Path(__file__).with_name("change_manifest.py")),
                    str(data), newest["checkpoint_id"]], cwd=SOURCE, check=True)
    with App("g9-details", data="data-g9-details", port=8012) as app:
        expect_refused(check, "checkpoint details", app, run_id, "checkpoint_incompatible", launched=False)
        app.export("g9-details", run_id)

    check.expect("the original data didn't change", digest(SESSION / "data"), originals["data"])
    check.expect("the original source didn't change", digest(SOURCE / "packages"), originals["source"])
    check.expect("the original stage didn't change", (RUNTIME / "sft_stage.py").read_bytes() == stage_source)
    # The unchanged original must still work. Otherwise, the refusals above wouldn't prove anything.
    with App("g9-original") as app:
        app.retry(run_id)
        app.finish(run_id)
        expect_same(check, "original", saved_run("g3"), expect_complete(check, app, "g9-original", run_id, 30))


def change_package(runtime):
    """Link every installed package except trl. Its copy reports another version."""
    old, new = RUNTIME / ".venv", runtime / ".venv"
    packages = next((old / "lib").glob("python3.*/site-packages"))
    target = new / packages.relative_to(old)
    target.mkdir(parents=True)
    (new / "bin").mkdir()
    (new / "bin/python").symlink_to(os.path.realpath(old / "bin/python"))
    shutil.copy2(old / "pyvenv.cfg", new / "pyvenv.cfg")
    for item in packages.iterdir():
        if re.fullmatch(r"trl-.*\.dist-info", item.name):
            shutil.copytree(item, target / item.name)
            metadata = target / item.name / "METADATA"
            text, count = re.subn(r"(?m)^Version: .*$", "Version: 0.0.1", metadata.read_text(), count=1)
            assert count == 1
            metadata.write_text(text)
        else:
            (target / item.name).symlink_to(item, target_is_directory=item.is_dir())


def limits(check):
    """Sequence limits that aren't multiples of eight, and one shorter than the test prompt."""
    with App("limits") as app:
        long_limit, short_limit = (489, 200) if REHEARSAL else (251, 129)
        run_id = app.submit("limit-long", *refs().values(), {
            "max_steps": 12, "max_seq_length": long_limit, "save_every_steps": 6, "eval_every_steps": 6})["run_id"]
        app.finish(run_id)
        expect_complete(check, app, "limit-long", run_id, 12)
        lines = (FIXTURES / "spike-train.messages.jsonl").read_bytes().splitlines(keepends=True)
        short = SESSION / "tools/short.messages.jsonl"
        short.parent.mkdir(exist_ok=True)
        # The session's tokenizer check confirms that these rows have 71 and 88 tokens.
        short.write_bytes(b"".join(sorted(lines, key=len)[:2] if REHEARSAL else lines[:2]))
        run_id = app.submit("limit-short", app.import_dataset(short, "short"), None, {
            "max_steps": 1, "warmup_steps": 0, "max_seq_length": short_limit,
            "save_every_steps": 1, "eval_every_steps": None})["run_id"]
        app.finish(run_id)
        events, _ = expect_complete(check, app, "limit-short", run_id, 1)
    for label, limit in (("limit-long", long_limit), ("limit-short", short_limit)):
        (attempt,) = load(RUNS / label / "attempts.json")
        check.expect(f"{label}: training used {limit}", attempt["resolved_config"]["settings"]["max_seq_length"], limit)
        check.expect(f"{label}: no truncation warning", TRUNCATED in (PRIVATE / f"output-{label}-1.log").read_text(), False)
    tokens = {len(record["input_ids"]) for found in prompt_checks(events).values() for record in found}
    check.expect("the whole prompt is longer than the short limit", all(count > short_limit for count in tokens))
    if not REHEARSAL:
        check.expect("the prompt has 223 tokens", tokens, {223})


def g10(check):
    """Point `main` at a decoy revision, in a copy of the model cache."""
    if REHEARSAL:
        check.expect("skipped in rehearsals, because it needs the real model cache", True)
        return
    cache = SESSION / "hf-decoy"
    shutil.rmtree(cache, ignore_errors=True)
    shutil.copytree(os.environ["HF_HOME"], cache, symlinks=True)
    (repository,) = (cache / "hub").glob("models--*")
    decoy = "dec0" * 10
    (repository / "refs").mkdir(exist_ok=True)
    (repository / "refs/main").write_text(decoy)
    (repository / "snapshots" / decoy).mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        (repository / "snapshots" / decoy / name).write_text('{"decoy": true}')
    with App("g10", environment={"HF_HOME": str(cache)}) as app:
        run_id = app.submit("g10", *refs().values(), {
            "max_steps": 2, "save_every_steps": 2, "eval_every_steps": 2})["run_id"]
        app.finish(run_id)
        events, model = expect_complete(check, app, "g10", run_id, 2)
    revision = model["resolved_config"]["recipe"]["base_model"]["revision"]
    output = (PRIVATE / "output-g10-1.log").read_text()
    check.expect("only the pinned revision is in the output", set(re.findall(r"snapshots/([0-9a-f]{40})", output)), {revision})
    check.expect("the first loss matches G3", losses(events)[1], losses(saved_run("g3")[0])[1])
    check.expect("main still points to the decoy", (repository / "refs/main").read_text(), decoy)


def g12(check):
    """Read output during training, restart the controller, and continue from the same position."""
    with App("g12-output") as app:
        run_id = app.submit("g12-output", *refs().values(), LONG)["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        app.wait_for_step(run_id, 20)
        text, offset, complete = app.output(run_id, attempt)
        check.expect("output can be read during training", (bool(text) or bool(REHEARSAL), complete), (True, False))
        app.stop()
        app.start()
        app.finish(run_id)
        rest, end, complete = app.output(run_id, attempt, offset)
        stored = (SESSION / "data/attempts" / attempt / "worker.log").read_bytes()
        check.expect("all the output was read", (complete, end), (True, len(stored)))
        check.expect("no output is missing or repeated", text + rest == stored.decode("utf-8", errors="replace"))
        check.details["bytes read before and after the restart"] = [offset, end - offset]
        expect_same(check, "g12", saved_run("g4-reference"), expect_complete(check, app, "g12-output", run_id, 120))
        listeners = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{app.port}", "-sTCP:LISTEN"] if sys.platform == "darwin" else ["ss", "-ltnH"],
            capture_output=True, text=True).stdout
        addresses = {match for match in re.findall(rf"(\S+):{app.port}\b", listeners)}
        check.expect("the API listens only on loopback", addresses, {"127.0.0.1"})


def browsers(check):
    """Keep one long run going while browsers connect, close, and reconnect.

    The person or tool using the browsers adds each visit to browser-visits.jsonl. A visit has the
    client ("windows" or "mac-tunnel"), and the latest step its page read from the API.
    """
    visits = SESSION / "browser-visits.jsonl"
    visits.unlink(missing_ok=True)
    settings = {"max_steps": 60 if REHEARSAL else 900, "save_every_steps": 30 if REHEARSAL else 300,
                "eval_every_steps": 30 if REHEARSAL else 300}
    with App("browsers", environment={"MODELFORGE_WEB_DIST": str(SESSION / "web-dist")}) as app:
        run_id = app.submit("browsers", *refs().values(), settings)["run_id"]
        attempt = app.run(run_id)["attempt_id"]
        save(SESSION / "browser-run.json", {"run_id": run_id})
        app.finish(run_id)
        expect_complete(check, app, "browsers", run_id, settings["max_steps"])
        check.expect("the same attempt ran the whole time", [a["attempt_id"] for a in app.attempts(run_id)], [attempt])
    found = [json.loads(line) for line in visits.read_text().splitlines()] if visits.exists() else []
    save(EVIDENCE / "browsers.json", found)
    for client in ("windows", "mac-tunnel"):
        steps = [visit["step"] for visit in found if visit["client"] == client]
        check.expect(f"{client}: it was opened, closed, and opened again", len(steps) >= 2)
        check.expect(f"{client}: training continued between visits", steps == sorted(set(steps)))
        check.expect(f"{client}: every visit was during training",
                     all(0 < step < settings["max_steps"] for step in steps))


def g0(check):
    """Compare the lists of every file in ~/mf-003a, made before and after the session."""
    before, after = ((EVIDENCE / f"private/mf-003a-{name}.tsv").read_bytes() for name in ("before", "after"))
    check.expect("nothing in the MF-003a folder changed", before == after)
    check.expect("the list isn't empty", bool(before))
    check.details["files, folders, and links"] = before.count(b"\n")
    check.details["SHA-256 of the list"] = hashlib.sha256(before).hexdigest()


def cleanup(check):
    """After every other check: released attempts keep their records, and nothing is left running."""
    for folder in sorted((SESSION / "data/attempts").iterdir()):
        names = {path.name for path in folder.iterdir()}
        large = names & {"inputs", "outbox", "unsloth_compiled_cache"}
        check.expect(f"{folder.name[:8]}: no large folders are left", sorted(large), [])
        check.expect(f"{folder.name[:8]}: no processes are left", processes(folder.name), [])
        if "started.json" in names:
            check.expect(f"{folder.name[:8]}: its records are kept", {"spec.json", "journal.jsonl", "worker.log"} <= names)
    check.expect("the GPU lock is free", held(GPU_LOCK), False)


CHECKS = {f.__name__: f for f in (setup, g1, g3, g4, g5, g6, g7, g8, g9, limits, g10, g12, browsers, cleanup, g0)}


def main(names):
    if not names or not set(names) <= set(CHECKS):
        print(f"Usage: session.py CHECK [...]. Checks: {' '.join(CHECKS)}", file=sys.stderr)
        return 2
    failed = False
    for name in names:
        check, error = Check(name), None
        try:
            CHECKS[name](check)
        except Exception as problem:
            PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
            (PRIVATE / f"error-{name}.log").write_text(traceback.format_exc())
            error = f"{type(problem).__name__}: see the private log"
            traceback.print_exc()
        if not check.finish(error):
            # Later checks can depend on this one.
            failed = True
            break
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
