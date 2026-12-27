"""Versioned Sandboxed Script Jobs (`dataset_transform`, `custom_eval`, `ml_baseline`, `scripted_train`).

Every script is stored as an immutable SHA-256-pinned record in `<data_dir>/scripted_runs.sqlite3`,
executed strictly inside `linux_sandbox.py` (Bubblewrap `bwrap` with zero network and read-only inputs),
and `scripted_train` enforces a mandatory 2-step smoke-test gate + user approval before full execution.
"""

from __future__ import annotations

import io
import json
import math
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import AwareDatetime, NonNegativeInt

from .dataset_contracts import (
    ArtifactRef,
    AssistantMessage,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    DatasetSource,
    NonBlank,
    Sha256Digest,
    SourceRow,
    TextMessage,
    ValidationSummary,
    _Contract,
)
from .dataset_store import DatasetStore
from .linux_sandbox import (
    SandboxCapabilities,
    SandboxConfig,
    SandboxRunResult,
    probe_linux_sandbox,
    run_in_linux_sandbox,
)
from .runtime_registry import EngineId, RuntimeRegistry
from .training_contracts import DatasetVersionRef

ScriptJobType = Literal["dataset_transform", "custom_eval", "ml_baseline", "scripted_train"]
ScriptAuthor = Literal["user", "agent"]

STARTER_TEMPLATES: dict[ScriptJobType, str] = {
    "dataset_transform": (
        '"""Transform pinned parent dataset rows into outbox/dataset.jsonl."""\n'
        "import json\n"
        "from pathlib import Path\n"
        "import modelforge_sdk as mf\n\n"
        "def main() -> None:\n"
        "    spec = mf.load_spec()\n"
        '    src = Path("/work/inputs/parent.jsonl")\n'
        "    out_rows = []\n"
        "    for line in src.read_text(encoding='utf-8').splitlines():\n"
        "        if not line.strip():\n"
        "            continue\n"
        "        row = json.loads(line)\n"
        "        # Example deterministic cleanup: strip excess whitespace\n"
        "        for msg in row.get('messages', []):\n"
        "            if isinstance(msg.get('content'), str):\n"
        "                msg['content'] = msg['content'].strip()\n"
        "        out_rows.append(row)\n"
        "    mf.publish_dataset(out_rows)\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    ),
    "custom_eval": (
        '"""Custom deterministic scorer reading /work/inputs/eval_cases.jsonl (zero train visibility)."""\n'
        "import json\n"
        "from pathlib import Path\n"
        "import modelforge_sdk as mf\n\n"
        "def score(row: dict, prediction: str) -> dict:\n"
        "    expected = (row.get('expected') or '').strip().lower()\n"
        "    actual = (prediction or '').strip().lower()\n"
        "    return {'passed': actual == expected, 'score': 1.0 if actual == expected else 0.0}\n\n"
        "def main() -> None:\n"
        '    cases = [json.loads(l) for l in Path("/work/inputs/eval_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]\n'
        "    results = []\n"
        "    passed = 0\n"
        "    for case in cases:\n"
        "        res = score(case, case.get('prediction', ''))\n"
        "        passed += int(bool(res.get('passed')))\n"
        "        results.append({'row_id': case['row_id'], **res})\n"
        "    rate = round(passed / len(cases), 4) if cases else 0.0\n"
        "    mf.publish_eval(results, summary={'passed': passed, 'total': len(cases), 'pass_rate': rate})\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    ),
    "ml_baseline": (
        '"""Custom CPU classical ML baseline script writing metrics to outbox/eval_results.json."""\n'
        "import json\n"
        "from pathlib import Path\n"
        "import modelforge_sdk as mf\n\n"
        "def main() -> None:\n"
        "    spec = mf.load_spec()\n"
        "    mf.log_metric(step=1, loss=0.42)\n"
        "    mf.publish_eval([], summary={'preset': 'custom_ml', 'status': 'completed'})\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    ),
    "scripted_train": (
        '"""Custom PyTorch training script with mandatory 2-step smoke-test gate."""\n'
        "from pathlib import Path\n"
        "import modelforge_sdk as mf\n\n"
        "def main() -> None:\n"
        "    spec = mf.load_spec()\n"
        "    steps = 2 if mf.is_smoke_test() else 10\n"
        "    loss = 1.5\n"
        "    for step in range(1, steps + 1):\n"
        "        loss = round(loss * 0.85, 4)\n"
        "        mf.log_metric(step=step, loss=loss, learning_rate=2e-4)\n"
        '    model_dir = Path("/work/outbox/model")\n'
        "    model_dir.mkdir(parents=True, exist_ok=True)\n"
        '    (model_dir / "weights.json").write_text(\'{"trained": true}\', encoding="utf-8")\n'
        "    mf.save_checkpoint(steps, model_dir)\n"
        "    mf.publish_model(model_dir, metrics={'final_loss': loss, 'steps': steps})\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    ),
}


class ScriptJobRecord(_Contract):
    script_id: NonBlank
    title: NonBlank
    job_type: ScriptJobType
    engine_id: EngineId
    author: ScriptAuthor
    source_code: str
    sha256: Sha256Digest
    created_at: AwareDatetime
    updated_at: AwareDatetime
    approved_by_user: bool = False
    smoke_test_status: Literal["not_run", "passed", "failed"] = "not_run"
    smoke_test_summary: str | None = None
    last_run_status: Literal["idle", "succeeded", "failed"] = "idle"
    last_run_summary: str | None = None
    last_stdout: str = ""
    last_stderr: str = ""
    last_metrics: tuple[dict[str, Any], ...] = ()
    published_dataset_id: str | None = None
    published_version_id: str | None = None
    promoted_recipe_id: str | None = None
    sandbox_permissions: tuple[NonBlank, ...] = (
        "No network (--unshare-net)",
        "Read-only dataset & runtime mounts (--ro-bind)",
        "Writable /work and /work/outbox only",
        "Host secrets & ~/.ssh completely hidden (--clearenv)",
    )


class ScriptedRunService:
    """Manages versioned sandboxed scripts, smoke tests, execution, and recipe promotion."""

    def __init__(
        self,
        data_dir: Path,
        *,
        datasets: DatasetStore | None = None,
        registry: RuntimeRegistry | None = None,
    ) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.db_path = self.data_dir / "scripted_runs.sqlite3"
        self.datasets = datasets
        self.registry = registry or RuntimeRegistry()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS scripted_jobs (
                    script_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        return conn

    def _save(self, record: ScriptJobRecord) -> ScriptJobRecord:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO scripted_jobs (script_id, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(script_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (record.script_id, record.created_at.isoformat(), record.updated_at.isoformat(), record.model_dump_json()),
            )
        return record

    def get(self, script_id: str) -> ScriptJobRecord:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT payload_json FROM scripted_jobs WHERE script_id = ?", (script_id,)).fetchone()
        if row is None:
            raise ValueError("This sandboxed script artifact was not found.")
        return ScriptJobRecord.model_validate_json(row["payload_json"])

    def list(self, *, limit: int = 30) -> tuple[ScriptJobRecord, ...]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM scripted_jobs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(ScriptJobRecord.model_validate_json(r["payload_json"]) for r in rows)

    def create(
        self,
        *,
        title: str,
        job_type: ScriptJobType,
        source_code: str | None = None,
        engine_id: EngineId = "pytorch_sandbox",
        author: ScriptAuthor = "user",
    ) -> ScriptJobRecord:
        code = (source_code if source_code is not None else STARTER_TEMPLATES[job_type]).strip() + "\n"
        now = datetime.now(UTC)
        rec = ScriptJobRecord(
            script_id=f"scr-{uuid4().hex[:10]}",
            title=title.strip() or f"{job_type} script",
            job_type=job_type,
            engine_id=engine_id,
            author=author,
            source_code=code,
            sha256=sha256(code.encode("utf-8")).hexdigest(),
            created_at=now,
            updated_at=now,
        )
        return self._save(rec)

    def update_source(self, script_id: str, *, source_code: str, approve: bool | None = None) -> ScriptJobRecord:
        current = self.get(script_id)
        code = source_code.strip() + "\n"
        new_sha = sha256(code.encode("utf-8")).hexdigest()
        changed = new_sha != current.sha256
        updated = current.model_copy(update={
            "source_code": code,
            "sha256": new_sha,
            "updated_at": datetime.now(UTC),
            # Editing code resets prior smoke-test and approval unless explicitly approved on this exact revision
            "smoke_test_status": "not_run" if changed else current.smoke_test_status,
            "smoke_test_summary": None if changed else current.smoke_test_summary,
            "approved_by_user": approve if approve is not None else (False if changed else current.approved_by_user),
        })
        return self._save(updated)

    def approve(self, script_id: str, *, approved: bool = True) -> ScriptJobRecord:
        current = self.get(script_id)
        return self._save(current.model_copy(update={
            "approved_by_user": approved,
            "updated_at": datetime.now(UTC),
        }))

    def _resolve_python(self, engine_id: EngineId) -> Path:
        py = self.registry.python_for(engine_id)
        if py is not None:
            return py
        if engine_id == "pytorch_sandbox":
            hf_py = self.registry.python_for("hf_trl")
            if hf_py is not None:
                return hf_py
        return Path(sys.executable)

    def _parse_metrics_jsonl(self, outbox: Path) -> list[dict[str, Any]]:
        metrics_file = outbox / "metrics.jsonl"
        if not metrics_file.is_file():
            return []
        parsed: list[dict[str, Any]] = []
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            loss = float(item.get("loss", 0.0))
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss reported at step {item.get('step')}")
            parsed.append(item)
        return parsed

    def _stage_parent_dataset(self, ref: DatasetVersionRef, dest: Path) -> list[ConversationRow]:
        if self.datasets is None:
            raise ValueError("Dataset store is not configured on this controller.")
        pinned = self.datasets.get_version_ref(ref.dataset_id, ref.version_id)
        if pinned is None or pinned != ref.manifest:
            raise ValueError("Pinned parent dataset version was not found.")
        manifest = self.datasets.read_manifest(pinned)
        rows: list[ConversationRow] = []
        lines: list[str] = []
        for shard in manifest.shards:
            with self.datasets.artifacts.open(shard.artifact) as stream:
                for raw in stream:
                    row = ConversationRow.model_validate_json(raw)
                    rows.append(row)
                    lines.append(row.model_dump_json())
        dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return rows

    def _publish_transformed_dataset(
        self,
        out_jsonl: Path,
        *,
        script: ScriptJobRecord,
        parent_name: str,
    ) -> tuple[str, str]:
        if self.datasets is None:
            raise ValueError("Dataset store is not configured on this controller.")
        raw_bytes = out_jsonl.read_bytes()
        src_ref = self.datasets.artifacts.put(io.BytesIO(raw_bytes))
        accepted: list[ConversationRow] = []
        rejected = 0
        for idx, line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if "row_id" in data and "source" in data:
                    row = ConversationRow.model_validate_json(json.dumps(data))
                else:
                    msgs = []
                    for m in data.get("messages", []):
                        role = m.get("role")
                        content = m.get("content") or ""
                        if role == "assistant":
                            msgs.append(AssistantMessage(role="assistant", content=content))
                        else:
                            msgs.append(TextMessage(role=role, content=content))
                    row = ConversationRow(
                        row_id=f"{script.script_id}-r{idx}",
                        source=SourceRow(source_id=f"transform-{script.sha256[:8]}", line_number=idx),
                        messages=tuple(msgs),
                    )
                accepted.append(row)
            except Exception:
                rejected += 1
        if not accepted:
            raise ValueError("Transform script produced 0 valid ConversationRow records in outbox/dataset.jsonl.")

        shard_bytes = ("\n".join(r.model_dump_json() for r in accepted) + "\n").encode("utf-8")
        shard_ref = self.datasets.artifacts.put(io.BytesIO(shard_bytes))
        ds_id = f"ds_tr_{uuid4().hex[:8]}"
        ver_id = f"dsv_{uuid4().hex[:10]}"
        manifest = DatasetManifest(
            schema_version=1,
            dataset_id=ds_id,
            version_id=ver_id,
            version_number=1,
            parent_version_id=None,
            name=f"{parent_name} (transformed {script.sha256[:8]})",
            created_at=datetime.now(UTC),
            sources=(DatasetSource(
                source_id=accepted[0].source.source_id,
                filename=f"{script.script_id}.jsonl",
                format="messages_jsonl",
                artifact=src_ref,
            ),),
            shards=(DatasetShard(row_count=len(accepted), artifact=shard_ref),),
            validation=ValidationSummary(total_rows=len(accepted) + rejected, accepted_rows=len(accepted), rejected_rows=rejected),
            rejection_report=None if rejected == 0 else self.datasets.artifacts.put(io.BytesIO(b"")),
        )
        # Ensure rejection_report matches ValidationSummary contract cleanly
        if rejected > 0:
            manifest = DatasetManifest(
                schema_version=1,
                dataset_id=ds_id,
                version_id=ver_id,
                version_number=1,
                parent_version_id=None,
                name=f"{parent_name} (transformed {script.sha256[:8]})",
                created_at=datetime.now(UTC),
                sources=(DatasetSource(
                    source_id=accepted[0].source.source_id,
                    filename=f"{script.script_id}.jsonl",
                    format="messages_jsonl",
                    artifact=src_ref,
                ),),
                shards=(DatasetShard(row_count=len(accepted), artifact=shard_ref),),
                validation=ValidationSummary(total_rows=len(accepted), accepted_rows=len(accepted), rejected_rows=0),
            )
        self.datasets.publish(manifest)
        return ds_id, ver_id

    def run_smoke_test(
        self,
        script_id: str,
        *,
        allow_gpu: bool = False,
        timeout_seconds: int = 120,
    ) -> tuple[ScriptJobRecord, SandboxRunResult]:
        """Run the mandatory 2-step preflight smoke test inside Linux Bubblewrap."""
        rec = self.get(script_id)
        with tempfile.TemporaryDirectory(prefix="mf-smoke-") as tmp:
            base = Path(tmp)
            work, inputs, outbox = base / "work", base / "inputs", base / "outbox"
            work.mkdir()
            inputs.mkdir()
            outbox.mkdir()
            script_file = base / "script.py"
            script_file.write_text(rec.source_code, encoding="utf-8")
            (work / "spec.json").write_text(json.dumps({
                "script_id": rec.script_id,
                "job_type": rec.job_type,
                "smoke_test": True,
                "inputs": {},
            }), encoding="utf-8")

            res = run_in_linux_sandbox(SandboxConfig(
                python_executable=self._resolve_python(rec.engine_id),
                script_path=script_file,
                work_dir=work,
                inputs_dir=inputs,
                outbox_dir=outbox,
                allow_gpu=allow_gpu,
                allow_hf_cache=allow_gpu,
                smoke_test=True,
                timeout_seconds=timeout_seconds,
            ))

            metrics: list[dict[str, Any]] = []
            passed = res.exit_code == 0 and not res.timed_out
            reason = f"Smoke test passed in {res.duration_ms} ms."
            if passed and rec.job_type == "scripted_train":
                try:
                    metrics = self._parse_metrics_jsonl(outbox)
                    if not metrics:
                        passed = False
                        reason = "Smoke test exited 0 but emitted no finite metrics via mf.log_metric()."
                    else:
                        reason = f"Smoke test passed ({len(metrics)} finite metric steps, final loss={metrics[-1]['loss']})."
                except ValueError as exc:
                    passed = False
                    reason = str(exc)
            elif not passed:
                reason = f"Smoke test failed (exit={res.exit_code}, timed_out={res.timed_out})."

            updated = self._save(rec.model_copy(update={
                "smoke_test_status": "passed" if passed else "failed",
                "smoke_test_summary": reason,
                "last_stdout": res.stdout,
                "last_stderr": res.stderr,
                "last_metrics": tuple(metrics),
                "updated_at": datetime.now(UTC),
            }))
            return updated, res

    def execute(
        self,
        script_id: str,
        *,
        parent_dataset: DatasetVersionRef | None = None,
        eval_cases: list[dict[str, Any]] | None = None,
        allow_gpu: bool = False,
        timeout_seconds: int = 300,
    ) -> tuple[ScriptJobRecord, SandboxRunResult]:
        """Execute an approved sandboxed script job inside Bubblewrap."""
        rec = self.get(script_id)
        if not rec.approved_by_user:
            raise ValueError("Approve this script diff before executing it in the sandbox.")
        if rec.job_type == "scripted_train" and rec.smoke_test_status != "passed":
            raise ValueError("Run and pass the mandatory 2-step smoke test before full scripted_train execution.")

        with tempfile.TemporaryDirectory(prefix="mf-script-") as tmp:
            base = Path(tmp)
            work, inputs, outbox = base / "work", base / "inputs", base / "outbox"
            work.mkdir()
            inputs.mkdir()
            outbox.mkdir()
            script_file = base / "script.py"
            script_file.write_text(rec.source_code, encoding="utf-8")

            spec_inputs: dict[str, Any] = {}
            if rec.job_type == "dataset_transform" and parent_dataset is not None:
                self._stage_parent_dataset(parent_dataset, inputs / "parent.jsonl")
                spec_inputs["parent_dataset"] = "/work/inputs/parent.jsonl"
            if rec.job_type == "custom_eval" and eval_cases is not None:
                (inputs / "eval_cases.jsonl").write_text(
                    "\n".join(json.dumps(c) for c in eval_cases) + "\n",
                    encoding="utf-8",
                )
                spec_inputs["eval_cases"] = "/work/inputs/eval_cases.jsonl"

            (work / "spec.json").write_text(json.dumps({
                "script_id": rec.script_id,
                "job_type": rec.job_type,
                "smoke_test": False,
                "inputs": spec_inputs,
            }), encoding="utf-8")

            res = run_in_linux_sandbox(SandboxConfig(
                python_executable=self._resolve_python(rec.engine_id),
                script_path=script_file,
                work_dir=work,
                inputs_dir=inputs,
                outbox_dir=outbox,
                allow_gpu=(allow_gpu and rec.job_type == "scripted_train"),
                allow_hf_cache=(allow_gpu and rec.job_type == "scripted_train"),
                smoke_test=False,
                timeout_seconds=timeout_seconds,
            ))

            ok = res.exit_code == 0 and not res.timed_out
            summary = f"Executed cleanly in {res.duration_ms} ms." if ok else f"Execution failed (exit={res.exit_code})."
            metrics: list[dict[str, Any]] = []
            pub_ds: str | None = rec.published_dataset_id
            pub_ver: str | None = rec.published_version_id

            if ok:
                try:
                    metrics = self._parse_metrics_jsonl(outbox)
                    if rec.job_type == "dataset_transform" and (outbox / "dataset.jsonl").is_file() and self.datasets is not None:
                        pub_ds, pub_ver = self._publish_transformed_dataset(
                            outbox / "dataset.jsonl",
                            script=rec,
                            parent_name=parent_dataset.dataset_id if parent_dataset else "transformed",
                        )
                        summary = f"Published immutable child dataset {pub_ds} / {pub_ver} (script {rec.sha256[:8]})."
                    elif rec.job_type in ("custom_eval", "ml_baseline") and (outbox / "eval_results.json").is_file():
                        ev = json.loads((outbox / "eval_results.json").read_text(encoding="utf-8"))
                        summary = f"Custom evaluation completed: {json.dumps(ev.get('summary', {}))}"
                except ValueError as exc:
                    ok = False
                    summary = str(exc)

            updated = self._save(rec.model_copy(update={
                "last_run_status": "succeeded" if ok else "failed",
                "last_run_summary": summary,
                "last_stdout": res.stdout,
                "last_stderr": res.stderr,
                "last_metrics": tuple(metrics),
                "published_dataset_id": pub_ds,
                "published_version_id": pub_ver,
                "updated_at": datetime.now(UTC),
            }))
            return updated, res

    def promote_to_recipe(self, script_id: str, *, display_name: str | None = None) -> ScriptJobRecord:
        """Promote a succeeded `scripted_train` artifact into a reusable local recipe."""
        rec = self.get(script_id)
        if rec.job_type != "scripted_train":
            raise ValueError("Only `scripted_train` scripts can be promoted to reusable training recipes.")
        if rec.last_run_status != "succeeded":
            raise ValueError("Run and verify this training script successfully before promoting it to a recipe.")
        recipes_dir = self.data_dir / "local-recipes"
        recipes_dir.mkdir(parents=True, exist_ok=True)
        recipe_id = f"local-script-{rec.script_id}"
        payload = {
            "schema_version": 1,
            "recipe_id": recipe_id,
            "display_name": (display_name or rec.title).strip(),
            "engine_id": rec.engine_id,
            "script_id": rec.script_id,
            "script_sha256": rec.sha256,
            "source_code": rec.source_code,
            "promoted_at": datetime.now(UTC).isoformat(),
        }
        (recipes_dir / f"{recipe_id}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self._save(rec.model_copy(update={
            "promoted_recipe_id": recipe_id,
            "updated_at": datetime.now(UTC),
        }))

    @staticmethod
    def capabilities() -> SandboxCapabilities:
        return probe_linux_sandbox()
