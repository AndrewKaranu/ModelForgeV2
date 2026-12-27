"""Tests for Milestone 4 (#13, #18): Linux Bubblewrap (`bwrap`) sandbox, modelforge_sdk, and 4 script job types.

Cross-platform unit tests run on macOS and Linux.
Live kernel isolation and execution tests run automatically on Linux/WSL2 hosts with `bwrap` installed!
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from local_client import TestClient

from modelforge.api import build_local_app
from modelforge.dataset_contracts import (
    AssistantMessage,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    DatasetSource,
    SourceRow,
    TextMessage,
    ValidationSummary,
)
from modelforge.dataset_store import DatasetStore
from modelforge.linux_sandbox import (
    SandboxConfig,
    SandboxUnavailableError,
    build_bwrap_command,
    probe_linux_sandbox,
    run_in_linux_sandbox,
)
from modelforge.scripted_jobs import ScriptedRunService
from modelforge.training_contracts import DatasetVersionRef


class TestSandboxPolicyAndContracts(unittest.TestCase):
    def test_bwrap_command_enforces_isolation_and_clears_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = SandboxConfig(
                python_executable=Path("/opt/venv/bin/python"),
                script_path=base / "script.py",
                work_dir=base / "work",
                inputs_dir=base / "inputs",
                outbox_dir=base / "outbox",
                allow_gpu=False,
                smoke_test=True,
            )
            cmd = build_bwrap_command(cfg)
            self.assertIn("--unshare-net", cmd)
            self.assertIn("--unshare-pid", cmd)
            self.assertIn("--die-with-parent", cmd)
            self.assertIn("--clearenv", cmd)
            self.assertIn("MODELFORGE_SMOKE_TEST", cmd)
            self.assertIn("HF_HUB_OFFLINE", cmd)
            self.assertNotIn("/dev/nvidia0", cmd)
            # Never mounts ~/.ssh or home directory
            self.assertNotIn(str(Path.home()), cmd)

    def test_non_linux_refuses_execution_without_fallback(self) -> None:
        if sys.platform == "linux":
            self.skipTest("Non-Linux guard test")
        caps = probe_linux_sandbox()
        self.assertFalse(caps.available)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(SandboxUnavailableError):
                run_in_linux_sandbox(SandboxConfig(
                    python_executable=Path(sys.executable),
                    script_path=base / "s.py",
                    work_dir=base / "w",
                    inputs_dir=base / "i",
                    outbox_dir=base / "o",
                ))

    def test_scripted_api_gates_and_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = build_local_app(setup=None, data_dir=Path(tmp))
            client = TestClient(app)
            listed = client.get("/api/scripts")
            self.assertEqual(listed.status_code, 200)
            self.assertIn("scripted_train", listed.json()["templates"])

            created = client.post("/api/scripts", json={"title": "Custom train", "job_type": "scripted_train"})
            self.assertEqual(created.status_code, 201)
            sid = created.json()["script_id"]

            # Refuses execution before approval
            unapproved = client.post(f"/api/scripts/{sid}/execute", json={})
            self.assertEqual(unapproved.status_code, 422)
            self.assertIn("approve", unapproved.json()["message"].lower())

            # Approve -> still refuses scripted_train before mandatory smoke test passes
            client.post(f"/api/scripts/{sid}/approve", json={"approved": True})
            no_smoke = client.post(f"/api/scripts/{sid}/execute", json={})
            self.assertEqual(no_smoke.status_code, 422)
            self.assertIn("smoke test", no_smoke.json()["message"].lower())


@unittest.skipUnless(probe_linux_sandbox().available, "Requires Linux/WSL2 host with Bubblewrap (bwrap)")
class TestRealLinuxBubblewrapIsolationAndJobs(unittest.TestCase):
    def test_security_isolation_blocks_network_secrets_and_input_writes(self) -> None:
        os.environ["MODELFORGE_TEST_HOST_SECRET"] = "SUPER_SECRET_SHOULD_BE_SCRUBBED"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, inputs, outbox = base / "work", base / "inputs", base / "outbox"
            work.mkdir()
            inputs.mkdir()
            outbox.mkdir()
            (inputs / "pinned.txt").write_text("immutable", encoding="utf-8")

            probe_script = base / "security_probe.py"
            probe_script.write_text(
                """
import json, os, socket
from pathlib import Path

report = {}
# 1) Network MUST fail under --unshare-net
try:
    s = socket.create_connection(("1.1.1.1", 53), timeout=1.0)
    s.close()
    report["network_blocked"] = False
except OSError:
    report["network_blocked"] = True

# 2) Host secret env var MUST be scrubbed by --clearenv
report["secret_scrubbed"] = "MODELFORGE_TEST_HOST_SECRET" not in os.environ

# 3) ~/.ssh MUST NOT be readable
report["ssh_hidden"] = not Path.home().joinpath(".ssh").exists()

# 4) Writing to read-only /work/inputs MUST fail
try:
    Path("/work/inputs/pinned.txt").write_text("tampered", encoding="utf-8")
    report["inputs_readonly"] = False
except OSError:
    report["inputs_readonly"] = True

# 5) Writing to /work/outbox MUST succeed
Path("/work/outbox/security.json").write_text(json.dumps(report), encoding="utf-8")
""",
                encoding="utf-8",
            )
            res = run_in_linux_sandbox(SandboxConfig(
                python_executable=Path(sys.executable),
                script_path=probe_script,
                work_dir=work,
                inputs_dir=inputs,
                outbox_dir=outbox,
                timeout_seconds=15,
            ))
            self.assertEqual(res.exit_code, 0, res.stderr)
            report = json.loads((outbox / "security.json").read_text(encoding="utf-8"))
            self.assertTrue(report["network_blocked"], report)
            self.assertTrue(report["secret_scrubbed"], report)
            self.assertTrue(report["ssh_hidden"], report)
            self.assertTrue(report["inputs_readonly"], report)
            self.assertEqual((inputs / "pinned.txt").read_text(encoding="utf-8"), "immutable")

    def test_timeout_kills_runaway_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = base / "hang.py"
            script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            res = run_in_linux_sandbox(SandboxConfig(
                python_executable=Path(sys.executable),
                script_path=script,
                work_dir=base / "w",
                inputs_dir=base / "i",
                outbox_dir=base / "o",
                timeout_seconds=2,
            ))
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_code, -9)

    def test_end_to_end_dataset_transform_custom_eval_and_scripted_train_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            datasets = DatasetStore(data_dir)
            svc = ScriptedRunService(data_dir, datasets=datasets)

            # Publish a parent dataset
            now = datetime.now(UTC)
            src = datasets.artifacts.put(io.BytesIO(b"{}\n"))
            rows = [
                ConversationRow(
                    row_id="r-1",
                    source=SourceRow(source_id="src-1", line_number=1),
                    messages=(TextMessage(role="user", content="  hello billing  "), AssistantMessage(role="assistant", content="  billing  ")),
                ),
            ]
            shard = datasets.artifacts.put(io.BytesIO((rows[0].model_dump_json() + "\n").encode("utf-8")))
            ref = datasets.publish(DatasetManifest(
                schema_version=1,
                dataset_id="ds_parent",
                version_id="dsv_parent_1",
                version_number=1,
                parent_version_id=None,
                name="Parent",
                created_at=now,
                sources=(DatasetSource(source_id="src-1", filename="p.jsonl", format="messages_jsonl", artifact=src),),
                shards=(DatasetShard(row_count=1, artifact=shard),),
                validation=ValidationSummary(total_rows=1, accepted_rows=1, rejected_rows=0),
            ))
            parent_ref = DatasetVersionRef(dataset_id="ds_parent", version_id="dsv_parent_1", manifest=ref)

            # 1) dataset_transform -> publishes immutable child DatasetVersion
            tr = svc.create(title="Strip spaces", job_type="dataset_transform")
            svc.approve(tr.script_id, approved=True)
            tr_done, tr_res = svc.execute(tr.script_id, parent_dataset=parent_ref)
            self.assertEqual(tr_res.exit_code, 0, tr_res.stderr)
            self.assertEqual(tr_done.last_run_status, "succeeded")
            self.assertIsNotNone(tr_done.published_dataset_id)
            self.assertIsNotNone(tr_done.published_version_id)

            # 2) custom_eval -> runs in sandbox with zero train visibility
            ev = svc.create(title="Exact lower scorer", job_type="custom_eval")
            svc.approve(ev.script_id, approved=True)
            ev_done, ev_res = svc.execute(
                ev.script_id,
                eval_cases=[{"row_id": "c1", "expected": "billing", "prediction": "BILLING"}],
            )
            self.assertEqual(ev_res.exit_code, 0, ev_res.stderr)
            self.assertIn("1.0", ev_done.last_run_summary or "")

            # 3) scripted_train -> rejects NaN smoke test, passes clean smoke test, executes, and promotes to recipe!
            bad_train = svc.create(
                title="Bad NaN train",
                job_type="scripted_train",
                source_code="import modelforge_sdk as mf\nmf.log_metric(step=1, loss=float('nan'))\n",
            )
            bad_after, _ = svc.run_smoke_test(bad_train.script_id)
            self.assertEqual(bad_after.smoke_test_status, "failed")

            good_train = svc.create(title="Good PyTorch loop", job_type="scripted_train")
            smoked, sres = svc.run_smoke_test(good_train.script_id)
            self.assertEqual(sres.exit_code, 0, sres.stderr)
            self.assertEqual(smoked.smoke_test_status, "passed")
            self.assertEqual(len(smoked.last_metrics), 2)

            svc.approve(good_train.script_id, approved=True)
            ran, eres = svc.execute(good_train.script_id)
            self.assertEqual(eres.exit_code, 0, eres.stderr)
            self.assertEqual(ran.last_run_status, "succeeded")
            self.assertEqual(len(ran.last_metrics), 10)

            promoted = svc.promote_to_recipe(good_train.script_id)
            self.assertIsNotNone(promoted.promoted_recipe_id)
            self.assertTrue((data_dir / "local-recipes" / f"{promoted.promoted_recipe_id}.json").is_file())


if __name__ == "__main__":
    unittest.main()
