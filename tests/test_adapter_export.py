"""Download a published adapter and verify it in a new runtime process."""

import io
import json
import os
import subprocess
import sys
from hashlib import sha256
from tempfile import TemporaryFile
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

from local_client import TestClient
from starlette.requests import ClientDisconnect
from test_unsloth_worker import BASE, TESTS, WorkerTestCase

from modelforge.api import local_app
from modelforge.dataset_contracts import ArtifactRef
from modelforge.job_api import _ExportResponse
from modelforge.worker_protocol import STAGE_MESSAGE


class AdapterExportTests(WorkerTestCase):
    def download(self, run, *, readiness=False, **options):
        # A fresh, read-only controller can export without a configured training runtime.
        with TestClient(local_app()) as client:
            suffix = "/readiness" if readiness else ""
            return client.get(f"/api/runs/{run.run_id}/export{suffix}", **options)

    def test_deterministic_archive_contains_only_published_model_and_linked_metadata(self):
        self.ml(generated="PRIVATE-CASE-OUT")
        request = self.request.sft.model_copy(update={"output_label": "PRIVATE-LABEL"})
        self.request = self.request.model_copy(update={"sft": request})
        run = self.finish(self.submit())
        manifest = self.assert_succeeded(run)
        with patch("modelforge.job_api.build_export") as build:
            readiness = self.download(run, readiness=True)
        build.assert_not_called()
        self.assertEqual((readiness.status_code, readiness.content), (204, b""))
        self.assertEqual(readiness.headers["cache-control"], "no-store")
        opened = []

        def temporary_zip(*, mode, dir):
            self.assertEqual(dir, self.store.artifacts.staging)
            stream = TemporaryFile(mode=mode, dir=dir)
            opened.append(stream)
            return stream

        with patch("modelforge.adapter_export.TemporaryFile", side_effect=temporary_zip):
            download = self.download(run)
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed)
        self.assertEqual(download.status_code, 200, download.text if download.status_code != 200 else "")
        content = download.content
        self.assertEqual(self.download(run).content, content)
        self.assertEqual(download.headers["content-length"], str(len(content)))
        self.assertEqual(download.headers["x-content-sha256"], sha256(content).hexdigest())
        self.assertEqual(download.headers["content-type"], "application/zip")
        self.assertEqual(download.headers["cache-control"], "no-store")
        self.assertEqual(download.headers["content-disposition"], f'attachment; filename="modelforge-{run.run_id}.zip"')

        with ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            self.assertEqual(names, sorted(["README.md", "export.json", "model.manifest.json",
                                           *(f"model/{file.path}" for file in manifest.files)]))
            for entry in archive.infolist():
                self.assertEqual(entry.compress_type, ZIP_STORED)
                for text in ("PRIVATE-LABEL", "PRIVATE-CASE-OUT", "Order 1031 shipped to Accra", "Where is order 7?",
                             "secret-openrouter", "secret-hf", str(self.temporary)):
                    self.assertNotIn(text.encode(), archive.read(entry), entry.filename)
            raw = archive.read("model.manifest.json")
            self.assertEqual(ArtifactRef.from_bytes(raw), run.artifact)
            self.assertEqual(json.loads(archive.read("export.json")), {
                "schema_version": 1, "model_manifest": run.artifact.model_dump(),
            })
            self.assertEqual(json.loads(raw), manifest.model_dump(mode="json"))
            self.assertEqual(manifest.base_model, BASE)
            for file in manifest.files:
                self.assertEqual(ArtifactRef.from_bytes(archive.read(f"model/{file.path}")), file.artifact)

        for headers in ({"host": "foreign.test"}, {"origin": "http://127.0.0.1:9999"}):
            self.assertIn(self.download(run, headers=headers).status_code, (400, 403))

    def test_nontraining_failed_and_unfinished_runs_have_no_download(self):
        queued = self.submit("queued")
        self.assertEqual(self.download(queued).json()["code"], "export_not_ready")
        self.ml(generated="")
        failed = self.finish(queued)
        self.assertEqual(failed.state, "failed")
        self.assertEqual(self.download(failed).status_code, 409)
        with TestClient(local_app()) as client:
            cpu = client.post("/api/runs", headers={"Idempotency-Key": "cpu"}, json={"kind": "cpu_test", "steps": 1}).json()
            self.assertEqual(client.get(f"/api/runs/{cpu['run_id']}/export").status_code, 409)
            self.assertEqual(client.get("/api/runs/missing/export").status_code, 404)

    def test_tampered_missing_or_linked_store_objects_fail_before_sending_zip(self):
        run = self.finish(self.submit())
        manifest = self.assert_succeeded(run)
        ref = next(file.artifact for file in manifest.files if file.path == "adapter_model.safetensors")
        obj = self.store.artifacts.objects / ref.sha256
        payload = obj.read_bytes()
        target = self.temporary / "private-weights"
        target.write_bytes(payload)
        for change in ("tamper", "missing", "symlink"):
            with self.subTest(change=change):
                obj.unlink(missing_ok=True)
                if change == "tamper":
                    obj.write_bytes(b"x" * len(payload))
                if change == "symlink":
                    obj.symlink_to(target)
                streams = []

                def temporary_zip(**options):
                    stream = TemporaryFile(**options)
                    streams.append(stream)
                    return stream

                with patch("modelforge.adapter_export.TemporaryFile", side_effect=temporary_zip):
                    response = self.download(run)
                self.assertEqual(len(streams), 1)
                self.assertTrue(streams[0].closed)
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json()["code"], "export_artifact_invalid")
                self.assertNotIn("content-disposition", response.headers)
                self.assertNotIn(str(target), response.text)
                readiness = self.download(run, readiness=True)
                if change == "tamper":
                    self.assertEqual(readiness.status_code, 204)  # No large-file hashing at readiness.
                else:
                    self.assertEqual(readiness.status_code, 409)
                    self.assertEqual(readiness.json()["code"], "export_artifact_invalid")

        (self.store.artifacts.objects / run.artifact.sha256).unlink()
        for readiness in (True, False):
            response = self.download(run, readiness=readiness)
            self.assertEqual(response.status_code, 409)
            self.assertIn("missing", response.json()["message"])

    def test_export_matches_the_saved_attempt_even_when_archive_base_is_internally_consistent(self):
        run = self.finish(self.submit())
        manifest = self.assert_succeeded(run)
        other_base = BASE.model_copy(update={"revision": "b" * 40})
        config = manifest.resolved_config
        recipe = config.recipe.model_copy(update={"base_model": other_base, "tokenizer_revision": other_base.revision})
        config = config.model_copy(update={"recipe": recipe})
        config = config.model_copy(update={"config_sha256": config.fingerprint()})
        adapter = self.store.artifacts.put(io.BytesIO(json.dumps({
            "base_model_name_or_path": other_base.repo_id, "revision": other_base.revision,
        }).encode()))
        files = tuple(file.model_copy(update={"artifact": adapter}) if file.path == "adapter_config.json" else file
                      for file in manifest.files)
        modified = manifest.model_copy(update={"resolved_config": config, "files": files})
        ref = self.store.artifacts.put(io.BytesIO(modified.model_dump_json().encode()))
        self.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?", ref.model_dump_json(), run.run_id)
        for readiness in (True, False):
            response = self.download(run, readiness=readiness)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["code"], "export_artifact_invalid")

    def test_export_refuses_non_model_files_and_nonportable_model_configs(self):
        run = self.finish(self.submit())
        manifest = self.assert_succeeded(run)
        for path, value in (("../escape", "PRIVATE"), ("README.md", "PRIVATE"), ("model.py", "PRIVATE"),
                            ("adapter_config.json", '{"base_model_name_or_path":"/private/cache"}'),
                            ("tokenizer_config.json", '{"name_or_path":"/private/cache/PRIVATE"}')):
            with self.subTest(path=path):
                raw = manifest.model_dump(mode="json")
                ref = self.store.artifacts.put(io.BytesIO(value.encode()))
                raw["files"] = [item for item in raw["files"] if item["path"] != path]
                raw["files"].append({"path": path, "artifact": ref.model_dump()})
                modified = self.store.artifacts.put(io.BytesIO(json.dumps(raw).encode()))
                self.execute("UPDATE runs SET artifact_json = ? WHERE run_id = ?", modified.model_dump_json(), run.run_id)
                response = self.download(run)
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json()["code"], "export_artifact_invalid")
                self.assertNotIn("PRIVATE", response.text)

    def test_fresh_process_reloads_and_rejects_bad_archives_without_reading_user_files(self):
        run = self.finish(self.submit())
        manifest = self.assert_succeeded(run)
        content = self.download(run).content
        path = self.temporary / "download.zip"
        path.write_bytes(content)
        training_pids = {item["pid"] for item in self.logged("stage")}
        command = [sys.executable, str(TESTS / "fake_stage.py"), str(self.control), "check_export", str(path)]

        def check():
            env = {**os.environ, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
            result = subprocess.run(command, capture_output=True, text=True, cwd=self.temporary, timeout=15, env=env)
            self.assertEqual(result.stderr, "")
            message = STAGE_MESSAGE.validate_json(result.stdout)
            return result.returncode, message.model_dump(mode="json")

        status, result = check()
        self.assertEqual(status, 0, result)
        self.assertEqual(result["type"], "verification_done")
        self.assertTrue(result["verification"]["passed"])
        self.assertEqual(result["verification"]["prompt_sha256"], manifest.verification.prompt_sha256)
        self.assertEqual(result["verification"]["output_sha256"], manifest.verification.output_sha256)
        (snapshot,) = self.logged("snapshot", stage="check_export")
        self.assertTrue(snapshot["local_files_only"])
        self.assertEqual(snapshot["revision"], BASE.revision)
        self.assertNotIn(snapshot["pid"], training_pids)
        reload, = [item for item in self.logged("load_model") if item["pid"] == snapshot["pid"]]
        self.assertEqual(reload["offline"], "1")
        self.assertTrue(reload["options"]["local_files_only"])
        self.assertEqual(reload["name"], str(self.snapshot))
        imports = self.logged("import", pid=snapshot["pid"])
        self.assertTrue(imports)
        self.assertTrue(all(item["offline"] == ["1", "1"] for item in imports))
        attached, = [item for item in self.logged("load_adapter") if item["pid"] == snapshot["pid"]]
        self.assertEqual(attached["strict"], "error")
        peft, = self.logged("peft_load", pid=snapshot["pid"])
        self.assertTrue(peft["options"]["local_files_only"])

        path.write_bytes(content[:len(content) // 2])
        status, result = check()
        self.assertEqual((status, result["error"]["code"]), (1, "artifact_invalid"))
        for name in ("model/adapter_config.json", "model/../../escape"):
            with self.subTest(name=name):
                with ZipFile(io.BytesIO(content)) as original, ZipFile(path, "w") as bad:
                    for info in original.infolist():
                        bad.writestr(info, b"{}" if info.filename == name else original.read(info))
                    if name not in original.namelist():
                        bad.writestr(name, b"PRIVATE")
                status, result = check()
                self.assertEqual((status, result["error"]["code"]), (1, "artifact_invalid"))
                self.assertNotIn("PRIVATE", str(result))
        self.assertEqual(self.logged("snapshot", stage="check_export"), [snapshot])
        self.assertFalse((self.temporary / "escape").exists())

        path.write_bytes(content)
        self.ml(no_download=True)
        status, result = check()
        self.assertEqual((status, result["error"]["code"]), (1, "base_model_unavailable"))
        self.assertNotIn(str(self.temporary), str(result))

        for plan in ({"base_load_error": True}, {"base_load_error": "value"}):
            with self.subTest(plan=plan):
                self.ml(**plan)
                status, result = check()
                self.assertEqual((status, result["error"]["code"]), (1, "runtime_error"))
                self.assertNotIn("Download it again", result["error"]["message"])

        self.ml(generated="Different output")
        status, result = check()
        self.assertEqual((status, result["error"]["code"]), (1, "artifact_invalid"))
        self.assertIn("output hash", result["error"]["message"])
        self.assertNotIn("Different output", str(result))

        self.ml()
        # Simulate different publication evidence with a structurally valid archive.
        changed = manifest.model_copy(update={"verification": manifest.verification.model_copy(update={
            "prompt_sha256": "a" * 64,
        })}).model_dump_json().encode()
        with ZipFile(io.BytesIO(content)) as original, ZipFile(path, "w") as variant:
            for info in original.infolist():
                data = original.read(info)
                if info.filename == "model.manifest.json":
                    data = changed
                elif info.filename == "export.json":
                    index = json.loads(data)
                    index["model_manifest"] = ArtifactRef.from_bytes(changed).model_dump()
                    data = json.dumps(index).encode()
                variant.writestr(info, data)
        status, result = check()
        self.assertEqual((status, result["error"]["code"]), (1, "artifact_invalid"))
        self.assertIn("prompt hash", result["error"]["message"])


class ExportStreamTests(IsolatedAsyncioTestCase):
    async def test_closes_the_temporary_stream_through_a_partial_send(self):
        stream = io.BytesIO(b"x" * (2 * 1024 * 1024))
        response = _ExportResponse(stream, filename="model.zip", size=len(stream.getbuffer()), digest="f" * 64)
        sent = []

        async def receive():
            self.fail("With ASGI 2.4 a dropped connection raises from send")

        async def send(message):
            if len(sent) == 2:
                raise OSError("client disconnected")
            sent.append(message)

        with self.assertRaises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        self.assertEqual(sent[0]["status"], 200)
        self.assertTrue(sent[1]["more_body"])
        self.assertLess(len(sent[1]["body"]), 2 * 1024 * 1024)
        self.assertTrue(stream.closed)
