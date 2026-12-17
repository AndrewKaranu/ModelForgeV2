"""Use published stand-in training output; no GPU, external converter, or Ollama required."""

import io
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from local_client import TestClient
from test_unsloth_worker import WorkerTestCase

from modelforge.api import local_app
from modelforge.deployment_exports import ExportBlocked, register_ollama

FAKE_GGUF = b"GGUF\x03\0\0\0" + (b"\x01" + b"\0" * 7) * 2 + b"fixture" * 10


def merged_files(folder: Path) -> None:
    folder.mkdir()
    for name, content in {
        "config.json": b'{"model_type":"llama"}',
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "model.safetensors": b"test weights",
        "ignored.txt": b"do not package",
    }.items():
        (folder / name).write_bytes(content)


class DeploymentApiTests(WorkerTestCase):
    def test_completed_run_builds_downloads_and_imports_idempotently(self):
        run = self.finish(self.submit())
        self.assert_succeeded(run)
        app = local_app()
        service = app.state.deployment_exports
        path = f"/api/runs/{run.run_id}/deployment-exports"

        def merge(_ref, _raw, _manifest, _store, work):
            out = work / "merged"
            merged_files(out)
            return out

        def convert(_folder, work):
            (work / "model.gguf").write_bytes(FAKE_GGUF)

        def wait(client, name):
            deadline = monotonic() + 10
            while monotonic() < deadline:
                entry = client.get(path).json()[name]
                if entry["state"] != "running":
                    return entry
                sleep(0.02)
            self.fail("Export worker did not stop")

        with TestClient(app) as client, patch.object(service.config, "unavailable", return_value=None), \
                patch.object(service, "_merge", side_effect=merge) as build, \
                patch.object(service, "_convert", side_effect=convert) as gguf, \
                patch("modelforge.deployment_exports.require_ollama"), \
                patch("modelforge.deployment_exports.register_ollama") as ollama:
            self.assertEqual(client.get(path + "/gguf").status_code, 409)
            self.assertEqual(client.post(path, json={"target": "ollama", "host": "example.test"}).status_code, 422)
            self.assertEqual(client.post(path, json={"target": "ollama"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
            self.assertEqual(client.get(path).json()["merged"]["state"], "idle")
            self.assertEqual(client.post(path, json={"target": "merged"}).status_code, 202)
            self.assertEqual(wait(client, "merged")["state"], "ready")
            download = client.get(path + "/merged")
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.headers["x-content-sha256"], sha256(download.content).hexdigest())
            with ZipFile(io.BytesIO(download.content)) as zipped:
                self.assertEqual(zipped.read("model/model.safetensors"), b"test weights")
                self.assertNotIn("model/ignored.txt", zipped.namelist())
                self.assertEqual(json.loads(zipped.read("modelforge-source.json"))["run_id"], run.run_id)
            self.assertEqual(client.post(path, json={"target": "gguf"}).status_code, 202)
            self.assertEqual(wait(client, "gguf")["state"], "ready")
            self.assertEqual(client.get(path + "/gguf").content, FAKE_GGUF)
            store_path = service.path(run.artifact, "gguf")
            store_path.write_bytes(FAKE_GGUF + b"extra")
            self.assertEqual(client.get(path + "/gguf").status_code, 409)
            self.assertEqual(client.get(path).json()["gguf"]["state"], "failed")
            self.assertEqual(client.post(path, json={"target": "gguf"}).status_code, 202)
            self.assertEqual(wait(client, "gguf")["state"], "ready")
            self.assertEqual(client.post(path, json={"target": "ollama"}).status_code, 202)
            self.assertEqual(wait(client, "ollama")["ollama_model"], service.model_name(run.artifact))
            self.assertEqual(client.post(path, json={"target": "ollama"}).status_code, 202)
            self.assertEqual(build.call_count, 3)
            self.assertEqual(gguf.call_count, 2)
            ollama.assert_called_once()
            stream, name, ref = ollama.call_args.args
            self.assertTrue(stream.closed)
            self.assertEqual(name, service.model_name(run.artifact))
            self.assertEqual(ref.sha256, sha256(FAKE_GGUF).hexdigest())

        with TestClient(local_app()) as restarted:
            self.assertEqual(restarted.get(path).json()["gguf"]["state"], "ready")
            self.assertEqual(restarted.get(path).json()["ollama"]["ollama_model"], service.model_name(run.artifact))

    def test_unfinished_run_cannot_start_and_missing_runtime_is_explained(self):
        pending = self.submit("pending")
        run = self.finish(pending)
        self.assert_succeeded(run)
        path = f"/api/runs/{run.run_id}/deployment-exports"
        with TestClient(local_app()) as client:
            self.assertEqual(client.get("/api/runs/missing/deployment-exports").status_code, 404)
            cpu = client.post("/api/runs", headers={"Idempotency-Key": "cpu"}, json={"kind": "cpu_test", "steps": 1}).json()
            self.assertEqual(client.post(f"/api/runs/{cpu['run_id']}/deployment-exports", json={"target": "merged"}).status_code, 409)
            info = client.get(path).json()
            self.assertTrue(all(s["state"] == "idle" for s in info.values()))
            result = client.post(path, json={"target": "merged"})
            self.assertEqual(result.status_code, 409)
            self.assertIn("Unsloth", result.json()["message"])


class LocalOllamaTests(TestCase):
    def setUp(self):
        self.file = Path(self.enterContext(TemporaryDirectory())) / "test.gguf"
        self.file.write_bytes(FAKE_GGUF)
        self.name = "modelforge-123"

    def test_only_local_blob_and_create_protocol_and_verify_show(self):
        requests = []

        def send(method, path, body=None, *, length=None):
            if hasattr(body, "read"):
                self.assertEqual(body.read(), FAKE_GGUF)
                self.assertEqual(length, len(FAKE_GGUF))
            requests.append((method, path, body))
            match method, path:
                case "GET", "/api/version":
                    return 200, {"version": "fixture"}
                case "POST", "/api/show":
                    return (200 if len(requests) > 2 else 404), {}
                case "HEAD", _:
                    return 404, {}
                case "POST", "/api/create":
                    return 200, {"status": "success"}
                case "POST", _:
                    return 201, {}
            self.fail("Unexpected Ollama request")

        with patch("modelforge.deployment_exports._ollama_request", side_effect=send):
            register_ollama(io.BytesIO(self.file.read_bytes()), self.name)
        digest = "sha256:" + sha256(FAKE_GGUF).hexdigest()
        self.assertEqual([(a, b) for a, b, _ in requests], [
            ("GET", "/api/version"), ("POST", "/api/show"), ("HEAD", f"/api/blobs/{digest}"),
            ("POST", f"/api/blobs/{digest}"), ("POST", "/api/create"), ("POST", "/api/show"),
        ])
        self.assertEqual(requests[4][2], {"model": self.name, "files": {"model.gguf": digest}, "stream": False})

    def test_existing_tag_or_unverified_import_is_not_reported_successful(self):
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[(200, {"version": "x"}), (200, {})]) as send:
            with self.assertRaisesRegex(ExportBlocked, "already has"):
                register_ollama(io.BytesIO(self.file.read_bytes()), self.name)
            self.assertEqual(send.call_count, 2)
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[
            (200, {"version": "x"}), (404, {}), (200, {}), (200, {"status": "success"}), (404, {}),
        ]):
            with self.assertRaisesRegex(ExportBlocked, "couldn't verify"):
                register_ollama(io.BytesIO(self.file.read_bytes()), self.name)

    def test_import_file_with_wrong_signature_is_rejected_before_upload(self):
        self.file.write_bytes(b"not gguf")
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[(200, {"version": "x"}), (404, {})]) as send:
            with self.assertRaisesRegex(ExportBlocked, "valid GGUF"):
                register_ollama(io.BytesIO(self.file.read_bytes()), self.name)
            self.assertEqual(send.call_count, 2)
