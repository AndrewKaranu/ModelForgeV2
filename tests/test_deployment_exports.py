"""Use published stand-in training output; no GPU, external converter, or Ollama required."""

import io
import json
import os
import struct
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
from modelforge.deployment_exports import ExportBlocked, _merged_files, register_ollama
from modelforge.export_weights import InvalidWeights, UnsupportedBase, inspect_weights
from modelforge.process_lock import gpu_lock_path, is_locked, try_lock

def weights(entries=None, *, data=b"\x00\x00"):
    if entries is None:
        entries = {"model.embed_tokens.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, len(data)]}}
    header = json.dumps(entries).encode()
    return struct.pack("<Q", len(header)) + header + data


FAKE_GGUF = b"GGUF\x03\0\0\0" + (b"\x01" + b"\0" * 7) * 2 + b"fixture" * 10


def merged_files(folder: Path) -> None:
    folder.mkdir()
    for name, content in {
        "config.json": b'{"model_type":"llama"}',
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "model.safetensors": weights(),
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

        def merge(_ref, _raw, _manifest, _store, work, **_kwargs):
            out = work / "merged"
            merged_files(out)
            return out

        def convert(_folder, work, **_kwargs):
            (work / "model.gguf").write_bytes(FAKE_GGUF)

        def wait(client, name):
            deadline = monotonic() + 10
            while monotonic() < deadline:
                entry = client.get(path).json()[name]
                if entry["state"] != "running":
                    return entry
                sleep(0.02)
            self.fail("Export worker did not stop")

        held = try_lock(gpu_lock_path())
        self.assertIsNotNone(held)
        self.addCleanup(os.close, held)
        legacy = service.root.parent / run.artifact.sha256
        legacy.mkdir(parents=True)
        (legacy / "q4_k_m.gguf").write_bytes(b"old unverified bytes")
        (legacy / "q4_k_m.gguf.checksum.json").write_text("{}")
        abandoned = service.root / run.artifact.sha256 / ".building-test-old"
        abandoned.mkdir(parents=True)
        (abandoned / "stale").write_bytes(b"orphan scratch")

        with TestClient(app) as client, patch.object(service.config, "unavailable", return_value=None), \
                patch.object(service, "_merge", side_effect=merge) as build, \
                patch.object(service, "_convert", side_effect=convert) as gguf, \
                patch("modelforge.deployment_exports.require_ollama"), \
                patch("modelforge.deployment_exports.register_ollama") as ollama, \
                patch("modelforge.deployment_exports._ollama_has_blob", return_value=True) as presence:
            self.assertEqual(client.get(path + "/gguf").status_code, 409)
            self.assertEqual(client.post(path, json={"target": "ollama", "host": "example.test"}).status_code, 422)
            self.assertEqual(client.post(path, json={"target": "ollama"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
            self.assertEqual(client.get(path).json()["merged"]["state"], "idle")
            self.assertEqual(client.post(path, json={"target": "merged"}).status_code, 202)
            self.assertEqual(wait(client, "merged")["state"], "ready")
            self.assertTrue(is_locked(gpu_lock_path()))
            self.assertFalse(abandoned.exists())
            self.assertTrue(legacy.is_dir())
            download = client.get(path + "/merged")
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.headers["x-content-sha256"], sha256(download.content).hexdigest())
            with ZipFile(io.BytesIO(download.content)) as zipped:
                self.assertEqual(zipped.read("model/model.safetensors"), weights())
                self.assertNotIn("model/ignored.txt", zipped.namelist())
                self.assertEqual(json.loads(zipped.read("modelforge-source.json"))["run_id"], run.run_id)
            self.assertEqual(client.post(path, json={"target": "gguf"}).status_code, 202)
            self.assertEqual(wait(client, "gguf")["state"], "ready")
            downloaded = client.get(path + "/gguf")
            self.assertEqual(downloaded.content, FAKE_GGUF)
            partial = client.get(path + "/gguf", headers={"Range": "bytes=10-19", "If-Range": downloaded.headers["etag"]})
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.content, FAKE_GGUF[10:20])
            self.assertEqual(partial.headers["content-range"], f"bytes 10-19/{len(FAKE_GGUF)}")
            suffix = client.get(path + "/gguf", headers={"Range": "bytes=-7"})
            self.assertEqual((suffix.status_code, suffix.content), (206, FAKE_GGUF[-7:]))
            self.assertEqual(client.get(path + "/gguf", headers={"Range": "bytes=500-"}).status_code, 416)
            stale = client.get(path + "/gguf", headers={"Range": "bytes=10-", "If-Range": '"old"'})
            self.assertEqual((stale.status_code, stale.content), (200, FAKE_GGUF))
            store_path = service.path(run.artifact, "gguf")
            store_path.write_bytes(FAKE_GGUF + b"extra")
            self.assertEqual(client.get(path + "/gguf").status_code, 409)
            self.assertEqual(client.get(path).json()["gguf"]["state"], "failed")
            self.assertEqual(client.post(path, json={"target": "gguf"}).status_code, 202)
            self.assertEqual(wait(client, "gguf")["state"], "ready")
            self.assertEqual(client.post(path, json={"target": "ollama"}).status_code, 202)
            self.assertEqual(wait(client, "ollama")["ollama_model"], service.model_name(run.artifact))
            presence.return_value = False
            self.assertIn("no longer registered", client.get(path).json()["ollama"]["message"])
            presence.return_value = True
            self.assertEqual(client.post(path, json={"target": "ollama"}).status_code, 202)
            self.assertEqual(wait(client, "ollama")["ollama_model"], service.model_name(run.artifact))
            self.assertEqual(build.call_count, 3)
            self.assertEqual(gguf.call_count, 2)
            self.assertEqual(ollama.call_count, 2)
            stream, name, ref = ollama.call_args.args
            self.assertTrue(stream.closed)
            self.assertEqual(name, service.model_name(run.artifact))
            self.assertEqual(ref.sha256, sha256(FAKE_GGUF).hexdigest())

        with TestClient(local_app()) as restarted, patch("modelforge.deployment_exports._ollama_has_blob", return_value=True):
            self.assertEqual(restarted.get(path).json()["gguf"]["state"], "ready")
            self.assertEqual(restarted.get(path).json()["ollama"]["ollama_model"], service.model_name(run.artifact))

    def test_failing_independent_reload_blocks_both_archive_and_conversion(self):
        run = self.finish(self.submit())
        self.assert_succeeded(run)
        app = local_app()
        service = app.state.deployment_exports
        path = f"/api/runs/{run.run_id}/deployment-exports"
        observed = []

        def command(arguments, _work, **_kwargs):
            mode, _adapter, _manifest, output = arguments[-4:]
            observed.append(mode)
            if mode == "merge":
                merged_files(Path(output))
                return 0
            return 25  # Fresh reload rejected a checkpoint with valid header layout.

        with TestClient(app) as client, patch.object(service.config, "unavailable", return_value=None), \
                patch.object(service, "_command", side_effect=command), patch.object(service, "_convert") as convert:
            for name in ("merged", "gguf"):
                self.assertEqual(client.post(path, json={"target": name}).status_code, 202)
                deadline = monotonic() + 5
                while monotonic() < deadline:
                    failed = client.get(path).json()[name]
                    if failed["state"] != "running":
                        break
                    sleep(0.02)
                self.assertEqual(failed["state"], "failed")
                self.assertIn("strict verification", failed["message"])
                self.assertEqual(client.get(path + "/" + name).status_code, 409)
            self.assertEqual(observed, ["merge", "verify", "merge", "verify"])
            convert.assert_not_called()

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
            self.assertIn("pinned base", result.json()["message"])


class DenseWeightsTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "model"
        merged_files(self.folder)
        self.shard = self.folder / "model.safetensors"

    def test_reject_old_quantized_merge_and_pinned_quantized_base(self):
        self.shard.write_bytes(weights({
            "model.layers.0.self_attn.q_proj.base_layer.weight.quant_state.bitsandbytes__nf4": {
                "dtype": "U8", "shape": [2], "data_offsets": [0, 2],
            },
        }))
        with self.assertRaises(UnsupportedBase):
            inspect_weights(self.folder, base=True)
        with self.assertRaises(InvalidWeights):
            inspect_weights(self.folder)
        with self.assertRaisesRegex(ExportBlocked, "dense weight validation"):
            _merged_files(self.folder)

    def test_reject_corrupt_incomplete_or_non_16_bit_data(self):
        valid = weights()
        raw = b'{"x":{"dtype":"F16","dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
        duplicate = struct.pack("<Q", len(raw)) + raw + b"00"
        for payload in (valid[:-1], valid + b"extra", duplicate, weights({
            "model.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }, data=b"0000")):
            with self.subTest(payload=payload):
                self.shard.write_bytes(payload)
                with self.assertRaises(InvalidWeights):
                    inspect_weights(self.folder)
        self.shard.write_bytes(valid)
        self.assertEqual(inspect_weights(self.folder), 2)

    def test_exported_weights_must_use_the_recorded_storage_dtype(self):
        self.assertEqual(inspect_weights(self.folder, expected_dtype="F16"), 2)
        with self.assertRaisesRegex(InvalidWeights, "recorded precision"):
            inspect_weights(self.folder, expected_dtype="BF16")

    def test_sharded_model_requires_complete_exact_map(self):
        names = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        self.shard.rename(self.folder / names[0])
        (self.folder / names[1]).write_bytes(weights({
            "model.layers.0.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
        }))
        index = self.folder / "model.safetensors.index.json"
        mapping = {"model.embed_tokens.weight": names[0], "model.layers.0.weight": names[1]}
        index.write_text(json.dumps({"weight_map": mapping}))
        self.assertEqual(inspect_weights(self.folder), 4)
        mapping["model.layers.0.weight"] = names[0]
        index.write_text(json.dumps({"weight_map": mapping}))
        with self.assertRaisesRegex(InvalidWeights, "exactly match"):
            inspect_weights(self.folder)


class LocalOllamaTests(TestCase):
    def setUp(self):
        self.name = "modelforge-v2-123"
        self.digest = "sha256:" + sha256(FAKE_GGUF).hexdigest()

    def shown(self, digest=None):
        digest = digest or self.digest
        return 200, {"modelfile": f'''# Ollama generated
# FROM tag

FROM /home/cache/blobs/{digest.replace(":", "-")}
TEMPLATE """fixture"""'''}

    def test_local_blob_create_and_exact_layer_verification(self):
        requests = []

        def send(method, path, body=None, *, length=None, timeout=45):
            if hasattr(body, "read"):
                self.assertEqual(body.read(), FAKE_GGUF)
                self.assertEqual(length, len(FAKE_GGUF))
            requests.append((method, path, body))
            match method, path:
                case "GET", "/api/version":
                    return 200, {"version": "fixture"}
                case "POST", "/api/show":
                    return self.shown() if len(requests) > 6 else (404, {})
                case "HEAD", _:
                    return 404, {}
                case "POST", "/api/create":
                    return 200, {"status": "success"}
                case "POST", _:
                    return 201, {}
            self.fail("Unexpected Ollama request")

        with patch("modelforge.deployment_exports._ollama_request", side_effect=send):
            register_ollama(io.BytesIO(FAKE_GGUF), self.name)
        self.assertEqual([(a, b) for a, b, _ in requests], [
            ("GET", "/api/version"), ("POST", "/api/show"), ("HEAD", f"/api/blobs/{self.digest}"),
            ("POST", f"/api/blobs/{self.digest}"), ("POST", "/api/show"), ("POST", "/api/create"), ("POST", "/api/show"),
        ])
        self.assertEqual(requests[5][2], {"model": self.name, "files": {"model.gguf": self.digest}, "stream": False})

    def test_existing_exact_blob_can_repair_missing_receipt_without_write(self):
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[
            (200, {"version": "fixture"}), self.shown(),
        ]) as send:
            register_ollama(io.BytesIO(FAKE_GGUF), self.name)
            self.assertEqual([call.args[1] for call in send.call_args_list], ["/api/version", "/api/show"])

    def test_lost_create_response_reconciles_exact_blob(self):
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[
            (200, {"version": "fixture"}), (404, {}), (200, {}), (404, {}),
            ExportBlocked("Lost response."), self.shown(),
        ]) as send:
            register_ollama(io.BytesIO(FAKE_GGUF), self.name)
            self.assertEqual([call.args[1] for call in send.call_args_list].count("/api/create"), 1)

    def test_colliding_or_unattested_tag_is_never_adopted(self):
        for mismatched in [self.shown("sha256:" + "0" * 64), (200, {}), (200, {
            "modelfile": self.shown()[1]["modelfile"] + "\nADAPTER /home/other",
        })]:
            with (self.subTest(mismatched=mismatched),
                  patch("modelforge.deployment_exports._ollama_request",
                        side_effect=[(200, {"version": "fixture"}), mismatched]) as send):
                with self.assertRaisesRegex(ExportBlocked, "left it unchanged"):
                    register_ollama(io.BytesIO(FAKE_GGUF), self.name)
                self.assertEqual(send.call_count, 2)
        with patch("modelforge.deployment_exports._ollama_request", side_effect=[
            (200, {"version": "fixture"}), (404, {}), (200, {}), (404, {}), (200, {"status": "success"}), (404, {}),
        ]):
            with self.assertRaisesRegex(ExportBlocked, "couldn't verify"):
                register_ollama(io.BytesIO(FAKE_GGUF), self.name)

    def test_bad_gguf_does_not_reach_the_daemon(self):
        with patch("modelforge.deployment_exports._ollama_request") as send:
            with self.assertRaisesRegex(ExportBlocked, "valid GGUF"):
                register_ollama(io.BytesIO(b"not gguf"), self.name)
            send.assert_not_called()
