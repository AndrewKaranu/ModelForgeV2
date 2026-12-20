"""Mock only the providers; exercise the real staged import, validation and save."""
import hashlib
import io
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient
from modelforge.api import build_local_app
from modelforge import hugging_face_datasets as hf
from modelforge import kaggle_source as kaggle
from modelforge.hosted_jsonl import MAX_BYTES, MAX_LINE, check_lines
from modelforge.dataset_import_api import DatasetImportError


class HostedLargeFileTests(TestCase):
    def test_file_routes_stage_validate_and_publish(self):
        root = "/api/datasets/imports"
        revision = "a" * 40
        path = "data/train.jsonl"
        block = b'{"prompt":"Q","answer":"A","extra":"' + b'x' * 65536 + b'"}\n'
        count = int(os.getenv("MODELFORGE_TEST_LARGE_ROWS", "257"))
        expected = hashlib.sha256()
        for _ in range(count):
            expected.update(block)

        def copy(target):
            for _ in range(count):
                target.write(block)

        def hub_copy(url, hosts, limit, deadline, target):
            self.assertEqual(limit, MAX_BYTES)
            self.assertTrue(url.endswith(f"/resolve/{revision}/{path}"))
            copy(target)

        def kaggle_copy(source, target, *, max_bytes):
            self.assertEqual(max_bytes, MAX_BYTES)
            self.assertEqual(source.version, 3)
            copy(target)

        for provider in ("hugging-face", "kaggle"):
            with self.subTest(provider=provider), TemporaryDirectory() as tmp:
                with patch.object(hf, "_hub_info", return_value=("org/data", revision, {path})), patch.object(
                    hf, "_copy", side_effect=hub_copy
                ), patch.object(kaggle, "download_kaggle_file", side_effect=kaggle_copy), TestClient(
                    build_local_app(None, data_dir=Path(tmp))
                ) as client:
                    body = dict(dataset_id="org/data", file_path=path)
                    body.update(dict(revision=revision, mode="file") if provider == "hugging-face" else dict(version=3))
                    stage = client.post(root + "/" + provider, json=body)
                    self.assertEqual(stage.status_code, 201, stage.text)
                    sid = stage.json()["source_id"]
                    plan = dict(container="jsonl", prompt="prompt", response="answer")
                    pending = client.post(f"{root}/remote/{sid}/validate", json={"mapping": plan})
                    self.assertEqual(pending.status_code, 202, pending.text)
                    url = root + "/" + pending.json()["import_id"]
                    for _ in range(1000):
                        result = client.get(url).json()
                        if result["state"] != "validating":
                            break
                        time.sleep(.02)
                    self.assertEqual(result["state"], "ready", result)
                    self.assertEqual(result["validation"]["accepted_rows"], count)
                    saved = client.post(url + "/publish", headers={"Idempotency-Key":"verified"}, json={"name":"Synthetic"})
                    self.assertEqual(saved.status_code, 201, saved.text)
                    source = saved.json()["sources"][0]
                    self.assertEqual(source["artifact"]["sha256"], expected.hexdigest())
                    self.assertEqual(source["provenance"]["file_path"], path)
                    self.assertEqual(source["provenance"]["revision"], revision if provider == "hugging-face" else "3")

    def test_oversized_line_or_disguised_table_refused_before_inspection(self):
        for payload in (b'{"x":1}\n' + b'x' * (MAX_LINE + 1), b"  [1,2]\n"):
            with self.assertRaises(DatasetImportError):
                check_lines(io.BytesIO(payload))

    def test_transfer_failure_leaves_no_temporary_file_or_ready_stage(self):
        import sqlite3
        from types import SimpleNamespace

        with TemporaryDirectory() as tmp, TestClient(build_local_app(None, data_dir=Path(tmp))) as client:
            def download(source, target, *, max_bytes):
                target.write(b'{"a":0}\n')
                target.write(b'x' * (9 * 1024 * 1024))
            with patch.object(kaggle, "download_kaggle_file", side_effect=download), patch(
                "modelforge.hosted_jsonl.shutil.disk_usage",
                side_effect=[SimpleNamespace(free=1024**3), SimpleNamespace(free=0)],
            ):
                result = client.post("/api/datasets/imports/kaggle", json={
                    "dataset_id": "org/data", "version": 1, "file_path": "data/train.jsonl",
                })
            self.assertEqual(result.json()["code"], "save_failed", result.text)
            stores = list(Path(tmp).rglob("staging"))
            self.assertTrue(stores)
            self.assertTrue(all(not any(store.iterdir()) for store in stores))
            for db in Path(tmp).rglob("*.sqlite3"):
                with sqlite3.connect(db) as conn:
                    if conn.execute("select 1 from sqlite_master where name='dataset_remote_sources'").fetchone():
                        self.assertEqual(conn.execute("select count(*) from dataset_remote_sources").fetchone()[0], 0)
