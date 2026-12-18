"""Exercise the Kaggle route through staging, mapping, saving and reopening."""
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge.api import build_local_app
from modelforge.kaggle_source import KaggleSource, KaggleSourceError

IMPORTS = "/api/datasets/imports"
INPUT = {"dataset_id": "https://www.kaggle.com/datasets/example/brief-qa", "version": 3, "file_path": "files/train.csv"}
RAW = b"question,answer\nWhere,Here\nMissing,\n"


class KaggleImportTests(TestCase):
    def test_kaggle_file_mapping_and_saved_provenance(self):
        with TemporaryDirectory() as tmp:
            def app():
                return build_local_app(None, data_dir=Path(tmp))

            def download(source, target, *, max_bytes):
                self.assertEqual(source, KaggleSource("example/brief-qa", 3, "files/train.csv"))
                self.assertEqual(max_bytes, 16 * 1024 * 1024)
                target.write(RAW)

            with patch("modelforge.kaggle_source.download_kaggle_file", side_effect=download), TestClient(app()) as client:
                result = client.post(IMPORTS + "/kaggle", json=INPUT)
                self.assertEqual(result.status_code, 201, result.text)
                result = result.json()
                self.assertEqual(result["filename"], "train.csv")
                self.assertEqual(result["inspection"], {"container": "csv", "columns": ["question", "answer"]})
                pinned = {k: v for k, v in result["provenance"].items() if v is not None}
                self.assertEqual(pinned, {"provider": "kaggle", "dataset_id": "example/brief-qa", "revision": "3",
                                          "file_path": "files/train.csv"})
                mapping = {"container": "csv", "prompt": "question", "response": "answer"}
                started = client.post(f'{IMPORTS}/remote/{result["source_id"]}/validate', json={"mapping": mapping})
                self.assertEqual(started.status_code, 202, started.text)
                route = f'{IMPORTS}/{started.json()["import_id"]}'
                limit = time.monotonic() + 5
                while time.monotonic() < limit:
                    ready = client.get(route).json()
                    if ready["state"] != "validating":
                        break
                    time.sleep(0.02)
                self.assertEqual(ready["state"], "ready", ready)
                self.assertEqual(ready["validation"], {"total_rows": 2, "accepted_rows": 1, "rejected_rows": 1})
                body = {"name": "Pinned Kaggle QA", "allow_excluded_rows": False}
                denied = client.post(route + "/publish", headers={"Idempotency-Key": "no"}, json=body)
                self.assertEqual(denied.status_code, 409, denied.text)
                body["allow_excluded_rows"] = True
                saved = client.post(route + "/publish", headers={"Idempotency-Key": "yes"}, json=body)
                self.assertEqual(saved.status_code, 201, saved.text)
                manifest = saved.json()

            with TestClient(app()) as client:
                path = f'/api/datasets/{manifest["dataset_id"]}/versions/{manifest["version_id"]}'
                self.assertEqual(client.get(path).json(), manifest)
                self.assertEqual(manifest["schema_version"], 4)
                source = manifest["sources"][0]
                self.assertEqual(source["artifact"]["sha256"], hashlib.sha256(RAW).hexdigest())
                self.assertEqual({k: v for k, v in source["provenance"].items() if v is not None}, pinned)
                self.assertEqual([m["content"] for m in client.get(path + "/rows").json()["rows"][0]["messages"]],
                                 ["Where", "Here"])

    def test_missing_version_and_provider_unavailable(self):
        with TemporaryDirectory() as tmp, TestClient(build_local_app(None, data_dir=Path(tmp))) as client:
            route = IMPORTS + "/kaggle"
            self.assertEqual(client.post(route, json={**INPUT, "version": 0}).status_code, 422)
            failure = KaggleSourceError("provider_not_found", "Kaggle could not find that version.")
            with patch("modelforge.kaggle_source.download_kaggle_file", side_effect=failure):
                response = client.post(route, json=INPUT)
                self.assertEqual(response.status_code, 404, response.text)
                self.assertEqual(response.json()["code"], "provider_not_found")
