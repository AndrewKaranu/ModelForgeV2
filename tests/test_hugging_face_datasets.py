"""Network-free verification of Hugging Face transport, provenance and the local import API."""

import io
import json
import os
import time
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from local_client import TestClient
from modelforge import hugging_face_datasets as hf
from modelforge.api import local_app
from modelforge.dataset_contracts import ArtifactRef
from modelforge.dataset_import_api import DatasetImportError, HuggingFaceDatasetRequest, HuggingFaceFileRequest, HuggingFaceSampleRequest


SHA = "a" * 40
ID = "org/dolly"
ROOT = "/api/datasets/imports"
REQUEST = dict(mode="sample", dataset_id=ID, revision=SHA, config="default", split="train", offset=12, length=3)
INFO = dict(id=ID, sha=SHA, private=False, gated=False, siblings=[
    {"rfilename": "data/dolly.jsonl"}, {"rfilename": "shard.parquet"}, {"rfilename": "builder.py"},
])
ROWS = [
    {"row_idx": 12 + i, "row": {"instruction": f"Q{i}", "context": "C", "response": answer}, "truncated_cells": []}
    for i, answer in enumerate(["A", "", "A3"])
]


def body(value):
    return json.dumps(value).encode()


class HuggingFaceProviderTests(TestCase):
    def test_public_metadata_and_pinned_sample_range(self):
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body(INFO), None), (body({"rows": ROWS}), SHA)]) as get:
            self.assertEqual(hf.dataset_info(HuggingFaceDatasetRequest(dataset_id=ID)).files, ("data/dolly.jsonl",))
            filename, data, source = hf.download_source(HuggingFaceSampleRequest(**REQUEST))
        self.assertEqual(filename, "hugging-face-sample.jsonl")
        self.assertEqual([json.loads(row) for row in data.splitlines()], [item["row"] for item in ROWS])
        self.assertEqual((source.revision, source.offset, source.length), (SHA, 12, 3))
        self.assertTrue(get.call_args_list[1].args[0].endswith("/revision/" + SHA))
        parsed = urlsplit(get.call_args_list[2].args[0])
        self.assertEqual(parsed.hostname, "datasets-server.huggingface.co")
        self.assertEqual(parse_qs(parsed.query), {
            "dataset": [ID], "config": ["default"], "split": ["train"], "offset": ["12"], "length": ["3"],
        })

    def test_viewer_refuses_unknown_revision_and_incomplete_rows(self):
        tests = [
            (None, ROWS, "provider_revision_mismatch"), ("b" * 40, ROWS, "provider_revision_mismatch"),
            (SHA, [dict(ROWS[0], truncated_cells=["context"])], "invalid_request"),
            (SHA, [dict(ROWS[0], row_idx=15)], "provider_unavailable"),
            (SHA, [], "invalid_request"),
        ]
        for revision, rows, code in tests:
            with self.subTest(revision=revision, code=code):
                with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body({"rows": rows}), revision)]):
                    with self.assertRaises(DatasetImportError) as caught:
                        hf.download_source(HuggingFaceSampleRequest(**REQUEST))
                self.assertEqual(caught.exception.body.code, code)

    def test_pinned_original_file_only_and_no_access_to_gated_data(self):
        request = dict(mode="file", dataset_id=ID, revision=SHA, file_path="data/dolly.jsonl")
        raw = b'{"instruction":"Q","response":"A"}\n'
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (raw, None)]) as get:
            name, payload, source = hf.download_source(HuggingFaceFileRequest(**request))
        self.assertEqual((name, payload, source.file_path), ("dolly.jsonl", raw, request["file_path"]))
        self.assertTrue(get.call_args.args[0].endswith("/resolve/" + SHA + "/data/dolly.jsonl"))
        for path in ("data/missing.jsonl", "data/../dolly.jsonl", "https://another.invalid/data.csv", "builder.py"):
            with self.subTest(path=path), patch.object(hf, "_get", return_value=(body(INFO), None)) as get:
                with self.assertRaises(DatasetImportError):
                    hf.download_source(HuggingFaceFileRequest(**{**request, "file_path": path}))
                self.assertLessEqual(get.call_count, 1)
        with patch.object(hf, "_get", return_value=(body(dict(INFO, gated="auto")), None)) as get:
            with self.assertRaisesRegex(DatasetImportError, "public, ungated"):
                hf.download_source(HuggingFaceFileRequest(**request))
            self.assertEqual(get.call_count, 1)

    def test_transport_bounded_anonymous_and_hides_upstream_errors(self):
        opener = Mock()
        class Response(io.BytesIO):
            status = 200
            headers = {}

        url = "https://huggingface.co/api/datasets/org/dolly"
        deadline = time.monotonic() + 30
        with patch.dict(os.environ, {"HF_TOKEN": "not-a-real-token", "HF_ENDPOINT": "https://custom.invalid"}):
            with patch.object(hf, "build_opener", return_value=opener):
                opener.open.return_value = Response(b"1234")
                with self.assertRaises(DatasetImportError) as caught:
                    hf._get(url, frozenset({"huggingface.co"}), 3, deadline)
                self.assertEqual(caught.exception.body.code, "payload_too_large")
                req = opener.open.call_args.args[0]
                self.assertEqual(req.full_url, url)
                self.assertNotIn("Authorization", req.headers)
                self.assertNotIn("Cookie", req.headers)
                opener.open.return_value = Response(b"123")
                self.assertEqual(hf._get(url, frozenset({"huggingface.co"}), 3, deadline), (b"123", None))
                for status, name in [(401, "provider_access_denied"), (404, "provider_not_found"), (429, "provider_rate_limited"), (500, "provider_unavailable")]:
                    opener.open.side_effect = HTTPError(url, status, "server diagnostic", None, None)
                    with self.assertRaises(DatasetImportError) as error:
                        hf._get(url, frozenset({"huggingface.co"}), 3, deadline)
                    self.assertEqual(error.exception.body.code, name)
                    self.assertNotIn("server diagnostic", str(error.exception))

        destination = "https://us.aws.cdn.hf.co/blob"
        redirected = Mock()
        redirected.open.side_effect = [HTTPError(url, 302, "", {"Location": destination}, None), Response(b"123")]
        response = hf._open(redirected, url, hf._FILE_HOSTS, deadline)
        response.close()
        req = redirected.open.call_args.args[0]
        self.assertEqual(req.full_url, destination)
        self.assertNotIn("Authorization", req.headers)
        for location in ("http://huggingface.co/plain", "https://huggingface.co.other.invalid/file",
                         "https://someone@huggingface.co/file", "https://huggingface.co:123/file"):
            blocked = Mock()
            blocked.open.side_effect = HTTPError(url, 302, "", {"Location": location}, None)
            with self.subTest(location=location), self.assertRaises(DatasetImportError):
                hf._open(blocked, url, hf._FILE_HOSTS, deadline)
            self.assertEqual(blocked.open.call_count, 1)



class HuggingFaceImportApiTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "MODELFORGE_DATA_DIR": self.enterContext(TemporaryDirectory()), "MODELFORGE_WEB_DIST": "",
        }))

    def test_full_import_with_restarts_and_rejected_row_review(self):
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body({"rows": ROWS}), SHA)]):
            with TestClient(local_app()) as client:
                resp = client.post(ROOT + "/hugging-face", json=REQUEST)
                self.assertEqual(resp.status_code, 201, resp.text)
                stage = resp.json()
        expected = stage["provenance"]
        self.assertEqual((expected["dataset_id"], expected["offset"], expected["length"]), (ID, 12, 3))
        mapping = {"container": "jsonl", "prompt": "instruction", "context": "context", "response": "response"}
        route = f"{ROOT}/remote/{stage['source_id']}/validate"
        # The bytes and provider metadata are local after staging. No second download after mapping/restart.
        app = local_app()
        with patch.object(app.state.dataset_imports, "_complete_validation"), TestClient(app) as client:
            denied = client.post(route, json={"mapping": mapping, "provenance": expected})
            self.assertEqual(denied.status_code, 422)
            started = client.post(route, json={"mapping": mapping})
            self.assertEqual(started.status_code, 202, started.text)
            staged_import = f"{ROOT}/{started.json()['import_id']}"

        with TestClient(local_app()) as client:
            for _ in range(100):
                status = client.get(staged_import).json()
                if status["state"] != "validating":
                    break
                time.sleep(0.03)
            self.assertEqual(status["state"], "ready", status)
            self.assertEqual(status["source"]["provenance"], expected)
            self.assertEqual(status["validation"]["rejected_rows"], 1)
            rows = client.get(staged_import + "/rows").json()["rows"]
            self.assertEqual([item["status"] for item in rows], ["accepted", "rejected", "accepted"])
            self.assertEqual(rows[0]["row"]["messages"][0]["content"], "Q0\n\nC")
            path = staged_import + "/publish"
            self.assertEqual(client.post(path, json={"name": "Dolly"}, headers={"Idempotency-Key": "missing"}).status_code, 409)
            saved = client.post(path, json={"name": "Dolly", "allow_excluded_rows": True}, headers={"Idempotency-Key": "approved"})
            self.assertEqual(saved.status_code, 201, saved.text)
            version = saved.json()
            self.assertEqual(version["schema_version"], 4)
        with TestClient(local_app()) as client:
            result = client.get(f"/api/datasets/{version['dataset_id']}/versions/{version['version_id']}")
            self.assertEqual(result.json(), version)
            source = version["sources"][0]
            self.assertEqual(source["provenance"], expected)
            self.assertEqual({k: v for k, v in source["mapping"].items() if v}, mapping)
            with client.app.state.dataset_imports.store.artifacts.open(ArtifactRef.model_validate(source["artifact"])) as data:
                self.assertEqual([json.loads(row) for row in data], [item["row"] for item in ROWS])

    def test_request_never_accepts_a_url_token_or_unbounded_range(self):
        with TestClient(local_app()) as client, patch.object(hf, "_get") as get:
            for change in ({"dataset_id": "https://custom.invalid"}, {"length": 101}, {"offset": -1},
                           {"revision": "../main"}, {"token": "not-a-real-token"}, {"offset": "12"}):
                with self.subTest(change=change):
                    self.assertEqual(client.post(ROOT + "/hugging-face", json={**REQUEST, **change}).status_code, 422)
            get.assert_not_called()
