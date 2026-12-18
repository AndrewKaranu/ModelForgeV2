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
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body(INFO), None), (body({"rows": ROWS, "partial": False}), SHA)]) as get:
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
                with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body({"rows": rows, "partial": False}), revision)]):
                    with self.assertRaises(DatasetImportError) as caught:
                        hf.download_source(HuggingFaceSampleRequest(**REQUEST))
                self.assertEqual(caught.exception.body.code, code)

    def test_incomplete_or_unverified_viewer_split_cannot_be_staged(self):
        for metadata, code in (
            ({"partial": True}, "invalid_request"),
            ({}, "provider_unavailable"),
            ({"partial": None}, "provider_unavailable"),
            ({"partial": 0}, "provider_unavailable"),
            ({"partial": "false"}, "provider_unavailable"),
        ):
            with self.subTest(metadata=metadata):
                with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body(dict(metadata, rows=ROWS)), SHA)]):
                    with self.assertRaisesRegex(DatasetImportError, "Import an original file instead") as caught:
                        hf.download_source(HuggingFaceSampleRequest(**REQUEST))
                self.assertEqual(caught.exception.body.code, code)

    def test_exact_file_beyond_display_cap_is_still_pinned_and_must_be_listed(self):
        names = [f"data/{index:03}.jsonl" for index in range(201)]
        metadata = dict(INFO, siblings=[{"rfilename": name} for name in names])
        source_request = HuggingFaceFileRequest(mode="file", dataset_id=ID, revision=SHA, file_path=names[-1])
        with patch.object(hf, "_get", side_effect=[
            (body(metadata), None), (body(metadata), None), (b'{}\n', None),
        ]) as get:
            info = hf.dataset_info(HuggingFaceDatasetRequest(dataset_id=ID, revision=SHA))
            self.assertTrue(info.files_truncated)
            self.assertEqual(info.files, tuple(names[:200]))
            _, _, source = hf.download_source(source_request)
        self.assertEqual(source.file_path, names[-1])
        self.assertTrue(get.call_args.args[0].endswith(f"/resolve/{SHA}/{names[-1]}"))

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


    def test_transport_rejects_bad_encoding_length_and_expired_deadline(self):
        url = "https://huggingface.co/api/datasets/org/dolly"
        hosts = frozenset({"huggingface.co"})
        class Response(io.BytesIO):
            status = 200

        for headers, message in (
            ({"Content-Encoding": "gzip"}, "unsupported response"),
            ({"Content-Length": "4"}, "incomplete"),
        ):
            response = Response(b"123")
            response.headers = headers
            opener = Mock()
            opener.open.return_value = response
            with self.subTest(headers=headers), patch.object(hf, "build_opener", return_value=opener):
                with self.assertRaisesRegex(DatasetImportError, message):
                    hf._get(url, hosts, 16, time.monotonic() + 5)
                self.assertTrue(response.closed)

        opener = Mock()
        opener.open.side_effect = TimeoutError("private diagnostic")
        with patch.object(hf, "build_opener", return_value=opener), patch.object(hf, "monotonic", return_value=5):
            with self.assertRaisesRegex(DatasetImportError, "took too long"):
                hf._get(url, hosts, 16, 5)
            opener.open.assert_not_called()
            with self.assertRaisesRegex(DatasetImportError, "Could not connect"):
                hf._get(url, hosts, 16, 6)
            self.assertEqual(opener.open.call_args.kwargs["timeout"], 1)

        response = Response(b"123")
        response.headers = {}
        opener = Mock()
        opener.open.return_value = response
        with patch.object(hf, "build_opener", return_value=opener), patch.object(hf, "monotonic", side_effect=(1, 2, 6)):
            with self.assertRaisesRegex(DatasetImportError, "took too long"):
                hf._get(url, hosts, 16, 5)
            self.assertTrue(response.closed)

    def test_every_redirect_and_nonredirect_http_error_closes_its_unread_body(self):
        url = "https://huggingface.co/api/datasets/org/dolly"
        hosts = frozenset({"huggingface.co"})
        opener = Mock()
        streams = [io.BytesIO(b"unread redirect") for _ in range(4)]
        opener.open.side_effect = [HTTPError(url, 302, "", {"Location": "/next"}, stream) for stream in streams]
        with patch.object(hf, "build_opener", return_value=opener):
            with self.assertRaisesRegex(DatasetImportError, "unsupported download location"):
                hf._get(url, hosts, 16, time.monotonic() + 5)
            self.assertEqual(opener.open.call_count, 4)
            self.assertTrue(all(stream.closed for stream in streams))
            response = io.BytesIO(b"unread upstream error")
            opener.open.side_effect = HTTPError(url, 503, "", {}, response)
            with self.assertRaisesRegex(DatasetImportError, "could not return this data"):
                hf._get(url, hosts, 16, time.monotonic() + 5)
            self.assertTrue(response.closed)

    def test_metadata_and_row_json_refuse_duplicate_and_nonfinite_values(self):
        for raw in (b'{"a":1,"a":2}', b'{"nested":{"a":1,"a":2}}', b'{"a":NaN}',
                    b'{"a":Infinity}', b'{"a":-Infinity}', b'{"a":1e400}'):
            with self.subTest(raw=raw), self.assertRaisesRegex(DatasetImportError, "unreadable"):
                hf._object(raw)
        self.assertEqual(hf._object(b'{"a":1.5e2}'), {"a": 150.0})


class HuggingFaceImportApiTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "MODELFORGE_DATA_DIR": self.enterContext(TemporaryDirectory()), "MODELFORGE_WEB_DIST": "",
        }))

    def test_pinned_single_column_file_uses_the_original_filename_for_inspection(self):
        file_path = "data/transcripts.csv"
        metadata = dict(INFO, siblings=[{"rfilename": file_path}])
        csv_data = b'conversations\n"[{""role"":""user"",""content"":""Q""},{""role"":""assistant"",""content"":""A""}]"\n'
        request = dict(mode="file", dataset_id=ID, revision=SHA, file_path=file_path)
        with patch.object(hf, "_get", side_effect=[(body(metadata), None), (csv_data, None)]):
            with TestClient(local_app()) as client:
                response = client.post(ROOT + "/hugging-face", json=request)
        self.assertEqual(response.status_code, 201, response.text)
        stage = response.json()
        self.assertEqual(stage["inspection"], {"container": "csv", "columns": ["conversations"]})
        self.assertEqual(stage["provenance"]["file_path"], file_path)

    def test_full_import_with_restarts_and_rejected_row_review(self):
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body({"rows": ROWS, "partial": False}), SHA)]):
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

    def test_splitting_a_schema_four_saved_import_preserves_pinned_provenance(self):
        rows = [
            {"row_idx": 12 + index,
             "row": {"instruction": f"Question {index}", "response": f"Answer {index}"},
             "truncated_cells": []}
            for index in range(100)
        ]
        api = ROOT + "/hugging-face"
        with patch.object(hf, "_get", side_effect=[(body(INFO), None), (body({"rows": rows, "partial": False}), SHA)]):
            with TestClient(local_app()) as client:
                response = client.post(api, json={**REQUEST, "length": 100})
                self.assertEqual(response.status_code, 201, response.text)
                staged = response.json()
                validated = client.post(f"{ROOT}/remote/{staged['source_id']}/validate", json={
                    "mapping": {"container": "jsonl", "prompt": "instruction", "response": "response"},
                })
                self.assertEqual(validated.status_code, 202, validated.text)
                imported = f"{ROOT}/{validated.json()['import_id']}"
                for _ in range(100):
                    if (status := client.get(imported).json())["state"] != "validating":
                        break
                    time.sleep(0.03)
                self.assertEqual(status["state"], "ready", status)
                saved = client.post(imported + "/publish", json={"name": "Pinned"},
                                    headers={"Idempotency-Key": "hf-original"})
                self.assertEqual(saved.status_code, 201, saved.text)
                manifest = saved.json()
                self.assertEqual(manifest["schema_version"], 4)
                version = f"/api/datasets/{manifest['dataset_id']}/versions/{manifest['version_id']}"
                settings = {"seed": 7, "balance_test_kinds": True}
                preview = client.post(version + "/splits/preview", json=settings)
                self.assertEqual(preview.status_code, 200, preview.text)
                self.assertIsNotNone(preview.json()["plan_sha256"])
                publication = client.post(
                    version + "/splits",
                    json={**settings, "plan_sha256": preview.json()["plan_sha256"]},
                    headers={"Idempotency-Key": "hf-split"},
                )
                self.assertEqual(publication.status_code, 201, publication.text)
                for role, count in (("train", 80), ("validation", 10), ("test", 10)):
                    with self.subTest(role=role):
                        entry = publication.json()[role]
                        derived = client.get(f"/api/datasets/{entry['dataset_id']}/versions/{entry['version_id']}").json()
                        self.assertEqual(derived["schema_version"], 4)
                        self.assertEqual(derived["sources"], manifest["sources"])
                        self.assertEqual(derived["sources"][0]["provenance"], staged["provenance"])
                        self.assertEqual(derived["derivation"]["role"], role)
                        self.assertEqual(derived["validation"]["accepted_rows"], count)

    def test_request_never_accepts_a_url_token_or_unbounded_range(self):
        with TestClient(local_app()) as client, patch.object(hf, "_get") as get:
            for change in ({"dataset_id": "https://custom.invalid"}, {"length": 101}, {"offset": -1},
                           {"revision": "../main"}, {"token": "not-a-real-token"}, {"offset": "12"}):
                with self.subTest(change=change):
                    self.assertEqual(client.post(ROOT + "/hugging-face", json={**REQUEST, **change}).status_code, 422)
            get.assert_not_called()
