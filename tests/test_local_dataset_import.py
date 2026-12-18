import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge.api import local_app
from modelforge.dataset_contracts import ArtifactRef


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "docs" / "tasks" / "fixtures"
FIXTURE = json.loads((ROOT / "contracts/fixtures/dataset-import.json").read_bytes())
MIXED = FIXTURE_DIR / "mf-001b-mixed-conversations.jsonl"
ALPACA = FIXTURE_DIR / "mf-001b-legacy-alpaca.jsonl"
DATASETS = "/api/datasets"
IMPORTS = f"{DATASETS}/imports"
NOW = datetime(2026, 11, 28, 15, tzinfo=UTC)


class LocalDatasetImportTests(TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": self.directory, "MODELFORGE_WEB_DIST": ""}))

    def make_app(self, *, now=NOW):
        app = local_app()
        app.state.dataset_imports.clock = lambda: now
        return app

    def start(self, client, data=MIXED.read_bytes(), *, filename=MIXED.name, hint="auto"):
        response = client.post(
            IMPORTS, files={"file": (filename, data, "application/x-ndjson")}, data={"format_hint": hint},
        )
        self.assertEqual(response.status_code, 202, response.text)
        pending = response.json()
        self.assertEqual(pending["state"], "validating")
        return f"{IMPORTS}/{pending['import_id']}"

    def wait_for_validation(self, client, route):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            response = client.get(route)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            if data["state"] != "validating":
                return data
            time.sleep(0.01)
        self.fail("Dataset validation did not finish")

    @staticmethod
    def publish(client, route, key="attempt-1", *, name="Returns", exclude=True):
        return client.post(
            f"{route}/publish", json={"name": name, "allow_excluded_rows": exclude},
            headers={"Idempotency-Key": key},
        )

    def assert_stored_ref(self, client, manifest):
        """Check that the route returns the checksum and size of the manifest file on disk."""
        ids = {key: manifest[key] for key in ("dataset_id", "version_id")}
        response = client.get(f"{DATASETS}/{ids['dataset_id']}/versions/{ids['version_id']}/ref")
        self.assertEqual(response.status_code, 200, response.text)
        store = client.app.state.dataset_imports.store
        with store.artifacts.open(store.get_version_ref(**ids)) as stream:
            stored = ArtifactRef.from_bytes(stream.read())
        self.assertEqual(response.json(), {**ids, "manifest": stored.model_dump()})

    def test_shared_fixture_preview_and_restart_reopen_the_exact_commit(self):
        with TestClient(self.make_app()) as client:
            route = self.start(client)
            ready = self.wait_for_validation(client, route)
            self.assertEqual(ready["state"], "ready")
            self.assertEqual(ready["source"]["format"], "messages_jsonl")
            self.assertEqual(ready["source"]["artifact"], FIXTURE["ready"]["source"]["artifact"])
            self.assertEqual(ready["validation"], FIXTURE["ready"]["validation"])
            preview = client.get(f"{route}/rows", params={"limit": 2}).json()
            self.assertEqual(preview["next_offset"], 2)
            accepted = [entry["row"] for entry in preview["rows"]]
            for entry, expected in zip(accepted, FIXTURE["versionRows"]["rows"], strict=True):
                self.assertEqual(entry["messages"], expected["messages"])
                self.assertEqual(entry["tools"], expected["tools"])
                self.assertEqual(entry["source"]["line_number"], expected["source"]["line_number"])
            report_rows = client.get(f"{route}/rows", params={"offset": 2}).json()
            self.assertEqual(report_rows["next_offset"], None)
            for entry, expected in zip(report_rows["rows"], FIXTURE["rejectedPage"]["rows"], strict=True):
                self.assertEqual(entry["row"]["issues"], expected["row"]["issues"])
                self.assertEqual(entry["row"]["raw_text"], expected["row"]["raw_text"])
            filtered = client.get(f"{route}/rows", params={"status": "rejected", "offset": 1, "limit": 1}).json()
            self.assertEqual(filtered["rows"][0]["row"]["source"]["line_number"], 4)
            self.assertEqual(filtered["next_offset"], 2)
            exported = client.get(f"{route}/rejections")
            self.assertEqual(exported.headers["content-type"], "application/x-ndjson")
            self.assertEqual([json.loads(line) for line in exported.content.splitlines()], [r["row"] for r in report_rows["rows"]])

            refused = self.publish(client, route, "refused", exclude=False)
            self.assertEqual(refused.status_code, 409)
            self.assertEqual(refused.json()["code"], "exclusion_confirmation_required")
            self.assertEqual(self.publish(client, route, "refused").json()["code"], "idempotency_conflict")
            response = self.publish(client, route)
            self.assertEqual(response.status_code, 201, response.text)
            published = response.json()
            version = f"{DATASETS}/{published['dataset_id']}/versions/{published['version_id']}"
            self.assertEqual(published["version_number"], 1)
            self.assertEqual(published["validation"], ready["validation"])
            self.assertEqual(published["rejection_report"], ArtifactRef.from_bytes(exported.content).model_dump())

        with TestClient(self.make_app(now=NOW + timedelta(days=2))) as restarted:
            self.assertEqual(restarted.get(route).status_code, 410)
            replay = self.publish(restarted, route)
            self.assertEqual(replay.status_code, 201)
            self.assertEqual(replay.json(), published)
            conflict = self.publish(restarted, route, name="Changed")
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual(conflict.json()["code"], "idempotency_conflict")
            recovered = self.publish(restarted, route, "fresh-key")
            self.assertEqual(recovered.status_code, 409)
            self.assertEqual(recovered.json()["code"], "import_already_published")
            for field in ("dataset_id", "version_id"):
                self.assertEqual(recovered.json()[field], published[field])
            self.assertEqual(restarted.get(version).json(), published)
            self.assert_stored_ref(restarted, published)
            self.assertEqual(restarted.get(f"{version}/rows").json()["rows"], accepted)
            second_page = restarted.get(f"{version}/rows", params={"offset": 1, "limit": 1}).json()
            self.assertEqual(second_page, {"rows": accepted[1:], "next_offset": None})
            self.assertEqual(restarted.get(f"{version}/rejections").content, exported.content)
            self.assertEqual(restarted.get(DATASETS).json(), {
                "datasets": [{"dataset_id": published["dataset_id"], "name": "Returns", "latest_version_id": published["version_id"]}],
                "next_offset": None,
            })

    def test_alpaca_preserves_source_and_maps_optional_input(self):
        app = self.make_app()
        with TestClient(app) as client:
            route = self.start(client, ALPACA.read_bytes(), filename=ALPACA.name, hint="alpaca_jsonl")
            ready = self.wait_for_validation(client, route)
            self.assertEqual(ready["validation"], {"total_rows": 3, "accepted_rows": 2, "rejected_rows": 1})
            rows = client.get(f"{route}/rows").json()["rows"]
            self.assertIn("\n\nProduct: desk lamp", rows[0]["row"]["messages"][0]["content"])
            self.assertEqual(rows[1]["row"]["messages"][0]["content"], "Write a short thank-you note for a store pickup.")
            self.assertEqual(rows[2]["row"]["issues"][0]["field_path"], ["output"])
            with app.state.dataset_imports.store.artifacts.open(ArtifactRef.model_validate(ready["source"]["artifact"])) as original:
                self.assertEqual(original.read(), ALPACA.read_bytes())

    def test_messages_validation_points_at_original_tool_fields_and_physical_lines(self):
        valid, with_tool, *_ = MIXED.read_bytes().splitlines()
        invalid = json.loads(with_tool)
        del invalid["messages"][1]["tool_calls"][0]["function"]["name"]
        payload = b"\xef\xbb\xbf" + valid + b"\r\n\r\n" + json.dumps(invalid).encode() + b"\r\n"
        app = self.make_app()
        with TestClient(app) as client:
            route = self.start(client, payload)
            ready = self.wait_for_validation(client, route)
            self.assertEqual(ready["validation"], {"total_rows": 2, "accepted_rows": 1, "rejected_rows": 1})
            rows = [entry["row"] for entry in client.get(f"{route}/rows").json()["rows"]]
            self.assertEqual([row["source"]["line_number"] for row in rows], [1, 3])
            self.assertEqual(rows[1]["issues"][0]["field_path"], ["messages", 1, "tool_calls", 0, "function", "name"])
            with app.state.dataset_imports.store.artifacts.open(ArtifactRef.model_validate(ready["source"]["artifact"])) as original:
                self.assertEqual(original.read(), payload)

    def test_validation_errors_zero_rows_and_no_report_are_actionable(self):
        with TestClient(self.make_app()) as client:
            cases = [
                (b"  \n\t\n", "empty_file"),
                (b"\xff\n", "file_unreadable"),
                (b'{"unexpected":true}\n', "unsupported_format"),
                (b'{"messages":[],"instruction":"hi","output":"hey"}\n', "ambiguous_format"),
                (b'{"messages":[]}\n{"instruction":"hi","output":"hey"}\n', "mixed_format"),
            ]
            for payload, code in cases:
                with self.subTest(code=code):
                    route = self.start(client, payload)
                    failed = self.wait_for_validation(client, route)
                    self.assertEqual(failed["state"], "failed")
                    self.assertEqual(failed["error"]["code"], code)
                    self.assertTrue(failed["error"]["message"])
                    self.assertEqual(client.get(f"{route}/rows").status_code, 409)

            ambiguous = self.start(client, cases[3][0], hint="alpaca_jsonl")
            self.assertEqual(self.wait_for_validation(client, ambiguous)["source"]["format"], "alpaca_jsonl")
            no_rows = self.start(client, b'{"messages":[{"role":"user","content":"Hi"}]}\n')
            self.assertEqual(self.wait_for_validation(client, no_rows)["validation"]["accepted_rows"], 0)
            response = self.publish(client, no_rows, "zero")
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["code"], "no_valid_rows")
            self.assertEqual(len(client.get(f"{no_rows}/rejections").content.splitlines()), 1)

            good = self.start(client, b'{"instruction":"Hi","output":"Hello"}\n')
            self.assertEqual(self.wait_for_validation(client, good)["validation"]["rejected_rows"], 0)
            self.assertEqual(client.get(f"{good}/rejections").content, b"")
            committed = self.publish(client, good, "good", exclude=False).json()
            version = f"{DATASETS}/{committed['dataset_id']}/versions/{committed['version_id']}"
            self.assertEqual(client.get(f"{version}/rejections").content, b"")
            self.assertEqual(client.get(f"{IMPORTS}/missing").json()["code"], "import_not_found")
            other_route = self.start(client, ALPACA.read_bytes(), filename=ALPACA.name)
            self.wait_for_validation(client, other_route)
            other = self.publish(client, other_route, "other").json()
            for dataset_id, version_id in (
                ("missing", "missing"), ("missing", committed["version_id"]),
                (committed["dataset_id"], "missing"), (committed["dataset_id"], other["version_id"]),
            ):
                for suffix in ("", "/ref"):
                    with self.subTest(dataset_id=dataset_id, version_id=version_id, suffix=suffix):
                        response = client.get(f"{DATASETS}/{dataset_id}/versions/{version_id}{suffix}")
                        self.assertEqual((response.status_code, response.json()["code"]), (404, "dataset_version_not_found"))

    def test_input_limit_and_unavailable_upload_storage(self):
        app = self.make_app()
        service = app.state.dataset_imports
        service.max_upload_bytes = 4
        with TestClient(app) as client:
            files = {"file": ("data.jsonl", b"12345")}
            response = client.post(IMPORTS, files=files)
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["code"], "payload_too_large")
            service.max_upload_bytes = 10
            with patch.object(service.store.artifacts, "put", side_effect=OSError("private storage diagnostic")):
                response = client.post(IMPORTS, files=files)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["code"], "save_failed")
            self.assertNotIn("private storage diagnostic", response.text)

    def test_receipt_write_failure_rolls_back_version_and_same_key_can_retry(self):
        app = self.make_app()
        store = app.state.dataset_imports.store
        with TestClient(app) as client:
            route = self.start(client)
            self.wait_for_validation(client, route)
            with store.connection() as db, db:
                db.execute("""
                    CREATE TRIGGER fail_receipt AFTER INSERT ON dataset_publish_receipts
                    BEGIN SELECT RAISE(FAIL, 'injected receipt failure'); END
                """)
            failed = self.publish(client, route)
            self.assertEqual(failed.status_code, 503, failed.text)
            self.assertEqual(failed.json(), FIXTURE["saveFailed"])
            self.assertEqual(client.get(DATASETS).json()["datasets"], [])
            self.assertEqual(client.get(route).json()["state"], "ready")
            self.assertEqual(self.publish(client, route, name="Changed").json()["code"], "idempotency_conflict")
            with store.connection() as db, db:
                self.assertEqual(db.execute("SELECT count(*) FROM dataset_publish_receipts").fetchone(), (0,))
                db.execute("DROP TRIGGER fail_receipt")
            saved = self.publish(client, route)
            self.assertEqual(saved.status_code, 201)
            self.assertEqual(self.publish(client, route).json(), saved.json())

    def test_concurrent_same_import_has_one_commit_for_same_or_fresh_keys(self):
        app = self.make_app()
        store = app.state.dataset_imports.store
        existing = store.publish
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            for index, keys in enumerate((("same", "same"), ("first", "different")), start=1):
                with self.subTest(keys=keys):
                    route = self.start(client)
                    self.wait_for_validation(client, route)
                    before_publish = threading.Barrier(2)

                    def contend(manifest, *, before_commit):
                        before_publish.wait(timeout=5)
                        return existing(manifest, before_commit=before_commit)

                    with patch.object(store, "publish", side_effect=contend):
                        futures = [executor.submit(self.publish, client, route, key) for key in keys]
                        first, second = [future.result(timeout=10) for future in futures]
                    if keys[0] == keys[1]:
                        self.assertEqual((first.status_code, second.status_code), (201, 201))
                        self.assertEqual(first.json(), second.json())
                    else:
                        self.assertCountEqual([first.status_code, second.status_code], [201, 409])
                        success, conflict = (first, second) if first.status_code == 201 else (second, first)
                        self.assertEqual(conflict.json()["code"], "import_already_published")
                        self.assertEqual(conflict.json()["version_id"], success.json()["version_id"])
                    listed = client.get(DATASETS, params={"limit": 1}).json()
                    next_offset = 1 if index == 2 else None
                    self.assertEqual(listed["next_offset"], next_offset)
                    self.assertEqual(len(client.get(DATASETS).json()["datasets"]), index)

    def test_restart_resumes_upload_without_a_browser_poll(self):
        app = self.make_app()
        service = app.state.dataset_imports
        with patch.object(service, "_complete_validation"), TestClient(app) as client:
            route = self.start(client)
            self.assertEqual(client.get(route).json()["state"], "validating")

        with TestClient(self.make_app()):
            pass
        with TestClient(self.make_app()) as restarted:
            self.assertEqual(restarted.get(route).json()["state"], "ready")

    def test_migration_adopts_existing_mf005a_version_index(self):
        app = self.make_app()
        with TestClient(app) as client:
            route = self.start(client)
            self.wait_for_validation(client, route)
            manifest = self.publish(client, route).json()
        store = app.state.dataset_imports.store
        with store.connection() as db, db:
            db.execute("DROP TABLE dataset_publish_receipts")
            db.execute("DROP TABLE dataset_publish_attempts")
            db.execute("DROP TABLE dataset_imports")
            db.execute("DROP TABLE dataset_remote_sources")
            db.execute("PRAGMA user_version = 0")

        with TestClient(self.make_app()) as upgraded:
            path = f"{DATASETS}/{manifest['dataset_id']}/versions/{manifest['version_id']}"
            self.assertEqual(upgraded.get(path).json(), manifest)
            self.assert_stored_ref(upgraded, manifest)
            with upgraded.app.state.dataset_imports.store.connection() as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (3,))
                self.assertEqual(db.execute("SELECT count(*) FROM dataset_imports").fetchone(), (0,))
