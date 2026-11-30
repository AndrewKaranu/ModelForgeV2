import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import AsyncMock

from local_client import TestClient
from pydantic import TypeAdapter

from modelforge.api import create_app
from modelforge.dataset_contracts import ArtifactRef, DatasetManifest, RejectedRow
from modelforge.dataset_import_api import (
    DatasetImportAlreadyPublished,
    DatasetImportError,
    DatasetImportService,
    DatasetListPage,
    DatasetVersionRowsPage,
    ImportPending,
    ImportRowsPage,
    ImportStatus,
    PublishImportRequest,
)
from modelforge.training_contracts import DatasetVersionRef


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "contracts/fixtures/dataset-import.json").read_text(encoding="utf-8"))
REPORT = (ROOT / "contracts/fixtures/rejected-rows.jsonl").read_bytes()
SOURCE = ROOT / "docs/tasks/fixtures/mf-001b-mixed-conversations.jsonl"
IMPORT = "/api/datasets/imports/import-1"
VERSION = "/api/datasets/returns/versions/returns-v1"


class DatasetImportApiTests(TestCase):
    def setUp(self):
        self.service = AsyncMock(spec=DatasetImportService)
        self.client = TestClient(create_app(dataset_imports=self.service))
        self.addCleanup(self.client.close)

    def test_upload_and_poll_keep_file_errors_separate_from_row_errors(self):
        async def accept_upload(file, format_hint):
            self.assertEqual(file.filename, SOURCE.name)
            self.assertEqual(await file.read(), SOURCE.read_bytes())
            self.assertEqual(format_hint, "messages_jsonl")
            return ImportPending.model_validate(FIXTURE["validating"])

        self.service.start_import.side_effect = accept_upload
        response = self.client.post(
            "/api/datasets/imports",
            files={"file": (SOURCE.name, SOURCE.read_bytes(), "application/x-ndjson")},
            data={"format_hint": "messages_jsonl"},
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), FIXTURE["validating"])

        status = TypeAdapter(ImportStatus)
        for example, import_id in (("validating", "import-1"), ("ready", "import-1"), ("failed", "import-2")):
            with self.subTest(state=example):
                self.service.import_status.return_value = status.validate_json(json.dumps(FIXTURE[example]))
                response = self.client.get(f"/api/datasets/imports/{import_id}")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), FIXTURE[example])
                self.service.import_status.assert_awaited_with(import_id)

        response = self.client.post("/api/datasets/imports", json={"file": "user payload"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "invalid_request")
        self.assertNotIn("user payload", response.text)
        self.service.start_import.assert_awaited_once()

    def test_preview_and_report_preserve_valid_rows_and_rejected_line_numbers(self):
        for status in ("accepted", "rejected"):
            with self.subTest(status=status):
                example = FIXTURE[f"{status}Page"]
                self.service.import_rows.return_value = ImportRowsPage.model_validate_json(json.dumps(example))
                response = self.client.get(f"{IMPORT}/rows", params={"status": status, "offset": 2, "limit": 4})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), example)
                self.service.import_rows.assert_awaited_with("import-1", status, 2, 4)

        rejects = [entry["row"] for entry in FIXTURE["rejectedPage"]["rows"]]
        self.service.rejection_report.return_value = REPORT.splitlines(keepends=True)
        response = self.client.get(f"{IMPORT}/rejections")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/x-ndjson")
        self.assertIn("attachment;", response.headers["content-disposition"])
        self.assertEqual(response.content, REPORT)
        report_rows = [RejectedRow.model_validate_json(line) for line in response.content.splitlines()]
        self.assertEqual([row.model_dump(mode="json") for row in report_rows], rejects)

    def test_save_contract_requires_a_key_and_transmits_explicit_exclusion(self):
        publish = f"{IMPORT}/publish"
        payload = FIXTURE["publishRequest"]
        response = self.client.post(publish, json=payload)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "invalid_request")
        self.service.publish_import.assert_not_awaited()

        self.service.publish_import.side_effect = DatasetImportError(**FIXTURE["confirmExclusion"])
        response = self.client.post(publish, json={"name": "Returns"}, headers={"Idempotency-Key": "attempt-1"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), FIXTURE["confirmExclusion"])
        self.service.publish_import.assert_awaited_with("import-1", PublishImportRequest(name="Returns"), "attempt-1")

        self.service.publish_import.side_effect = DatasetImportError(**FIXTURE["saveFailed"])
        response = self.client.post(publish, json=payload, headers={"Idempotency-Key": "attempt-2"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), FIXTURE["saveFailed"])

        self.service.publish_import.side_effect = None
        self.service.publish_import.return_value = DatasetManifest.model_validate_json(json.dumps(FIXTURE["publishedVersion"]))
        response = self.client.post(publish, json=payload, headers={"Idempotency-Key": "attempt-2"})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), FIXTURE["publishedVersion"])
        self.service.publish_import.assert_awaited_with("import-1", PublishImportRequest(**payload), "attempt-2")

    def test_publish_conflict_schema_describes_only_conflict_codes(self):
        schema = self.client.get("/openapi.json").json()
        responses = schema["paths"]["/api/datasets/imports/{import_id}/publish"]["post"]["responses"]
        conflict = responses["409"]["content"]["application/json"]["schema"]
        self.assertEqual(conflict["discriminator"]["mapping"], {
            "import_not_ready": "#/components/schemas/ImportConflictError",
            "exclusion_confirmation_required": "#/components/schemas/ImportConflictError",
            "idempotency_conflict": "#/components/schemas/ImportConflictError",
            "import_already_published": "#/components/schemas/PublishedImportError",
        })

    def test_publish_conflicts_distinguish_changed_inputs_from_a_recoverable_version(self):
        payload = FIXTURE["publishRequest"]
        manifest = DatasetManifest.model_validate_json(json.dumps(FIXTURE["publishedVersion"]))
        self.service.dataset_version.return_value = manifest
        publish = f"{IMPORT}/publish"

        self.service.publish_import.side_effect = DatasetImportError(**FIXTURE["idempotencyConflict"])
        response = self.client.post(publish, json=payload, headers={"Idempotency-Key": "previous-key"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), FIXTURE["idempotencyConflict"])

        self.service.publish_import.side_effect = DatasetImportAlreadyPublished(manifest.dataset_id, manifest.version_id)
        response = self.client.post(publish, json=payload, headers={"Idempotency-Key": "fresh-key"})
        self.assertEqual(response.status_code, 409)
        recovery = response.json()
        self.assertEqual(recovery, FIXTURE["alreadyPublished"])
        self.service.publish_import.assert_awaited_with("import-1", PublishImportRequest(**payload), "fresh-key")

        response = self.client.get(f"/api/datasets/{recovery['dataset_id']}/versions/{recovery['version_id']}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), FIXTURE["publishedVersion"])
        self.service.import_status.assert_not_awaited()

    def test_reopen_uses_exact_version_and_has_no_upload_dependency(self):
        manifest = DatasetManifest.model_validate_json(json.dumps(FIXTURE["publishedVersion"]))
        self.service.list_datasets.return_value = DatasetListPage.model_validate_json(json.dumps(FIXTURE["datasets"]))
        self.service.dataset_version.return_value = manifest
        self.service.dataset_version_rows.return_value = DatasetVersionRowsPage.model_validate_json(
            json.dumps(FIXTURE["versionRows"])
        )
        for url, example in (("/api/datasets", "datasets"), (VERSION, "publishedVersion"), (f"{VERSION}/rows", "versionRows")):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), FIXTURE[example])
        self.service.dataset_version.assert_awaited_once_with("returns", "returns-v1")
        self.service.dataset_version_rows.assert_awaited_once_with("returns", "returns-v1", 0, 50)
        self.service.dataset_version_rejections.return_value = REPORT.splitlines(keepends=True)
        response = self.client.get(f"{VERSION}/rejections")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/x-ndjson")
        self.assertEqual(response.content, REPORT)
        self.assertEqual(manifest.rejection_report, ArtifactRef.from_bytes(response.content))
        self.service.dataset_version_rejections.assert_awaited_once_with("returns", "returns-v1")
        self.service.rejection_report.assert_not_awaited()
        self.service.import_status.assert_not_awaited()
        self.assertEqual(manifest.sources[0].artifact, ArtifactRef.from_bytes(SOURCE.read_bytes()))

    def test_version_reference_matches_the_run_contract(self):
        ref = DatasetVersionRef.model_validate_json(json.dumps(FIXTURE["publishedVersionRef"]))
        manifest = DatasetManifest.model_validate_json(json.dumps(FIXTURE["publishedVersion"]))
        self.assertEqual(ref.manifest, ArtifactRef.from_bytes(manifest.model_dump_json().encode("utf-8")))

        self.service.dataset_version_ref.return_value = ref
        response = self.client.get(f"{VERSION}/ref")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), FIXTURE["publishedVersionRef"])
        self.service.dataset_version_ref.assert_awaited_once_with("returns", "returns-v1")
        self.service.dataset_version.assert_not_awaited()

        runs = json.loads((ROOT / "contracts/runs.openapi.json").read_text(encoding="utf-8"))
        schemas = self.client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("ArtifactRef", "DatasetVersionRef"):
            self.assertEqual(schemas[name], runs["components"]["schemas"][name])

    def test_dataset_routes_require_an_injected_service(self):
        with TestClient(create_app()) as default_client:
            self.assertEqual(default_client.get("/api/datasets").status_code, 404)
            self.assertNotIn("/api/datasets", default_client.get("/openapi.json").json()["paths"])
