import io
import json
import sqlite3
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from modelforge.artifact_store import ArtifactIntegrityError, ArtifactStore
from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest, DatasetShard
from modelforge.dataset_store import DatasetStore, DatasetVersionConflict, InvalidDatasetArtifact


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "contracts" / "fixtures"


def shard_bytes(rows):
    return "".join(
        ConversationRow.model_validate_json(json.dumps(row)).model_dump_json() + "\n"
        for row in rows
    ).encode("utf-8")


class ArtifactStoreTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = ArtifactStore(Path(directory))

    def test_stage_verify_and_store_exact_bytes(self):
        payload = b"\xff\r\n No normalization \n"
        expected = ArtifactRef.from_bytes(payload)
        for bad in (
            expected.model_copy(update={"sha256": "0" * 64}),
            expected.model_copy(update={"size_bytes": expected.size_bytes + 1}),
        ):
            with self.assertRaises(ArtifactIntegrityError):
                self.store.put(io.BytesIO(payload), expected=bad)
        self.assertEqual(list(self.store.objects.iterdir()), [])
        self.assertEqual(list(self.store.staging.iterdir()), [])

        self.assertEqual(self.store.put(io.BytesIO(payload), expected=expected), expected)
        self.assertEqual(self.store.put(io.BytesIO(payload)), expected)
        self.assertEqual(len(list(self.store.objects.iterdir())), 1)
        with self.store.open(expected) as stream:
            self.assertEqual(stream.read(), payload)

    def test_corrupt_existing_bytes_are_detected_and_never_replaced(self):
        ref = self.store.put(io.BytesIO(b"original"))
        path = self.store.objects / ref.sha256
        path.write_bytes(b"modified")
        with self.assertRaises(ArtifactIntegrityError):
            self.store.open(ref)
        with self.assertRaises(ArtifactIntegrityError):
            self.store.put(io.BytesIO(b"original"), expected=ref)
        self.assertEqual(path.read_bytes(), b"modified")


class DatasetStoreTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.store = DatasetStore(self.root)
        data = json.loads((FIXTURES / "dataset-import.json").read_bytes())
        self.manifest = DatasetManifest.model_validate_json(json.dumps(data["publishedVersion"]))
        self.rows = data["versionRows"]["rows"]
        self.source = (ROOT / "docs/tasks/fixtures" / self.manifest.sources[0].filename).read_bytes()
        self.shard = shard_bytes(self.rows)
        self.report = (FIXTURES / "rejected-rows.jsonl").read_bytes()
        for payload, ref in (
            (self.source, self.manifest.sources[0].artifact),
            (self.shard, self.manifest.shards[0].artifact),
            (self.report, self.manifest.rejection_report),
        ):
            self.store.artifacts.put(io.BytesIO(payload), expected=ref)

    def next_version(self, version_id="returns-v2", **changes):
        return self.manifest.model_copy(update={
            "version_id": version_id,
            "version_number": 2,
            "parent_version_id": self.manifest.version_id,
            **changes,
        })

    def assert_original_head(self, ref):
        reopened = DatasetStore(self.root)
        self.assertEqual(reopened.get_latest_ref(self.manifest.dataset_id), ref)
        self.assertEqual(reopened.read_manifest(ref), self.manifest)
        self.assertIsNone(reopened.get_version_ref(self.manifest.dataset_id, "returns-v2"))

    def test_pinned_manifest_and_blobs_remain_exact_after_edit_and_reopen(self):
        original_ref = self.store.publish(self.manifest)
        edited = self.rows[0]
        edited["messages"][0]["content"] = "Can I return a different item?"
        edited_bytes = shard_bytes(self.rows)
        edited_ref = self.store.artifacts.put(io.BytesIO(edited_bytes))
        newer = self.next_version("returns-v2", name="Revised returns", shards=(
            DatasetShard(artifact=edited_ref, row_count=2),
        ))
        new_ref = self.store.publish(newer)

        reopened = DatasetStore(self.root)
        self.assertEqual(reopened.get_latest_ref(self.manifest.dataset_id), new_ref)
        self.assertEqual(reopened.read_manifest(new_ref), newer)
        pinned = reopened.get_version_ref(self.manifest.dataset_id, self.manifest.version_id)
        self.assertEqual(pinned, original_ref)
        self.assertEqual(reopened.read_manifest(pinned), self.manifest)
        for ref, expected in (
            (pinned, self.manifest.model_dump_json().encode("utf-8")),
            (self.manifest.shards[0].artifact, self.shard),
            (self.manifest.sources[0].artifact, self.source),
            (self.manifest.rejection_report, self.report),
            (edited_ref, edited_bytes),
        ):
            with self.subTest(ref=ref.sha256), reopened.artifacts.open(ref) as payload:
                self.assertEqual(payload.read(), expected)
        self.assertNotEqual(edited_ref, self.manifest.shards[0].artifact)

    def test_install_failure_preserves_previous_commit(self):
        original = self.store.publish(self.manifest)
        with patch("modelforge.artifact_store.os.link", side_effect=OSError("injected file install failure")):
            with self.assertRaisesRegex(OSError, "injected file install failure"):
                self.store.publish(self.next_version())
        self.assert_original_head(original)
        self.assertEqual(list(self.store.artifacts.staging.iterdir()), [])

    def test_failure_after_sql_insert_rolls_back_and_allows_retry(self):
        original = self.store.publish(self.manifest)
        with closing(sqlite3.connect(self.store.database_path)) as db, db:
            db.execute("""
                CREATE TRIGGER fail_publication AFTER INSERT ON dataset_versions
                WHEN NEW.version_id = 'returns-v2'
                BEGIN
                    SELECT RAISE(FAIL, 'injected index failure');
                END
            """)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected index failure"):
            self.store.publish(self.next_version())
        self.assert_original_head(original)

        with closing(sqlite3.connect(self.store.database_path)) as db, db:
            db.execute("DROP TRIGGER fail_publication")
        retried = self.store.publish(self.next_version())
        self.assertEqual(self.store.get_latest_ref(self.manifest.dataset_id), retried)

    def test_process_exit_after_insert_keeps_uncommitted_version_invisible(self):
        original = self.store.publish(self.manifest)
        child = textwrap.dedent("""
            import os
            import sqlite3
            import sys
            from pathlib import Path
            from unittest.mock import patch

            from modelforge.dataset_contracts import DatasetManifest
            from modelforge.dataset_store import DatasetStore

            class InterruptAfterInsert(sqlite3.Connection):
                def execute(self, sql, parameters=()):
                    result = super().execute(sql, parameters)
                    if sql.lstrip().startswith("INSERT INTO dataset_versions"):
                        os._exit(23)
                    return result

            connect = sqlite3.connect
            store = DatasetStore(Path(sys.argv[1]))
            manifest = DatasetManifest.model_validate_json(sys.stdin.buffer.read())
            with patch(
                "modelforge.dataset_store.sqlite3.connect",
                side_effect=lambda path, **kwargs: connect(path, factory=InterruptAfterInsert, **kwargs),
            ):
                store.publish(manifest)
        """)
        version = self.next_version()
        result = subprocess.run(
            [sys.executable, "-c", child, str(self.root)],
            input=version.model_dump_json().encode("utf-8"),
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 23, result.stderr.decode("utf-8"))
        self.assert_original_head(original)
        self.assertEqual(self.store.read_manifest(self.store.publish(version)), version)

    def test_parent_must_be_the_current_version_of_the_same_dataset(self):
        original = self.store.publish(self.manifest)
        cases = (
            (self.next_version(dataset_id="foreign"), "stale_parent"),
            (self.next_version(version_number=3), "invalid_version_number"),
            (self.manifest.model_copy(update={"name": "Changed without a new ID"}), "version_exists"),
        )
        for manifest, code in cases:
            with self.subTest(code=code), self.assertRaises(DatasetVersionConflict) as raised:
                self.store.publish(manifest)
            self.assertEqual(raised.exception.code, code)
        self.assert_original_head(original)

        latest = self.store.publish(self.next_version())
        with self.assertRaises(DatasetVersionConflict) as raised:
            self.store.publish(self.next_version("stale-branch"))
        self.assertEqual(raised.exception.code, "stale_parent")
        self.assertEqual(self.store.get_latest_ref(self.manifest.dataset_id), latest)
        self.assertIsNone(self.store.get_version_ref(self.manifest.dataset_id, "stale-branch"))

    def test_concurrent_publications_from_one_parent_have_one_winner(self):
        self.store.publish(self.manifest)
        stores = [DatasetStore(self.root), DatasetStore(self.root)]
        competing = [self.next_version("left"), self.next_version("right")]
        ready = Barrier(len(stores))

        def publish(store, manifest):
            ready.wait(timeout=5)
            try:
                return store.publish(manifest)
            except DatasetVersionConflict as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(publish, store, manifest) for store, manifest in zip(stores, competing)]
            results = [future.result() for future in futures]
        self.assertEqual(results.count("stale_parent"), 1)
        winner = next(result for result in results if isinstance(result, ArtifactRef))
        self.assertEqual(self.store.get_latest_ref(self.manifest.dataset_id), winner)
        refs = [self.store.get_version_ref(m.dataset_id, m.version_id) for m in competing]
        self.assertCountEqual(refs, [winner, None])

    def test_publication_rejects_missing_or_corrupt_referenced_bytes(self):
        original = self.store.publish(self.manifest)
        missing = ArtifactRef.from_bytes(b"never staged")
        for update in (
            {"sources": (self.manifest.sources[0].model_copy(update={"artifact": missing}),)},
            {"shards": (DatasetShard(artifact=missing, row_count=2),)},
            {"rejection_report": missing},
        ):
            with self.subTest(update=list(update)), self.assertRaises(FileNotFoundError):
                self.store.publish(self.next_version(**update))
        report_path = self.store.artifacts.objects / self.manifest.rejection_report.sha256
        report_path.write_bytes(b"0" * len(self.report))
        with self.assertRaises(ArtifactIntegrityError):
            self.store.publish(self.next_version())
        self.assert_original_head(original)

    def test_counts_and_source_ids_across_both_jsonl_artifacts_are_checked(self):
        altered_rows = self.rows
        altered_rows[0]["source"]["source_id"] = "undeclared"
        one_rejection = self.report.splitlines(keepends=True)[0]
        invalid_source_report = self.report.replace(b'"source-1"', b'"undeclared"', 1)
        for payload, field, message in (
            (shard_bytes(altered_rows), "shards", "unknown source"),
            (self.shard * 2, "shards", "row count"),
            (b"{bad json}\n", "shards", "invalid row"),
            (one_rejection, "rejection_report", "row count"),
            (invalid_source_report, "rejection_report", "unknown source"),
        ):
            with self.subTest(field=field, message=message), self.assertRaisesRegex(InvalidDatasetArtifact, message):
                ref = self.store.artifacts.put(io.BytesIO(payload))
                value = (DatasetShard(artifact=ref, row_count=2),) if field == "shards" else ref
                self.store.publish(self.manifest.model_copy(update={field: value}))
        self.assertIsNone(self.store.get_latest_ref(self.manifest.dataset_id))

    def test_startup_can_discard_an_abandoned_stage_without_touching_committed_bytes(self):
        original = self.store.publish(self.manifest)
        partial = self.store.artifacts.staging / "artifact-abandoned"
        partial.mkdir()
        (partial / "payload").write_bytes(b"incomplete payload")

        restarted = DatasetStore(self.root)
        restarted.artifacts.discard_abandoned_staging()
        self.assertEqual(list(restarted.artifacts.staging.iterdir()), [])
        self.assert_original_head(original)
        with restarted.artifacts.open(self.manifest.sources[0].artifact) as stream:
            self.assertEqual(stream.read(), self.source)
