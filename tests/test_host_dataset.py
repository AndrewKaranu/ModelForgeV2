import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modelforge.cli import main
from modelforge.dataset_store import DatasetStore
from modelforge.host_dataset import stage_file
from modelforge.local_dataset_import import LocalDatasetImportService


class HostDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = DatasetStore(self.tmp / "store")
        self.file = self.tmp / "examples.jsonl"
        self.file.write_bytes(b'{"problem":"Hello?","solution":"Hello."}\n')

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        rc = main(["dataset", "stage", str(self.file), "--data-dir", str(self.store.artifacts.root), *args],
                  stdout=out, stderr=err)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_creates_recoverable_review_and_preserves_original(self):
        rc, out, err = self.run_cli("--prompt", "problem", "--response", "solution")
        self.assertEqual(rc, 0, err)
        self.file.unlink()
        review_id = out.splitlines()[-1]

        async def restored():
            service = LocalDatasetImportService(self.store)
            await service.resume_pending()
            await service.finish_pending()
            status = await service.import_status(review_id)
            self.assertEqual(status.validation.accepted_rows, 1)
            self.assertEqual(status.source.mapping.response, "solution")
            self.assertEqual(status.source.filename, "examples.jsonl")
            rows = await service.import_rows(review_id, "all", 0, 10)
            self.assertEqual(rows.rows[0].row.messages[-1].content, "Hello.")
        asyncio.run(restored())

    def test_rejects_oversized_single_row_and_cleans_partial(self):
        with patch("modelforge.host_dataset.MAX_LINE_BYTES", 8):
            rc, _, err = self.run_cli()
        self.assertEqual(rc, 1)
        self.assertIn("per line", err)
        self.assertFalse((self.store.artifacts.root / "host-import/source.partial").exists())
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("select count(*) from dataset_imports").fetchone()[0], 0)
        self.assertEqual(list(self.store.artifacts.objects.iterdir()), [])

    def test_low_disk_and_concurrent_writer_do_not_register_review(self):
        with patch("modelforge.host_dataset._space", side_effect=ValueError("Not enough disk space")):
            self.assertEqual(self.run_cli()[0], 1)
        with patch("modelforge.host_dataset.try_lock", return_value=None):
            self.assertIn("Another host dataset", self.run_cli()[2])

    def test_interrupted_copy_and_abandoned_partial_are_safe(self):
        private = self.store.artifacts.root / "host-import"
        private.mkdir()
        (private / "source.partial").write_bytes(b"previous partial")
        with patch("modelforge.host_dataset._space", side_effect=[None, KeyboardInterrupt()]):
            with self.assertRaises(KeyboardInterrupt):
                stage_file(self.store, self.file, "auto", io.StringIO())
        self.assertFalse((private / "source.partial").exists())
        self.assertEqual(self.run_cli()[0], 0)

    def test_mapping_and_filesystem_boundaries(self):
        self.assertNotEqual(self.run_cli("--prompt", "same", "--response", "same")[0], 0)
        real = self.file.rename(self.tmp / "real.jsonl")
        self.file.symlink_to(real)
        self.assertNotEqual(self.run_cli()[0], 0)
