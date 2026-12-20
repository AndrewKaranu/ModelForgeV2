"""CPU checks for the large-split path; no model, network or training hardware required."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fake_stage import load_stage
from test_chat_rendering import RECIPE, StandInTokenizer, assistant, make_row, user

from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import ArtifactFile


class StreamingRowsTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.stage = load_stage()
        self.path = self.folder / "train.jsonl"

    def source(self, count, width):
        checksum = sha256()
        with self.path.open("wb") as stream:
            for i in range(count):
                row = make_row(user(str(i)), assistant("ok"), row_id=f"row-{i}")
                line = row.model_dump_json().encode().ljust(width - 1) + b"\n"
                checksum.update(line)
                stream.write(line)
        return ArtifactFile(path=self.path.name, artifact=ArtifactRef(
            sha256=checksum.hexdigest(), size_bytes=self.path.stat().st_size))

    def test_source_replacement_does_not_change_rows_being_consumed(self):
        file = self.source(3, 512)
        rows = self.stage.read_rows(self.folder, [file])
        self.assertEqual(next(rows).row_id, "row-0")
        self.path.write_bytes(b"bad content")
        self.assertEqual([row.row_id for row in rows], ["row-1", "row-2"])
        with self.assertRaises(self.stage.StageError) as err:
            next(self.stage.read_rows(self.folder, [file]))
        self.assertEqual(err.exception.error.code, "dataset_checksum_mismatch")

    def test_disk_stage_map_and_discard_preflight_match_in_memory(self):
        file = self.source(385, 4096)
        settings = SimpleNamespace(max_seq_length=1000)
        spec = SimpleNamespace(train=[file], validation=[], config=SimpleNamespace(recipe=RECIPE, settings=settings))
        tokenizer = StandInTokenizer()
        expected, issues = self.stage.encode_datasets(self.folder, spec, tokenizer)
        self.assertFalse(issues)
        discard, issues = self.stage.encode_datasets(self.folder, spec, tokenizer, discard=True)
        self.assertEqual((discard["train"], issues), ((), ()))
        with ExitStack() as stack:
            actual, issues = self.stage.encode_datasets(self.folder, spec, tokenizer, stack=stack)
            self.assertFalse(issues)
            disk = actual["train"]
            self.assertIsInstance(disk, self.stage.DiskRows)
            view = self.stage.TrainerRows(disk)
            self.assertTrue(self.stage._same_rows(view, expected["train"]))
            self.assertEqual(view[-1], self.stage.trainer_features(expected["train"][-1]))
            self.assertEqual(view[5:8], [self.stage.trainer_features(row) for row in expected["train"][5:8]])
            self.assertEqual([disk[i].row_id for i in (300, 12, 380, 5)], ["row-300", "row-12", "row-380", "row-5"])
            with self.assertRaises(IndexError):
                view[len(view)]
        self.assertTrue(disk.data.closed and disk.index.closed)

    def test_large_branch_builds_trainer_without_from_list(self):
        from test_unsloth_worker import StageUnitTests
        case = StageUnitTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        fake = case.stage
        config = case.config
        from modelforge.unsloth_loading import load_base_model
        with ExitStack() as stack, patch("datasets.Dataset.from_list", side_effect=AssertionError("eager copy")):
            rows = fake.DiskRows(self.folder, stack)
            for index in range(7):
                rows.append(fake.EncodedRow(row_id=str(index), input_ids=(1, index), labels=(-100, index)))
            data = {"train": rows}
            model = load_base_model(config, case.snapshot, max_seq_length=config.settings.max_seq_length)
            trainer = fake.build_trainer(config, model, None, data, self.folder / "trainer", None)
            self.assertEqual(fake.changed_settings(config, trainer, data), [])
            self.assertEqual(trainer.train_dataset[3], {"input_ids": [1, 3], "attention_mask": [1, 1], "labels": [-100, 3]})
