"""Local staging and replay, using only synthetic streams and private scratch."""

import io
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from modelforge import attempt_preparation as staging
from modelforge.artifact_store import ArtifactIntegrityError
from modelforge.attempt_host import SpecChangedError
from modelforge.attempt_input_receiver import AttemptInputReceiver
from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import (
    ArtifactFile, DatasetVersionRef, ModelRecipe, SftRequest, resolve_sft_request,
)
from modelforge.worker_protocol import SPEC, START_CHECKPOINT, AttemptSpec, UnsafeFileError

RECIPE = Path(__file__).resolve().parents[1] / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json"
TRAIN = "inputs/train/0.jsonl"
VALIDATION = "inputs/validation/0.jsonl"
PAYLOADS = {TRAIN: b"train rows\n", VALIDATION: b"validation rows\n"}


class PausedInput(io.BytesIO):
    def __init__(self, reading, resume):
        super().__init__(PAYLOADS[TRAIN])
        self.reading = reading
        self.resume = resume

    def read(self, size=-1):
        self.reading.set()
        if not self.resume.wait(3):
            raise TimeoutError("test did not resume the first copy")
        return super().read(size)


class AttemptPreparationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.attempts = self.root / "attempts"
        self.folder = self.attempts / "attempt-1"
        self.draft = self.attempts / ".attempt-1.prepare"
        recipe = ModelRecipe.model_validate_json(RECIPE.read_bytes())
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="dataset", version_id="train-v1",
                                            manifest=ArtifactRef.from_bytes(b"train manifest")),
            validation_dataset=DatasetVersionRef(dataset_id="dataset", version_id="validation-v1",
                                                 manifest=ArtifactRef.from_bytes(b"validation manifest")),
        )
        self.spec = AttemptSpec(
            schema_version=1, run_id="run-1", attempt_id="attempt-1", fence="fence-1",
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path=TRAIN, artifact=ArtifactRef.from_bytes(PAYLOADS[TRAIN])),),
            validation=(ArtifactFile(path=VALIDATION, artifact=ArtifactRef.from_bytes(PAYLOADS[VALIDATION])),),
        )

    def sources(self, overrides=None):
        return {name: io.BytesIO(payload) for name, payload in PAYLOADS.items()} | (overrides or {})

    def prepare(self, spec=None, *, inputs=None, version=1, root=None):
        return staging.prepare_attempt(
            self.root if root is None else root, self.spec.encode() if spec is None else spec,
            input_version=version, inputs=self.sources() if inputs is None else inputs,
        )

    def test_publishes_private_supervisor_layout_and_replays_without_rewriting(self):
        self.assertEqual(self.prepare(), self.folder)
        self.assertEqual((self.folder / SPEC).read_bytes(), self.spec.encode())
        for name, payload in PAYLOADS.items():
            self.assertEqual((self.folder / name).read_bytes(), payload)
        entries = [self.folder, *self.folder.rglob("*")]
        for entry in entries:
            self.assertEqual(stat.S_IMODE(entry.stat().st_mode), 0o700 if entry.is_dir() else 0o600)
        before = [(entry.stat().st_ino, entry.stat().st_mtime_ns) for entry in entries]
        self.assertEqual(self.prepare(), self.folder)
        self.assertEqual([(entry.stat().st_ino, entry.stat().st_mtime_ns) for entry in entries], before)
        self.assertFalse(self.draft.exists())

    def test_stages_checkpoint_files_at_their_final_named_paths(self):
        contents = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"fixture"}
        spec = self.spec.model_dump(mode="json")
        spec["start_checkpoint"] = {
            "schema_version": 1, "checkpoint_id": "checkpoint-1", "run_id": self.spec.run_id,
            "attempt_id": "previous-attempt", "global_step": 1, "epoch": 0.5,
            "created_at": "2026-01-01T00:00:00Z", "kind": "weights_only",
            "config_sha256": self.spec.config.config_sha256, "train_dataset": spec["config"]["train_dataset"],
            "runtime": {"runtime_id": "fixture", "packages": {"fixture": "1"}},
            "files": [{"path": name, "artifact": ArtifactRef.from_bytes(payload).model_dump()}
                      for name, payload in contents.items()],
        }
        sources = self.sources({f"{START_CHECKPOINT}/{name}": io.BytesIO(payload)
                                for name, payload in contents.items()})
        self.prepare(json.dumps(spec).encode(), inputs=sources)
        for name, payload in contents.items():
            self.assertEqual((self.folder / START_CHECKPOINT / name).read_bytes(), payload)

    def test_rejects_invalid_spec_versions_types_duplicates_and_names_before_staging(self):
        raw = self.spec.model_dump(mode="json")
        encoded = self.spec.encode()
        invalid = [encoded[:-1] + b',"attempt_id":"attempt-1"}',
                   encoded.replace(b'"artifact":{', b'"artifact":{"size_bytes":11,', 1),
                   b" " * staging._MAX_SPEC_BYTES + encoded]
        invalid.extend(json.dumps(raw | fields).encode() for fields in (
            {"schema_version": True}, {"schema_version": 2}, {"fence": "bad/fence"},
            {"attempt_id": "../other"}, {"attempt_id": "x" * 129}, {"extra": 1},
        ))
        for name in ("../outside", "spec.json", "inputs/checkpoint/data", "inputs/x\x00", VALIDATION + "/child"):
            invalid.append(json.dumps(raw | {"train": [raw["train"][0] | {"path": name}]}).encode())
        for spec in invalid:
            with self.subTest(spec=spec[:100]), self.assertRaises(ValueError):
                self.prepare(spec)
        for version in (2, True, "1", 1.0):
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.prepare(version=version)
        for sources in ({TRAIN: io.BytesIO()}, self.sources({"extra": io.BytesIO()})):
            with self.assertRaises(ValueError):
                self.prepare(inputs=sources)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_rejects_declared_size_and_count_limits_before_staging(self):
        for limit in ("_MAX_FILE_BYTES", "_MAX_TOTAL_BYTES", "_MAX_INPUTS"):
            with self.subTest(limit=limit), patch.object(staging, limit, 1), self.assertRaises(ValueError):
                self.prepare()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_rejects_truncated_overlong_and_same_size_changed_bytes_then_retries(self):
        payload = PAYLOADS[TRAIN]
        for bad in (payload[:-1], payload + b"extra", b"x" * len(payload)):
            with self.subTest(payload=bad):
                source = io.BytesIO(bad)
                with self.assertRaises(ArtifactIntegrityError):
                    self.prepare(inputs=self.sources({TRAIN: source}))
                self.assertLessEqual(source.tell(), len(payload) + 1)
                self.assertFalse(source.closed)
                self.assertFalse(self.folder.exists())
                self.assertFalse(self.draft.exists())
        self.assertEqual(self.prepare(), self.folder)

    def test_rejects_spec_and_byte_conflicts_without_replacing_the_published_attempt(self):
        self.prepare()
        variants = (b" " + self.spec.encode(), self.spec.model_copy(update={"fence": "new-fence"}).encode())
        for spec in variants:
            with self.assertRaises(SpecChangedError):
                self.prepare(spec)
        with self.assertRaises(ArtifactIntegrityError):
            self.prepare(inputs=self.sources({TRAIN: io.BytesIO(b"x" * len(PAYLOADS[TRAIN]))}))
        self.assertEqual((self.folder / SPEC).read_bytes(), self.spec.encode())
        self.assertEqual((self.folder / TRAIN).read_bytes(), PAYLOADS[TRAIN])

    def test_replay_detects_stored_damage_extra_paths_and_links(self):
        self.prepare()
        stored = self.folder / TRAIN
        stored.write_bytes(b"x" * len(PAYLOADS[TRAIN]))
        with self.assertRaises(ArtifactIntegrityError):
            self.prepare()
        self.assertEqual(stored.read_bytes(), b"x" * len(PAYLOADS[TRAIN]))
        stored.write_bytes(PAYLOADS[TRAIN])
        extra = stored.with_name("extra")
        extra.mkdir()
        with self.assertRaises(ArtifactIntegrityError):
            self.prepare()
        extra.rmdir()
        os.link(stored, self.root / "external-link")
        with self.assertRaises(UnsafeFileError):
            self.prepare()
        stored.unlink()
        stored.symlink_to(self.root / "external-link")
        with self.assertRaises(UnsafeFileError):
            self.prepare()

    def test_rejects_unsafe_scratch_and_preexisting_destination(self):
        link = self.root / "linked-root"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(UnsafeFileError):
            self.prepare(root=link)
        broad = self.root / "broad"
        broad.mkdir()
        broad.chmod(0o755)  # Exercise the same permissions regardless of the caller's umask.
        with self.assertRaises(UnsafeFileError):
            self.prepare(root=broad)
        self.attempts.symlink_to(broad, target_is_directory=True)
        with self.assertRaises(UnsafeFileError):
            self.prepare()
        self.assertEqual(list(broad.iterdir()), [])
        self.attempts.unlink()
        self.attempts.mkdir(mode=0o700)
        self.folder.mkdir(mode=0o700)
        with self.assertRaises(UnsafeFileError):
            self.prepare()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_recovers_from_draft_left_after_interruption_and_cleans_up_failed_write(self):
        self.attempts.mkdir(mode=0o700)
        self.draft.mkdir(mode=0o700)
        (self.draft / SPEC).write_bytes(b"incomplete")
        with patch.object(staging, "write_new", side_effect=OSError("injected write failure")):
            with self.assertRaisesRegex(OSError, "injected write failure"):
                self.prepare()
        self.assertFalse(self.folder.exists())
        self.assertFalse(self.draft.exists())
        self.assertEqual(self.prepare(), self.folder)

    def test_retry_after_publication_sync_failure_resyncs_without_replacing_files(self):
        sync_directory = staging.sync_directory

        def sync(path):
            if path == self.attempts:
                raise OSError("injected directory sync failure")
            sync_directory(path)

        with patch.object(staging, "sync_directory", side_effect=sync):
            with self.assertRaisesRegex(OSError, "injected directory sync failure"):
                self.prepare()
        before = (self.folder / SPEC).stat().st_ino
        with patch.object(staging, "sync_directory", wraps=sync_directory) as synced:
            self.assertEqual(self.prepare(), self.folder)
        self.assertEqual([call.args[0] for call in synced.call_args_list], [self.attempts, self.root])
        self.assertEqual((self.folder / SPEC).stat().st_ino, before)

    def test_concurrent_replay_and_conflict_wait_for_one_publication(self):
        reading, resume = Event(), Event()
        contention = Queue()
        flock = staging.fcntl.flock

        def observe_lock(fd, operation):
            if reading.is_set():
                try:
                    flock(fd, operation | staging.fcntl.LOCK_NB)
                except BlockingIOError:
                    contention.put(True)
                else:
                    contention.put(False)
                    return
            flock(fd, operation)

        with patch.object(staging.fcntl, "flock", side_effect=observe_lock), ThreadPoolExecutor(3) as pool:
            winner = pool.submit(self.prepare, inputs=self.sources({TRAIN: PausedInput(reading, resume)}))
            try:
                self.assertTrue(reading.wait(2))
                self.assertFalse(self.folder.exists())
                self.assertTrue(self.draft.is_dir())
                replay = pool.submit(self.prepare)
                conflict = pool.submit(self.prepare, b" " + self.spec.encode())
                self.assertTrue(contention.get(timeout=1))
                self.assertTrue(contention.get(timeout=1))
                self.assertFalse(replay.done() or conflict.done())
            finally:
                resume.set()
            self.assertEqual(winner.result(timeout=2), self.folder)
            self.assertEqual(replay.result(timeout=2), self.folder)
            with self.assertRaises(SpecChangedError):
                conflict.result(timeout=2)
        self.assertEqual((self.folder / SPEC).read_bytes(), self.spec.encode())
        self.assertFalse(self.draft.exists())

    def test_conflicting_receive_spec_is_refused_after_waiting_for_the_shared_lock(self):
        spec_json = self.spec.encode()
        ref = ArtifactRef.from_bytes(spec_json)
        receiver = AttemptInputReceiver(
            self.root, attempt_id="attempt-1", fence="fence-1", spec_sha256=ref.sha256)
        receiver.put_spec(io.BytesIO(spec_json), size_bytes=ref.size_bytes, sha256=ref.sha256)

        reading, resume = Event(), Event()
        contention = Queue()
        flock = staging.fcntl.flock

        def observe_lock(fd, operation):
            if reading.is_set():
                try:
                    flock(fd, operation | staging.fcntl.LOCK_NB)
                except BlockingIOError:
                    contention.put(True)
                else:
                    contention.put(False)
                    return
            flock(fd, operation)

        train = self.spec.train[0].artifact
        with patch.object(staging.fcntl, "flock", side_effect=observe_lock), ThreadPoolExecutor(2) as pool:
            holder = pool.submit(receiver.put_input, TRAIN, PausedInput(reading, resume),
                                 size_bytes=train.size_bytes, sha256=train.sha256)
            try:
                self.assertTrue(reading.wait(2))
                conflict = pool.submit(self.prepare, b" " + spec_json)
                self.assertTrue(contention.get(timeout=1))
                self.assertFalse(conflict.done())
            finally:
                resume.set()
            holder.result(timeout=2)
            with self.assertRaises(SpecChangedError):
                conflict.result(timeout=2)
        self.assertFalse(self.folder.exists())
        self.assertEqual((self.attempts / ".attempt-1.receive" / SPEC).read_bytes(), spec_json)

    def test_different_attempt_can_publish_while_first_copy_is_paused(self):
        reading, resume = Event(), Event()
        other = self.spec.model_copy(update={"attempt_id": "attempt-2", "fence": "fence-2"})
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.prepare, inputs=self.sources({TRAIN: PausedInput(reading, resume)}))
            try:
                self.assertTrue(reading.wait(2))
                second = pool.submit(self.prepare, other.encode())
                self.assertEqual(second.result(timeout=2), self.attempts / other.attempt_id)
                self.assertFalse(self.folder.exists())
            finally:
                resume.set()
            self.assertEqual(first.result(timeout=2), self.folder)
