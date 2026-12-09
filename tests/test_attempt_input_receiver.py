"""Exercise receive state with synthetic streams and private local scratch."""

import io
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modelforge import attempt_input_receiver as receiving
from modelforge.artifact_store import ArtifactIntegrityError
from modelforge.attempt_host import SpecChangedError
from modelforge.attempt_preparation import prepare_attempt
from modelforge.dataset_contracts import ArtifactRef
from modelforge.training_contracts import (
    ArtifactFile, DatasetVersionRef, ModelRecipe, SftRequest, resolve_sft_request,
)
from modelforge.worker_protocol import SPEC, START_CHECKPOINT, AttemptSpec, UnsafeFileError

RECIPE = Path(__file__).resolve().parents[1] / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json"
TRAIN = "inputs/train/0.jsonl"
VALIDATION = "inputs/validation/0.jsonl"
PAYLOADS = {TRAIN: b"train fixture\n", VALIDATION: b""}
MIB = 1024**2


class InterruptedInput(io.BytesIO):
    def read(self, size=-1):
        if self.tell():
            raise OSError("stream interrupted")
        return super().read(min(size, 2))


class AttemptInputReceiverTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.attempts = self.root / "attempts"
        self.final = self.attempts / "attempt-1"
        self.draft = self.attempts / ".attempt-1.receive"
        recipe = ModelRecipe.model_validate_json(RECIPE.read_bytes())
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="dataset", version_id="train",
                                            manifest=ArtifactRef.from_bytes(b"train manifest")),
            validation_dataset=DatasetVersionRef(dataset_id="dataset", version_id="validation",
                                                 manifest=ArtifactRef.from_bytes(b"validation manifest")),
        )
        self.spec = AttemptSpec(
            schema_version=1, run_id="run-1", attempt_id="attempt-1", fence="fence-1",
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path=TRAIN, artifact=ArtifactRef.from_bytes(PAYLOADS[TRAIN])),),
            validation=(ArtifactFile(path=VALIDATION, artifact=ArtifactRef.from_bytes(PAYLOADS[VALIDATION])),),
        )
        self.spec_sha256 = ArtifactRef.from_bytes(self.spec.encode()).sha256
        self.receiver = self.new_receiver()

    def new_receiver(self, *, attempt_id="attempt-1", fence="fence-1", spec_sha256=None):
        return receiving.AttemptInputReceiver(
            self.root, attempt_id=attempt_id, fence=fence,
            spec_sha256=self.spec_sha256 if spec_sha256 is None else spec_sha256)

    def receiver_for(self, spec_json, **kwargs):
        return self.new_receiver(spec_sha256=ArtifactRef.from_bytes(spec_json).sha256, **kwargs)

    def put_spec(self, payload=None, *, source=None, ref=None):
        payload = self.spec.encode() if payload is None else payload
        source = io.BytesIO(payload) if source is None else source
        ref = ArtifactRef.from_bytes(payload) if ref is None else ref
        self.receiver.put_spec(source, size_bytes=ref.size_bytes, sha256=ref.sha256)

    def put_input(self, name, source=None, ref=None):
        source = io.BytesIO(PAYLOADS[name]) if source is None else source
        ref = ArtifactRef.from_bytes(PAYLOADS[name]) if ref is None else ref
        self.receiver.put_input(name, source, size_bytes=ref.size_bytes, sha256=ref.sha256)

    def fill_draft(self):
        self.put_spec()
        for name in PAYLOADS:
            self.put_input(name)

    def snapshot(self, directory):
        return {
            path.relative_to(directory): (path.stat().st_ino, path.stat().st_mtime_ns)
            for path in [directory, *directory.rglob("*")]
        }

    def test_publishes_exact_spec_and_declared_dataset_and_checkpoint_files(self):
        spec = self.spec.model_dump(mode="json")
        checkpoint = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"synthetic weights"}
        spec["start_checkpoint"] = {
            "schema_version": 1, "checkpoint_id": "checkpoint-1", "run_id": self.spec.run_id,
            "attempt_id": "previous-attempt", "global_step": 1, "epoch": 0.5,
            "created_at": "2026-01-01T00:00:00Z", "kind": "weights_only",
            "config_sha256": self.spec.config.config_sha256, "train_dataset": spec["config"]["train_dataset"],
            "runtime": {"runtime_id": "fixture", "packages": {"fixture": "1"}},
            "files": [{"path": name, "artifact": ArtifactRef.from_bytes(payload).model_dump()}
                      for name, payload in checkpoint.items()],
        }
        spec_json = json.dumps(spec, indent=2).encode() + b"\n"
        payloads = PAYLOADS | {f"{START_CHECKPOINT}/{name}": data for name, data in checkpoint.items()}
        self.receiver = self.receiver_for(spec_json)
        self.put_spec(spec_json)
        for name, payload in payloads.items():
            source = io.BytesIO(payload)
            self.put_input(name, source, ArtifactRef.from_bytes(payload))
            self.assertFalse(source.closed)
            self.assertFalse(self.final.exists())
        self.receiver.publish()

        self.assertFalse(self.draft.exists())
        self.assertEqual((self.final / SPEC).read_bytes(), spec_json)
        self.assertEqual({p.relative_to(self.final).as_posix() for p in self.final.rglob("*") if p.is_file()},
                         {SPEC, *payloads})
        for name, payload in payloads.items():
            self.assertEqual((self.final / name).read_bytes(), payload)
        for entry in [self.final, *self.final.rglob("*")]:
            self.assertEqual(stat.S_IMODE(entry.stat().st_mode), 0o700 if entry.is_dir() else 0o600)
        before = self.snapshot(self.final)
        self.assertEqual(prepare_attempt(self.root, spec_json, input_version=1,
                                         inputs={name: io.BytesIO(data) for name, data in payloads.items()}),
                         self.final)
        self.assertEqual(self.snapshot(self.final), before)

    def test_replay_is_idempotent_in_draft_and_published_state(self):
        self.fill_draft()
        before = self.snapshot(self.draft)
        self.receiver = self.new_receiver()
        self.fill_draft()
        self.assertEqual(self.snapshot(self.draft), before)
        self.receiver.publish()
        before = self.snapshot(self.final)
        self.receiver = self.new_receiver()
        self.fill_draft()
        self.receiver.publish()
        self.assertEqual(self.snapshot(self.final), before)
        self.assertFalse(self.draft.exists())

    def test_rejects_oversized_declarations_before_creating_scratch_entries(self):
        def spec_bytes(sizes):
            train = tuple(
                ArtifactFile(path=f"inputs/train/{i}", artifact=ArtifactRef(size_bytes=size, sha256="0" * 64))
                for i, size in enumerate(sizes)
            )
            return self.spec.model_copy(update={"train": train}).encode()

        for sizes in ([0] * 16, [16 * MIB + 1], [16 * MIB] * 4 + [1]):
            with self.subTest(sizes=sizes):
                spec = spec_bytes(sizes)
                self.receiver = self.receiver_for(spec)
                with self.assertRaisesRegex(ValueError, "receive limits"):
                    self.put_spec(spec)
                self.assertEqual(list(self.root.iterdir()), [])
        source = io.BytesIO(b"")
        self.receiver = self.new_receiver(spec_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "size limit"):
            self.put_spec(source=source, ref=ArtifactRef(size_bytes=MIB + 1, sha256="0" * 64))
        self.assertEqual(source.tell(), 0)
        self.assertEqual(list(self.root.iterdir()), [])
        # Validation is a declared file too, even when its payload is empty.
        spec = spec_bytes([16 * MIB] * 4 + [0] * 11)
        self.receiver = self.receiver_for(spec)
        self.put_spec(spec)
        self.assertTrue(self.draft.is_dir())

    def test_rejects_invalid_spec_streams_layout_and_attempt_binding_before_staging(self):
        encoded = self.spec.encode()
        for payload in (encoded[:-1], encoded + b"\n", b"x" * len(encoded)):
            with self.subTest(payload=payload[:25]), self.assertRaises(ArtifactIntegrityError):
                self.put_spec(source=io.BytesIO(payload), ref=ArtifactRef.from_bytes(encoded))
        raw = self.spec.model_dump(mode="json")
        for mismatched in (raw | {"attempt_id": "attempt-2"}, raw | {"fence": "fence-2"}):
            payload = json.dumps(mismatched).encode()
            self.receiver = self.receiver_for(payload)
            with self.assertRaises(SpecChangedError):
                self.put_spec(payload)
        for invalid in (
            encoded[:-1] + b',"fence":"fence-1"}',
            json.dumps(raw | {"suite": raw["train"]}).encode(),
            json.dumps(raw | {"train": [raw["train"][0] | {"path": VALIDATION + "/child"}]}).encode(),
        ):
            self.receiver = self.receiver_for(invalid)
            with self.assertRaises(ValueError):
                self.put_spec(invalid)
        for token in ("../outside", "", "_/" + "x", "x" * 129):
            with self.assertRaises(ValueError):
                self.new_receiver(attempt_id=token)
            with self.assertRaises(ValueError):
                self.new_receiver(fence=token)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_requires_an_independent_spec_digest_and_rejects_invalid_ones(self):
        with self.assertRaises(TypeError):
            receiving.AttemptInputReceiver(self.root, attempt_id="attempt-1", fence="fence-1")
        for digest in ("", "A" * 64, "0" * 63, "0" * 65, "g" * 64, None, 1):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                receiving.AttemptInputReceiver(
                    self.root, attempt_id="attempt-1", fence="fence-1", spec_sha256=digest)

        changed = b" " + self.spec.encode()
        source = io.BytesIO(changed)
        with self.assertRaises(SpecChangedError):
            self.receiver.put_spec(source, size_bytes=len(changed),
                                   sha256=ArtifactRef.from_bytes(changed).sha256)
        self.assertEqual(source.tell(), 0)
        self.assertFalse(self.draft.exists())

    def test_rejects_undeclared_or_mismatched_input_before_reading(self):
        self.put_spec()
        good = ArtifactRef.from_bytes(PAYLOADS[TRAIN])
        for name, ref in (
            ("../outside", good), (str(self.root / "outside"), good), (SPEC, good),
            (f"{START_CHECKPOINT}/adapter_config.json", good), ("inputs/train/extra", good),
            (TRAIN, ArtifactRef(size_bytes=good.size_bytes + 1, sha256=good.sha256)),
            (TRAIN, ArtifactRef(size_bytes=good.size_bytes, sha256="0" * 64)),
        ):
            with self.subTest(name=name, ref=ref):
                source = io.BytesIO(PAYLOADS[TRAIN])
                with self.assertRaises(ValueError):
                    self.put_input(name, source, ref)
                self.assertEqual(source.tell(), 0)
                self.assertFalse((self.draft / TRAIN).exists())

    def test_missing_spec_and_unsafe_parent_leave_payload_unread(self):
        source = io.BytesIO(PAYLOADS[TRAIN])
        with self.assertRaises(UnsafeFileError):
            self.put_input(TRAIN, source)
        with self.assertRaises(UnsafeFileError):
            self.receiver.publish()
        self.assertFalse(self.draft.exists())
        self.put_spec()
        parent = (self.draft / TRAIN).parent
        parent.rmdir()
        parent.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(UnsafeFileError):
            self.put_input(TRAIN, source)
        self.assertEqual(source.tell(), 0)
        self.assertFalse((self.root / Path(TRAIN).name).exists())
        self.assertFalse(self.final.exists())

    def test_incomplete_or_invalid_input_is_never_accepted_and_retries_from_zero(self):
        self.put_spec()
        self.put_input(VALIDATION)
        validation = (self.draft / VALIDATION).stat().st_ino
        payload = PAYLOADS[TRAIN]
        for source, error in (
            (io.BytesIO(payload[:-1]), ArtifactIntegrityError),
            (io.BytesIO(payload + b"x"), ArtifactIntegrityError),
            (io.BytesIO(b"x" * len(payload)), ArtifactIntegrityError),
            (InterruptedInput(payload), OSError),
        ):
            with self.subTest(source=source, error=error):
                with self.assertRaises(error):
                    self.put_input(TRAIN, source)
                with self.assertRaises(ArtifactIntegrityError):
                    self.receiver.publish()
                self.assertFalse((self.draft / TRAIN).exists())
                self.assertFalse((self.draft / ".incoming").exists())
                self.assertFalse(self.final.exists())
                self.assertEqual((self.draft / VALIDATION).stat().st_ino, validation)
        incoming = self.draft / ".incoming"
        incoming.touch(mode=0o600)
        incoming.write_bytes(payload[:2])
        self.receiver = self.new_receiver()
        self.put_input(TRAIN)
        self.receiver.publish()
        self.assertEqual((self.final / TRAIN).read_bytes(), payload)

    def test_changed_spec_fence_and_replayed_payload_refuse_without_rewriting(self):
        self.fill_draft()
        for folder in (self.draft, self.final):
            with self.subTest(folder=folder):
                before = self.snapshot(folder)
                changed = b" " + self.spec.encode()
                changed_receiver = self.receiver_for(changed)
                with self.assertRaises(SpecChangedError):
                    changed_receiver.put_spec(
                        io.BytesIO(changed), size_bytes=len(changed),
                        sha256=ArtifactRef.from_bytes(changed).sha256)
                with self.assertRaises(ArtifactIntegrityError):
                    self.put_input(TRAIN, io.BytesIO(b"x" * len(PAYLOADS[TRAIN])))
                wrong_fence = self.new_receiver(fence="other-fence")
                ref = self.spec.train[0].artifact
                source = io.BytesIO(PAYLOADS[TRAIN])
                with self.assertRaises(SpecChangedError):
                    wrong_fence.put_input(TRAIN, source, size_bytes=ref.size_bytes, sha256=ref.sha256)
                self.assertEqual(source.tell(), 0)
                with self.assertRaises(SpecChangedError):
                    wrong_fence.publish()
                self.assertEqual(self.snapshot(folder), before)
                self.receiver.publish()

    def test_valid_but_changed_stored_spec_is_refused_before_writing_or_publishing(self):
        changed = b"\n" + self.spec.encode()
        self.assertNotEqual(ArtifactRef.from_bytes(changed).sha256, self.spec_sha256)
        original = self.spec.encode()

        self.fill_draft()
        stored = self.draft / SPEC
        stored.write_bytes(changed)
        source = io.BytesIO(PAYLOADS[TRAIN])
        with self.assertRaises(SpecChangedError):
            self.put_input(TRAIN, source)
        self.assertEqual(source.tell(), 0)
        with self.assertRaises(SpecChangedError):
            self.receiver.publish()
        self.assertFalse(self.final.exists())
        self.assertEqual(stored.read_bytes(), changed)
        stored.write_bytes(original)
        self.receiver.publish()

        stored = self.final / SPEC
        stored.write_bytes(changed)
        source = io.BytesIO(PAYLOADS[TRAIN])
        with self.assertRaises(SpecChangedError):
            self.put_input(TRAIN, source)
        self.assertEqual(source.tell(), 0)
        with self.assertRaises(SpecChangedError):
            self.receiver.publish()
        self.assertEqual((self.final / TRAIN).read_bytes(), PAYLOADS[TRAIN])
        self.assertEqual(stored.read_bytes(), changed)

    def test_final_replay_syncs_attempts_parent_before_acknowledging(self):
        self.fill_draft()
        self.receiver.publish()
        self.receiver = self.new_receiver()
        with patch.object(receiving, "_sync_attempts", wraps=receiving._sync_attempts) as synced:
            self.put_input(TRAIN)
        synced.assert_called_once_with(self.attempts)
        self.assertEqual((self.final / TRAIN).read_bytes(), PAYLOADS[TRAIN])

    def test_publish_rejects_extra_paths_unsafe_entries_and_corrupt_contents(self):
        self.fill_draft()
        stored = self.draft / TRAIN
        for extra in (self.draft / "extra", stored.with_name("extra")):
            extra.touch(mode=0o600)
            with self.assertRaises(ArtifactIntegrityError):
                self.receiver.publish()
            extra.unlink()
        for bad in (b"x", b"x" * len(PAYLOADS[TRAIN])):
            stored.write_bytes(bad)
            with self.assertRaises(ArtifactIntegrityError):
                self.receiver.publish()
        stored.write_bytes(PAYLOADS[TRAIN])
        stored.chmod(0o644)
        with self.assertRaises(UnsafeFileError):
            self.receiver.publish()
        stored.chmod(0o600)
        link = self.root / "link"
        os.link(stored, link)
        with self.assertRaises(UnsafeFileError):
            self.receiver.publish()
        stored.unlink()
        stored.symlink_to(link)
        with self.assertRaises(UnsafeFileError):
            self.receiver.publish()
        self.assertFalse(self.final.exists())
        self.assertEqual(link.read_bytes(), PAYLOADS[TRAIN])

    def test_receive_leaves_existing_publication_draft_alone_and_recovers_around_rename(self):
        self.fill_draft()
        publication_draft = self.attempts / ".attempt-1.prepare"
        publication_draft.mkdir(mode=0o700)
        before = self.snapshot(self.draft)
        with patch.object(receiving, "_publish_draft", side_effect=OSError("before rename")):
            with self.assertRaisesRegex(OSError, "before rename"):
                self.receiver.publish()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.snapshot(self.draft), before)
        with patch.object(receiving, "_sync_attempts", side_effect=OSError("after rename")):
            with self.assertRaisesRegex(OSError, "after rename"):
                self.receiver.publish()
        self.assertFalse(self.draft.exists())
        self.assertEqual(self.snapshot(self.final), before)
        self.receiver = self.new_receiver()
        self.receiver.publish()
        self.assertEqual(self.snapshot(self.final), before)
        self.assertEqual(list(publication_draft.iterdir()), [])

    def test_never_repairs_damaged_published_inputs(self):
        self.fill_draft()
        self.receiver.publish()
        stored = self.final / TRAIN
        stored.unlink()
        with self.assertRaises(UnsafeFileError):
            self.put_input(TRAIN)
        with self.assertRaises(ArtifactIntegrityError):
            self.put_spec()
        with self.assertRaises(ArtifactIntegrityError):
            self.receiver.publish()
        self.assertFalse(stored.exists())
        self.assertFalse(self.draft.exists())

    def test_local_prepare_refuses_conflicting_bytes_after_receiver_accepts_spec(self):
        self.fill_draft()
        other_spec = b" " + self.spec.encode()
        before = self.snapshot(self.draft)
        with self.assertRaises(SpecChangedError):
            prepare_attempt(self.root, other_spec, input_version=1,
                            inputs={name: io.BytesIO(data) for name, data in PAYLOADS.items()})
        self.assertFalse(self.final.exists())
        self.assertEqual(self.snapshot(self.draft), before)

        self.assertEqual(
            prepare_attempt(self.root, self.spec.encode(), input_version=1,
                            inputs={name: io.BytesIO(data) for name, data in PAYLOADS.items()}),
            self.final)
        self.receiver.publish()
        self.assertEqual((self.final / SPEC).read_bytes(), self.spec.encode())
