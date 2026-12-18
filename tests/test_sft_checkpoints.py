"""Saving, deleting, and resuming from checkpoints, with real processes."""

import io
import json
import os
import shutil
import signal
import sqlite3
import stat
import subprocess
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from run_controls import cancel, confirmed, retry
from sft_controller import RECIPE
from test_sft_jobs import ControllerTestCase, TrainingTestCase

from modelforge.chat_rendering import RecipeRefusedError
from modelforge.checkpoint_store import checkpoint_id
from modelforge.dataset_contracts import ArtifactRef
from modelforge.job_ledger import JobError
from modelforge.local_attempt_host import LocalAttemptHost
from modelforge.training_contracts import CheckpointManifest, finalize_precision, resolve_sft_request
from modelforge.worker_protocol import AttemptSpec, UnsafeFileError

INVALID = ("interrupted", "checkpoint_invalid")
INCOMPATIBLE = ("interrupted", "checkpoint_incompatible")
DAMAGED = ("interrupted", "artifact_invalid")
CRASHED = ("interrupted", "runtime_error")
FILES = {
    "adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
    "trainer_state.json", "extra/nested/state.json",
}


class CheckpointTestCase(TrainingTestCase):
    @property
    def saved(self):
        """What's in the checkpoints folder, including unfinished copies."""
        root = self.root / "checkpoints"
        return sorted(path.name for path in root.iterdir()) if root.exists() else []

    def keep(self, count):
        sft = self.request.sft
        settings = sft.settings.model_copy(update={"keep_checkpoints": count})
        self.request = self.request.model_copy(update={"sft": sft.model_copy(update={"settings": settings})})

    def stored(self, checkpoint):
        return self.root / "checkpoints" / checkpoint.checkpoint_id

    def checkpoints(self, run, *, available=True):
        """The run's checkpoints, oldest first."""
        found = reversed(self.ledger.checkpoints(run.run_id, 0, 100).checkpoints)
        return [item for item in found if item.available or not available]

    def manifest(self, checkpoint):
        with self.store.artifacts.open(checkpoint.manifest) as stream:
            return CheckpointManifest.model_validate_json(stream.read())

    def steps(self, run, kind="metric"):
        """Each attempt's steps, in order."""
        found = {}
        for event in self.events(run):
            if event.payload.type == kind:
                step = event.payload.step if kind == "metric" else event.payload.global_step
                found.setdefault(event.attempt_id, []).append(step)
        return list(found.values())

    def starts(self, run):
        return [(event.payload.start_checkpoint_id, event.payload.start_step)
                for event in self.events(run) if event.payload.type == "attempt_pinned"]

    def execute(self, statement, *values):
        with closing(sqlite3.connect(self.ledger.database_path)) as db, db:
            db.execute(statement, values)

    def replace_with_link(self, folder):
        """Move a folder somewhere else and leave a link to it. Returns its new path."""
        moved = self.temporary / f"moved-{folder.parent.name}-{folder.name}"
        folder.rename(moved)
        folder.symlink_to(moved, target_is_directory=True)
        return moved

    def interrupted(self, key="run", **train):
        """A run whose worker was lost at step 5, after it saved checkpoints at steps 2 and 4."""
        self.plan(train={"steps": 6, "save_every": 2, "kill_at": 5, **train})
        run = self.finish(self.submit(key))
        self.assertEqual(self.outcome(run), CRASHED)
        return run

    def retry(self, run, **start):
        retry(self.ledger, run.run_id, run.attempt_id, **start)
        return self.finish(run)

    def resume_plan(self, **stages):
        self.plan(**{"train": {"steps": 6, "save_every": 2}, **stages})


class SavingTests(CheckpointTestCase):
    def test_each_checkpoint_is_saved_with_its_exact_files_and_values(self):
        self.plan(train={"steps": 4, "save_every": 2, "wait_at": 4})
        run = self.submit()
        self.drive(lambda: len(self.checkpoints(run)) == 2)
        # The worker's copies are removed while it's still training.
        self.assertEqual([path.name for path in (self.folder(run) / "outbox/checkpoints").iterdir() if path.is_dir()], [])
        self.release("continue")
        run = self.finish(run)
        self.assertEqual(self.outcome(run), ("succeeded", None), run.error)
        attempt = self.ledger.attempt(run.run_id, run.attempt_id)
        events = [event.payload for event in self.events(run) if event.payload.type == "checkpoint_saved"]
        saved = self.checkpoints(run)
        self.assertEqual([item.global_step for item in saved], [2, 4])
        self.assertEqual(self.saved, sorted(item.checkpoint_id for item in saved))
        for item, event in zip(saved, events, strict=True):
            manifest = self.manifest(item)
            self.assertEqual((event.checkpoint_id, event.global_step, event.manifest),
                             (item.checkpoint_id, item.global_step, item.manifest))
            self.assertEqual(item.checkpoint_id, checkpoint_id(run.attempt_id, item.global_step))
            self.assertEqual((manifest.checkpoint_id, manifest.run_id, manifest.attempt_id, manifest.global_step),
                             (item.checkpoint_id, run.run_id, run.attempt_id, item.global_step))
            self.assertEqual((manifest.epoch, manifest.kind, item.created_at),
                             (item.global_step / 2, "resumable", manifest.created_at))
            self.assertEqual((manifest.config_sha256, manifest.train_dataset, manifest.runtime), (
                attempt.resolved_config.config_sha256, attempt.resolved_config.train_dataset, attempt.runtime))
            self.assertEqual({file.path for file in manifest.files}, FILES)
            folder = self.stored(item)
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
            for file in manifest.files:
                path = folder / file.path
                self.assertEqual(ArtifactRef.from_bytes(path.read_bytes()), file.artifact)
                self.assertEqual((stat.S_IMODE(path.stat().st_mode), path.stat().st_nlink), (0o600, 1))
        self.assertEqual(stat.S_IMODE((self.root / "checkpoints").stat().st_mode), 0o700)

    def test_unusable_or_unexpected_checkpoints_stop_the_attempt(self):
        def changed(**files):
            return {"steps": 1, "checkpoints": [2], "checkpoint_files": {
                name.replace("__", "."): text for name, text in files.items()}}

        order = {"steps": 1, "checkpoints": [4]}
        cases = {
            **{f"no {name}": (changed(**{name.replace(".", "__"): None}), INVALID) for name in sorted(
                FILES - {"extra/nested/state.json"})},
            "another step's state": (changed(trainer_state__json='{"global_step": 1, "epoch": 1.0}'), INVALID),
            "state without an epoch": (changed(trainer_state__json='{"global_step": 2}'), INVALID),
            "state with a bad epoch": (changed(trainer_state__json='{"global_step": 2, "epoch": NaN}'), INVALID),
            # Python treats these as equal to the right step, but Trainer can't resume from them.
            "a float step": (changed(trainer_state__json='{"global_step": 2.0, "epoch": 1.0}'), INVALID),
            "a step in exponent form": (changed(trainer_state__json='{"global_step": 2e0, "epoch": 1.0}'), INVALID),
            "a true step": ({"steps": 1, "checkpoints": [1], "checkpoint_files": {
                "trainer_state.json": '{"global_step": true, "epoch": 1.0}'}}, INVALID),
            "a text step": (changed(trainer_state__json='{"global_step": "2", "epoch": 1.0}'), INVALID),
            "a true epoch": (changed(trainer_state__json='{"global_step": 2, "epoch": true}'), INVALID),
            "unreadable state": (changed(trainer_state__json="["), INVALID),
            "state that isn't an object": (changed(trainer_state__json="[]"), INVALID),
            "a link": ({"steps": 1, "checkpoints": [2], "checkpoint_link": True}, INVALID),
            "missing folder": ({"steps": 1, "report_again": [2]}, INVALID),
            "reported twice": ({**order, "report_again": [4]}, CRASHED),
            "an earlier step": ({"steps": 1, "checkpoints": [4, 2]}, CRASHED),
            "after the result": ({**order, "report_late": [6]}, CRASHED),
        }
        for name, (plan, expected) in cases.items():
            with self.subTest(name):
                self.plan(train=plan)
                run = self.finish(self.submit(name))
                self.assertEqual(self.outcome(run), expected)
                # Later checks would also stop these, so the message shows that the supervisor did.
                self.assertEqual("out of order" in run.error.message, name in ("reported twice", "an earlier step"))
                kept = [4] if expected == CRASHED else []
                self.assertEqual([item.global_step for item in self.checkpoints(run)], kept)
                self.assertEqual([name for name in self.saved if run.attempt_id in name],
                                 [checkpoint_id(run.attempt_id, step) for step in kept])
        self.plan(preflight={"raw": '{"type":"checkpoint_written","global_step":2}\n'})
        run = self.finish(self.submit("preflight"))
        self.assertEqual(self.outcome(run), CRASHED)
        self.assertIn("unexpected message", run.error.message)

    def test_damaged_worker_copies_are_never_saved(self):
        def link(path):
            path.unlink()
            path.symlink_to(self.control / "plan.json")

        def replace_folder(path):
            path.parent.rename(self.control / "moved")
            path.parent.symlink_to(self.control / "moved", target_is_directory=True)

        weights = "4/adapter_model.safetensors"
        for name, relative, damage in (
            ("changed byte", weights, lambda path: path.write_bytes(b"x" + path.read_bytes()[1:])),
            ("missing file", weights, Path.unlink), ("linked file", weights, link),
            ("linked folder", weights, replace_folder),
            ("changed manifest", "4.manifest.json", lambda path: path.write_text("{}")),
            ("missing manifest", "4.manifest.json", Path.unlink),
        ):
            with self.subTest(name):
                self.plan(train={"steps": 5, "save_every": 4, "kill_at": 5})
                run = self.submit(name)
                self.drive(lambda: self.ledger.get(run.run_id).worker_active)
                self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
                damage(self.folder(run) / "outbox/checkpoints" / relative)
                run = self.finish(run)
                self.assertEqual(self.outcome(run), DAMAGED)
                self.assertEqual((self.checkpoints(run), self.saved), ([], []))

    def test_unavailable_storage_never_stops_training_or_loses_a_checkpoint(self):
        self.plan(train={"steps": 2, "save_every": 2})
        full = OSError(28, "No space left")
        run = self.submit()
        with patch("modelforge.checkpoint_store.copy_new", side_effect=full) as copy:
            self.drive(lambda: copy.called)
            self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
            self.training.tick()
            # A failed copy doesn't keep using space.
            self.assertEqual((self.saved, self.ledger.get(run.run_id).state), ([], "running"))
        with patch("modelforge.checkpoint_store.os.rename", side_effect=full):
            self.training.tick()
            self.assertEqual((self.saved, self.ledger.get(run.run_id).state), ([], "running"))
        with patch.object(self.ledger, "unused_checkpoints", side_effect=sqlite3.OperationalError("locked")), \
                patch.object(self.training.host, "discard_checkpoint", side_effect=full):
            run = self.finish(run)
        self.assertEqual((run.state, len(self.checkpoints(run))), ("succeeded", 1))
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[2]])

    def test_cleanup_problems_never_interrupt_training_or_block_new_runs(self):
        self.plan(train={"steps": 2, "save_every": 2})
        unreadable = PermissionError(13, "Permission denied")
        with patch.object(self.training.checkpoints, "saved", side_effect=unreadable) as saved, \
                patch.object(self.training.host, "discard_checkpoint", side_effect=UnsafeFileError) as discarded:
            run = self.finish(self.submit())
        self.assertTrue(saved.called and discarded.called)
        self.assertEqual((run.state, len(self.checkpoints(run))), ("succeeded", 1))

    def test_a_linked_checkpoints_folder_is_never_used(self):
        outside = self.temporary / "outside"
        name = checkpoint_id("a" * 32, 2)
        (outside / name).mkdir(parents=True)
        (self.root / "checkpoints").symlink_to(outside, target_is_directory=True)
        self.training.checkpoints.remove(name)
        self.plan(train={"steps": 2, "save_every": 2})
        run = self.submit()
        self.drive(lambda: self.ledger.get(run.run_id).worker_active)
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        (outside / checkpoint_id(run.attempt_id, 2)).mkdir()
        self.training.tick()
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        self.assertEqual(sorted(path.name for path in outside.iterdir()),
                         sorted([name, checkpoint_id(run.attempt_id, 2)]))
        # Training finished, and its checkpoint is saved once the folder is fixed.
        (self.root / "checkpoints").unlink()
        self.assertEqual((self.finish(run).state, len(self.checkpoints(run))), ("succeeded", 1))

    def test_worker_files_are_never_read_through_a_linked_outbox(self):
        for name, plan, expected, message in (
            ("checkpoint", {"checkpoints": [2]}, INVALID, "Training saved a checkpoint"),
            ("model", {}, DAMAGED, "didn't save a usable model"),
        ):
            with self.subTest(name):
                for path in ("go", "train.waiting"):
                    (self.control / path).unlink(missing_ok=True)
                run = self.start_until_waiting("train", self.submit(name), steps=1, **plan)
                self.replace_with_link(self.folder(run) / "outbox")
                self.release("go")
                run = self.finish(run)
                self.assertEqual(self.outcome(run), expected)
                self.assertIn(message, run.error.message)
                self.assertEqual(self.saved, [])

    def test_cancelling_while_a_checkpoint_is_copied_saves_nothing(self):
        self.plan(train={"steps": 2, "save_every": 2})
        run = self.submit()
        real = self.training.checkpoints.publish

        def publish(*args):
            real(*args)
            self.assertEqual(len(self.saved), 1)
            cancel(self.ledger, run.run_id, run.attempt_id)

        with patch.object(self.training.checkpoints, "publish", side_effect=publish):
            run = self.finish(run)
        self.assertEqual(run.state, "cancelled")
        self.assertEqual((self.checkpoints(run, available=False), self.saved), ([], []))

    def test_a_checkpoint_saved_just_before_a_crash_is_found_after_a_restart(self):
        self.plan(train={"steps": 5, "save_every": 2, "kill_at": 5})
        run = self.submit()
        self.drive(lambda: self.ledger.get(run.run_id).worker_active)
        self.wait(lambda: self.training.host.probe(run.attempt_id) == "exited")
        run = self.finish(run, training=self.new_coordinator())
        self.assertEqual((self.outcome(run), self.steps(run, "checkpoint_saved")), (CRASHED, [[2, 4]]))


class RetentionTests(CheckpointTestCase):
    def setUp(self):
        super().setUp()
        self.keep(2)

    def test_only_the_newest_checkpoints_are_kept_for_each_run(self):
        self.plan(train={"steps": 1, "checkpoints": [1]})
        other = self.finish(self.submit("other"))
        self.plan(train={"steps": 5, "save_every": 1, "kill_at": 5})
        run = self.finish(self.submit())
        self.assertEqual([item.global_step for item in self.checkpoints(run)], [4, 5])
        everything = self.checkpoints(run, available=False)
        self.assertEqual([item.global_step for item in everything], [1, 2, 3, 4, 5])
        self.assertEqual([self.manifest(item).global_step for item in everything], [1, 2, 3, 4, 5])
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[1, 2, 3, 4, 5]])
        kept = [item.checkpoint_id for item in (*self.checkpoints(other), *self.checkpoints(run))]
        self.assertEqual((len(kept), self.saved), (3, sorted(kept)))

        # Newest means saved last, even at an earlier step, and across attempts.
        self.plan(train={"steps": 2, "save_every": 1, "kill_at": 1})
        run = self.retry(run, start_from="beginning")
        self.assertEqual([item.global_step for item in self.checkpoints(run)], [5, 1])

    def test_replaced_files_are_deleted_while_training_continues(self):
        self.plan(train={"steps": 4, "save_every": 1, "wait_at": 4})
        run = self.submit()
        self.drive(lambda: len(self.checkpoints(run, available=False)) == 4)
        self.assertEqual(self.ledger.get(run.run_id).state, "running")
        self.assertEqual(self.saved, sorted(item.checkpoint_id for item in self.checkpoints(run)))
        self.assertEqual(len(self.saved), 2)
        self.release("continue")
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_a_checkpoint_can_replace_the_one_its_attempt_started_from(self):
        self.keep(1)
        run = self.interrupted()
        (start,) = self.checkpoints(run)
        self.resume_plan()
        run = self.retry(run)
        self.assertEqual(run.state, "succeeded")
        self.assertEqual(self.starts(run), [(None, 0), (start.checkpoint_id, 4)])
        self.assertEqual([item.global_step for item in self.checkpoints(run)], [6])

    def test_failed_deletes_are_retried_and_never_make_a_checkpoint_available(self):
        self.plan(train={"steps": 3, "save_every": 1})
        with patch.object(self.training.checkpoints, "remove", side_effect=OSError("busy")):
            run = self.finish(self.submit())
        self.assertEqual((run.state, [item.global_step for item in self.checkpoints(run)]), ("succeeded", [2, 3]))
        self.assertEqual(len(self.saved), 3)
        self.new_coordinator().tick()
        self.assertEqual(self.saved, sorted(item.checkpoint_id for item in self.checkpoints(run)))

    def test_one_failed_delete_does_not_block_the_others(self):
        self.plan(train={"steps": 4, "save_every": 1})
        with patch.object(self.training.checkpoints, "remove", side_effect=OSError("busy")):
            run = self.finish(self.submit())
        real, calls = self.training.checkpoints.remove, []

        def remove(name):
            calls.append(name)
            if len(calls) == 1:
                raise OSError("busy")
            real(name)

        self.assertEqual(len(self.saved), 4)
        with patch.object(self.training.checkpoints, "remove", side_effect=remove):
            self.training._next_cleanup = 0
            self.training.tick()
        self.assertEqual((len(calls), len(self.saved)), (2, 3))
        self.assertIn(calls[0], self.saved)
        self.assertEqual(len(self.checkpoints(run)), 2)

    def test_cleanup_deletes_only_unused_checkpoints_from_this_database(self):
        run = self.interrupted()
        active = self.start_until_waiting("preflight", self.submit("active"))
        root = self.root / "checkpoints"
        outside = self.temporary / "outside"
        outside.mkdir()
        (outside / "file").touch()
        unsaved = checkpoint_id(run.attempt_id, 99)
        kept = [checkpoint_id(active.attempt_id, 2), f".{checkpoint_id(active.attempt_id, 2)}",
                checkpoint_id("a" * 32, 2), "notes", f"{unsaved}.backup", checkpoint_id(run.attempt_id, 0)]
        # A partial copy can be the only thing left.
        partial = f".{checkpoint_id(run.attempt_id, 98)}"
        for name in (*kept, unsaved, f".{unsaved}", partial):
            (root / name / "inner").mkdir(parents=True)
            (root / name / "inner/link").symlink_to(outside, target_is_directory=True)
        linked = checkpoint_id(run.attempt_id, 100)
        (root / linked).symlink_to(outside, target_is_directory=True)
        self.new_coordinator().tick()
        kept += [linked, *(item.checkpoint_id for item in self.checkpoints(run))]
        self.assertEqual(self.saved, sorted(kept))
        self.assertTrue((outside / "file").exists())


class ResumeTests(CheckpointTestCase):
    def test_a_run_can_resume_more_than_once_with_its_saved_values(self):
        first = self.interrupted()
        saved = self.checkpoints(first)
        self.assertEqual([item.global_step for item in saved], [2, 4])
        # Changing the recipes doesn't affect this run.
        self.training.recipes = {RECIPE.recipe_id: RECIPE.model_copy(update={"recipe_version": 99})}

        # This attempt saves step 6, then is lost at step 7.
        self.plan(train={"steps": 8, "save_every": 2, "kill_at": 7})
        run = self.retry(first)
        self.assertEqual(self.outcome(run), CRASHED)
        source = self.checkpoints(run)[-1]
        # The attempt starts from step 6, but is lost before it saves another checkpoint.
        run = self.retry(run)
        self.assertEqual(self.outcome(run), CRASHED)
        self.plan(train={"steps": 8, "save_every": 2})
        run = self.retry(run)
        self.assertEqual((run.state, run.attempt_number), ("succeeded", 4))

        self.assertEqual(self.starts(run), [
            (None, 0), (saved[-1].checkpoint_id, 4), (source.checkpoint_id, 6), (source.checkpoint_id, 6)])
        self.assertEqual(self.steps(run), [[1, 2, 3, 4, 5], [5, 6, 7], [7], [7, 8]])
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[2, 4], [6], [8]])
        attempts = self.ledger.attempts(run.run_id, 0, 10).attempts
        original = self.ledger.attempt(run.run_id, first.attempt_id).resolved_config
        self.assertEqual([item.resolved_config for item in attempts], [original] * 4)

    def test_the_worker_gets_its_own_exact_copy(self):
        run = self.interrupted()
        (_, source) = self.checkpoints(run)
        retry(self.ledger, run.run_id, run.attempt_id)
        run = self.start_until_waiting("train", run)
        copy = self.folder(run) / "inputs/checkpoint"
        for file in self.manifest(source).files:
            path = copy / file.path
            self.assertEqual(ArtifactRef.from_bytes(path.read_bytes()), file.artifact)
            self.assertEqual((path.stat().st_nlink, stat.S_IMODE(path.stat().st_mode)), (1, 0o600))
            path.write_text("changed")
        self.training.checkpoints.check(self.manifest(source))
        cancel(self.ledger, run.run_id, run.attempt_id)
        self.finish(run)

    def test_resuming_after_the_last_step_trains_no_more_steps(self):
        self.resume_plan(verify={"kill": True})
        run = self.finish(self.submit())
        self.assertEqual(self.outcome(run), CRASHED)
        self.resume_plan()
        run = self.retry(run)
        self.assertEqual((run.state, self.starts(run)[-1][1]), ("succeeded", 6))
        self.assertEqual((len(self.steps(run)), self.steps(run, "checkpoint_saved")), (1, [[2, 4, 6]]))

    def test_a_resumed_attempt_cannot_save_at_or_before_its_starting_step(self):
        run = self.interrupted()
        for step in (4, 3):
            self.plan(train={"steps": 4, "checkpoints": [step]})
            run = self.retry(run)
            self.assertEqual(self.outcome(run), CRASHED)
            self.assertIn("out of order", run.error.message)
        self.assertEqual(self.steps(run, "checkpoint_saved"), [[2, 4]])

    def assert_refused(self, run, expected, *, stages=()):
        """The run stops with this error before training. It doesn't use another checkpoint."""
        before, saved = len(self.stages()), self.checkpoints(run, available=False)
        latest, number = self.ledger.attempt(run.run_id, run.attempt_id), run.attempt_number
        if not stages:
            self.resume_plan()
        run = self.retry(run)
        self.assertEqual((self.outcome(run), run.attempt_number), (expected, number + 1))
        self.assertTrue(run.error.retryable)
        self.assertEqual([item["stage"] for item in self.stages()[before:]], list(stages))
        attempt = self.ledger.attempt(run.run_id, run.attempt_id)
        self.assertEqual((attempt.resolved_config, attempt.runtime), (None, None))
        self.assertEqual(attempt.start_checkpoint_id, latest.start_checkpoint_id or saved[-1].checkpoint_id)
        if not stages:
            self.assertIsNone(attempt.launched_at)
            self.assertFalse(self.folder(run).exists())
        self.assertEqual(self.checkpoints(run, available=False), saved)
        return run

    def test_damaged_files_stop_a_resume_and_other_checkpoints_still_work(self):
        outside = self.temporary / "outside"
        outside.mkdir()
        (outside / "optimizer.pt").write_text("x")

        def link(folder):
            (folder / "optimizer.pt").unlink()
            (folder / "optimizer.pt").symlink_to(outside / "optimizer.pt")

        def link_folder(folder):
            folder.rename(outside / folder.name)
            folder.symlink_to(outside / folder.name, target_is_directory=True)

        def replace(folder):
            shutil.rmtree(folder)
            folder.write_text("x")

        cases = {
            "changed byte": lambda folder: (folder / "optimizer.pt").write_text("y"),
            "truncated file": lambda folder: (folder / "adapter_model.safetensors").write_text(""),
            "missing file": lambda folder: (folder / "extra/nested/state.json").unlink(),
            "extra file": lambda folder: (folder / "extra/scaler.pt").write_text("x"),
            "extra file that a manifest can't list": lambda folder: (folder / "a\\b").write_text("x"),
            "linked file": link, "linked folder": link_folder, "missing folder": shutil.rmtree,
            "file in place of the folder": replace,
        }
        for number, (name, damage) in enumerate(cases.items()):
            with self.subTest(name):
                run = self.interrupted(name)
                older, newest = self.checkpoints(run)
                damage(self.stored(newest))
                run = self.assert_refused(run, INVALID)
                # Retrying again uses the same checkpoint, so it's refused again.
                run = self.assert_refused(run, INVALID)
                if number % 2:
                    run = self.retry(run, start_from="checkpoint", checkpoint_id=older.checkpoint_id)
                    self.assertEqual(self.starts(run)[-1], (older.checkpoint_id, 2))
                else:
                    run = self.retry(run, start_from="beginning")
                    self.assertEqual(self.starts(run)[-1], (None, 0))
                self.assertEqual(run.state, "succeeded")

    def test_damaged_or_unavailable_manifests_stop_a_resume(self):
        def change(content):
            def damage(checkpoint):
                (self.store.artifacts.objects / checkpoint.manifest.sha256).write_bytes(content)
            return damage

        def invalid(checkpoint):
            ref = self.store.artifacts.put(io.BytesIO(b"{}"))
            self.execute("UPDATE run_checkpoints SET manifest_json = ? WHERE checkpoint_id = ?",
                         ref.model_dump_json(), checkpoint.checkpoint_id)

        for name, damage in (
            ("changed", change(b"{}")), ("invalid", invalid),
            ("missing", lambda item: (self.store.artifacts.objects / item.manifest.sha256).unlink()),
        ):
            with self.subTest(name):
                run = self.interrupted(name)
                damage(self.checkpoints(run)[-1])
                retry(self.ledger, run.run_id, run.attempt_id)
                self.assertEqual(self.outcome(self.finish(run)), INVALID)
        run = self.interrupted("unavailable")
        newest = self.checkpoints(run)[-1]
        retry(self.ledger, run.run_id, run.attempt_id)
        self.execute("UPDATE run_checkpoints SET expired_at = '2026-11-29T00:00:00+00:00' WHERE checkpoint_id = ?",
                     newest.checkpoint_id)
        self.assertEqual(self.outcome(self.finish(run)), INVALID)

    def test_a_checkpoint_must_match_the_attempt_that_saved_it(self):
        run = self.interrupted()
        newest = self.checkpoints(run)[-1]
        manifest = self.manifest(newest)
        runtime = manifest.runtime
        dataset = manifest.train_dataset
        cases = {
            "run": {"run_id": "other"}, "attempt": {"attempt_id": "other"}, "step": {"global_step": 2},
            "checkpoint": {"checkpoint_id": self.checkpoints(run)[0].checkpoint_id},
            "dataset": {"train_dataset": dataset.model_copy(update={"version_id": "other"})},
            "config": {"config_sha256": "0" * 64}, "kind": {"kind": "weights_only"},
            "runtime ID": {"runtime": runtime.model_copy(update={"runtime_id": "other"})},
            "packages": {"runtime": runtime.model_copy(update={"packages": {"stand-in": "2"}})},
            # Resuming on another GPU is allowed, but a manifest must still match its attempt exactly.
            "GPU": {"runtime": runtime.model_copy(update={"gpu_name": "other"})},
        }
        for name, changes in cases.items():
            with self.subTest(name):
                ref = self.store.artifacts.put(io.BytesIO(
                    manifest.model_copy(update=changes).model_dump_json().encode()))
                self.execute("UPDATE run_checkpoints SET manifest_json = ? WHERE checkpoint_id = ?",
                             ref.model_dump_json(), newest.checkpoint_id)
                before = len(self.stages())
                run = self.retry(run, start_from="checkpoint", checkpoint_id=newest.checkpoint_id)
                self.assertEqual((self.outcome(run), len(self.stages())), (INCOMPATIBLE, before))
        self.execute("UPDATE run_checkpoints SET manifest_json = ? WHERE checkpoint_id = ?",
                     newest.manifest.model_dump_json(), newest.checkpoint_id)
        self.resume_plan()
        self.assertEqual(self.retry(run).state, "succeeded")

    def test_the_worker_checks_its_runtime_and_its_copy_before_training(self):
        run = self.interrupted()
        for plan, expected in (
            ({"packages": {"stand-in": "2"}}, INCOMPATIBLE),
            ({"packages": {"stand-in": "1", "modelforge_trainer": "changed"}}, INCOMPATIBLE),
            ({"precision": "fp16"}, ("interrupted", "worker_incompatible")),
            ({"change_start": {"optimizer.pt": "y"}}, INVALID),
            ({"change_start": {"extra.json": "{}"}}, INVALID),
        ):
            with self.subTest(plan=plan):
                self.resume_plan(preflight=plan)
                run = self.assert_refused(run, expected, stages=("preflight",))
                self.assertEqual("worker's copy" in run.error.message, "change_start" in plan)
        # The stored checkpoint never changed, so it still works.
        self.resume_plan()
        self.assertEqual(self.retry(run).state, "succeeded")

    def test_the_controller_checks_the_workers_saved_start_and_runtime(self):
        cases = {
            "no start": (["supervisor.ValuesPinned = lambda **values: real(**{**values, 'start_checkpoint_id': None})"],
                         CRASHED),
            "another runtime": (["supervisor.check_resume = lambda *values: None"], INCOMPATIBLE),
        }
        for name, (changes, expected) in cases.items():
            with self.subTest(name):
                run = self.interrupted(name)
                packages = {"stand-in": "2" if name == "another runtime" else "1"}
                self.resume_plan(preflight={"packages": packages}, train={"wait_for": "never"})
                with self.changed_supervisor("real = supervisor.ValuesPinned", *changes):
                    run = self.retry(run)
                self.assertEqual(self.outcome(run), expected)
                self.assertIsNone(self.ledger.attempt(run.run_id, run.attempt_id).resolved_config)

    def test_a_refused_recipe_never_starts_even_from_a_saved_config(self):
        recipe = RECIPE.model_copy(update={"recipe_version": 1})
        request = self.request.sft.model_copy(update={
            "recipe": self.request.sft.recipe.model_copy(update={"recipe_version": 1})})
        config = resolve_sft_request(request, {recipe.recipe_id: recipe})
        run = self.finish(self.ledger.submit(self.request.model_copy(update={"sft": request}), "old", config))
        self.assertEqual((self.outcome(run), self.stages()), (("failed", "config_invalid"), []))
        self.assertFalse(self.folder(run).exists())

        # Also refuse it when resuming.
        run = self.interrupted("resume")
        with patch("modelforge.sft_jobs.template_arguments", side_effect=RecipeRefusedError("Refused.")):
            run = self.retry(run)
        self.assertEqual(self.outcome(run), ("failed", "config_invalid"))

    def test_a_saved_config_that_cannot_be_read_fails_the_run(self):
        run = self.interrupted()
        self.execute("DROP TRIGGER run_attempts_config_json_write_once")
        self.execute("UPDATE run_attempts SET config_json = '{}' WHERE attempt_id = ?", run.attempt_id)
        self.assertEqual(self.outcome(self.retry(run)), ("failed", "config_invalid"))

    def test_a_saved_runtime_that_cannot_be_read_stops_the_resume(self):
        run = self.interrupted()
        self.execute("DROP TRIGGER run_attempts_runtime_json_write_once")
        self.execute("UPDATE run_attempts SET runtime_json = '{}' WHERE attempt_id = ?", run.attempt_id)
        self.assertEqual(self.outcome(self.retry(run)), INCOMPATIBLE)

    def test_storage_errors_are_retried_instead_of_blaming_the_checkpoint(self):
        run = self.interrupted()
        self.resume_plan()
        retry(self.ledger, run.run_id, run.attempt_id)
        for target in ("modelforge.checkpoint_store.measure_files", "modelforge.local_attempt_host.copy_new"):
            with patch(target, side_effect=OSError(5, "Input/output error")):
                for _ in range(2):
                    self.training.tick()
            self.assertEqual(self.ledger.get(run.run_id).state, "validating")
        self.assertEqual(self.finish(run).state, "succeeded")

    def test_a_file_that_disappears_while_it_is_copied_stops_the_resume(self):
        run = self.interrupted()
        newest = self.checkpoints(run)[-1]
        real = self.training.checkpoints.check

        def check(manifest):
            real(manifest)
            (self.stored(newest) / "optimizer.pt").unlink()

        with patch.object(self.training.checkpoints, "check", side_effect=check):
            run = self.retry(run)
        self.assertEqual(self.outcome(run), INVALID)
        self.assertEqual([path.name for path in (self.root / "attempts").glob(f"*{run.attempt_id}")], [])

    def test_a_linked_checkpoints_folder_stops_a_resume_until_it_is_fixed(self):
        # Review finding: resume followed the link, although saving and deleting didn't.
        run = self.interrupted()
        root = self.root / "checkpoints"
        moved = self.replace_with_link(root)
        run = self.assert_refused(run, INVALID)
        self.assertIn("is a link", run.error.message)
        root.unlink()
        moved.rename(root)
        run = self.retry(run)
        self.assertEqual((run.state, self.starts(run)[-1][1]), ("succeeded", 4))

    def test_a_folder_that_becomes_a_link_during_the_copy_stops_the_resume(self):
        run = self.interrupted()
        real = self.training.checkpoints.check

        def check(manifest):
            real(manifest)
            self.replace_with_link(self.root / "checkpoints")

        with patch.object(self.training.checkpoints, "check", side_effect=check):
            run = self.retry(run)
        self.assertEqual(self.outcome(run), INVALID)
        self.assertEqual([path.name for path in (self.root / "attempts").glob(f"*{run.attempt_id}")], [])

    def test_the_worker_never_reads_its_copy_through_a_link(self):
        for name, folder in (("inputs", "inputs"), ("checkpoint", "inputs/checkpoint")):
            with self.subTest(name):
                for path in ("go", "preflight.waiting"):
                    (self.control / path).unlink(missing_ok=True)
                run = self.interrupted(name)
                retry(self.ledger, run.run_id, run.attempt_id)
                run = self.start_until_waiting("preflight", run)
                self.replace_with_link(self.folder(run) / folder)
                self.release("go")
                before = len(self.stages("train"))
                run = self.finish(run)
                self.assertEqual((self.outcome(run), len(self.stages("train"))), (INVALID, before))

    def test_a_lost_worker_group_resumes_from_its_last_checkpoint(self):
        self.plan(train={"steps": 6, "save_every": 2, "wait_at": 5})
        run = self.submit()
        # The worker marker only means it wrote to its stage pipe. Wait for the
        # supervisor to relay step 5 and for the controller to publish checkpoint 4
        # before killing both processes, otherwise an older checkpoint is legitimate.
        self.drive(lambda: (
            (self.control / "step.waiting").exists()
            and self.steps(run) == [[1, 2, 3, 4, 5]]
            and [item.global_step for item in self.checkpoints(run)] == [2, 4]
        ))
        latest = self.checkpoints(run)[-1]
        run = self.ledger.get(run.run_id)
        os.killpg(json.loads((self.folder(run) / "started.json").read_text())["pid"], signal.SIGKILL)
        run = self.finish(run)
        self.assertEqual(self.outcome(run), ("interrupted", "worker_disconnected"))
        self.resume_plan()
        run = self.retry(run)
        self.assertEqual(self.starts(run)[-1], (latest.checkpoint_id, 4))
        self.assertEqual((run.state, self.steps(run)), ("succeeded", [[1, 2, 3, 4, 5], [5, 6]]))

    def test_old_attempts_cannot_save_checkpoints(self):
        run = self.interrupted()
        host = LocalAttemptHost(self.root)
        messages = [item for item in host.read_messages(run.attempt_id, 0) if item.body.type == "checkpoint_reported"]
        self.assertEqual(len(messages), 2)
        retry(self.ledger, run.run_id, run.attempt_id)
        self.assertTrue(self.ledger.claim_training())
        (current,) = self.ledger.training_attempts()
        before = self.checkpoints(run, available=False)
        for message in messages:
            with self.assertRaises(JobError) as refused:
                self.ledger.apply(current, message)
            self.assertEqual(refused.exception.code, "stale_attempt")
        self.assertEqual(self.checkpoints(run, available=False), before)


class SpecTests(CheckpointTestCase):
    """A worker must do exactly what the database says, even if its prepared spec has changed."""

    def setUp(self):
        super().setUp()
        self.run_ = self.interrupted()
        retry(self.ledger, self.run_.run_id, self.run_.attempt_id)
        self.run_ = self.ledger.get(self.run_.run_id)
        self.resume_plan()
        (self.control / "stages.jsonl").unlink()

    @property
    def spec_path(self):
        return self.folder(self.run_) / "spec.json"

    def change_spec(self, **changes):
        """Write a valid spec with different contents and the same formatting, so only its values can be refused."""
        spec = self.spec(self.run_)
        changed = spec.model_copy(update=changes or {"start_checkpoint": None}).encode()
        self.assertEqual((self.spec_path.read_bytes(), AttemptSpec.model_validate_json(changed).encode()),
                         (spec.encode(), changed))
        self.assertNotEqual(changed, spec.encode())
        self.spec_path.write_bytes(changed)

    def assert_never_started(self, training=None, expected=CRASHED):
        run = self.finish(self.run_, training=training)
        self.assertEqual((self.outcome(run), self.stages()), (expected, []))
        self.assertFalse((self.folder(run) / "started.json").exists())
        self.assertFalse((self.folder(run) / "journal.jsonl").exists())
        self.assertIsNotNone(self.ledger.attempt(run.run_id, run.attempt_id).released_at)
        return run

    def prepare_without_launching(self):
        """As if the controller stopped after saving the launch, but before starting the worker."""
        with patch.object(self.training.host, "launch"):
            self.drive(lambda: self.ledger.attempt(self.run_.run_id, self.run_.attempt_id).launched_at)

    def test_a_spec_changed_before_launch_never_starts(self):
        # Review finding: without its checkpoint, the worker trained from step 0 until a controller checked.
        older = self.manifest(self.checkpoints(self.run_)[0])
        sft = self.request.sft
        other = finalize_precision(resolve_sft_request(sft.model_copy(update={
            "settings": sft.settings.model_copy(update={"seed": 99})}), self.training.recipes), "bf16")

        def link():
            self.spec_path.rename(self.control / "spec.json")
            self.spec_path.symlink_to(self.control / "spec.json")

        def change_dataset():
            spec = self.spec(self.run_)
            self.change_spec(train=tuple(
                file.model_copy(update={"artifact": spec.validation[0].artifact}) for file in spec.train))

        real = self.ledger.mark_launched
        for name, change in (
            ("no checkpoint", self.change_spec), ("another checkpoint", lambda: self.change_spec(start_checkpoint=older)),
            ("another fence", lambda: self.change_spec(fence="other")),
            ("another config", lambda: self.change_spec(config=other)), ("another dataset", change_dataset),
            ("different formatting", lambda: self.spec_path.write_bytes(self.spec_path.read_bytes() + b"\n")),
            ("missing", lambda: self.spec_path.unlink()), ("unreadable", lambda: self.spec_path.write_text("{")),
            ("a link to the same contents", link),
        ):
            def changed(*args):
                real(*args)
                change()

            with self.subTest(name), patch.object(self.ledger, "mark_launched", side_effect=changed):
                run = self.assert_never_started()
                self.assertIn("changed before it started", run.error.message)
                self.assertTrue(run.error.retryable)
            retry(self.ledger, run.run_id, run.attempt_id)
            self.run_ = self.ledger.get(run.run_id)
        # A new attempt gets a new spec and still uses the selected checkpoint.
        run = self.finish(self.run_)
        self.assertEqual((run.state, self.starts(run)[-1][1]), ("succeeded", 4))

    def test_a_spec_changed_after_the_controllers_check_never_starts(self):
        real = subprocess.Popen

        def popen(*args, **options):
            self.change_spec()
            return real(*args, **options)

        with patch("modelforge.local_attempt_host.subprocess.Popen", side_effect=popen):
            self.drive(lambda: self.training.host._launched)
        # The controller isn't running, so only the worker can stop this.
        self.wait(lambda: not self.training.host.is_starting(self.run_.attempt_id))
        self.assertEqual(self.stages(), [])
        self.assertIn("isn't the one it was launched with", (self.folder(self.run_) / "worker.log").read_text())
        self.assert_never_started(self.new_coordinator())

    def test_a_spec_changed_while_the_controller_is_stopped_never_starts(self):
        self.prepare_without_launching()
        self.change_spec()
        restarted = self.new_coordinator()
        restarted.tick()
        # That controller stops too, so nothing else could stop a worker it launched.
        self.wait(lambda: not restarted.host.is_starting(self.run_.attempt_id))
        self.assertEqual(self.stages(), [])
        run = self.assert_never_started(self.new_coordinator())
        self.assertIn("changed before it started", run.error.message)

    def test_an_unchanged_spec_still_launches_after_a_restart(self):
        self.prepare_without_launching()
        before = self.spec_path.read_bytes()
        # Only the worker's own copy is needed now.
        shutil.rmtree(self.stored(self.checkpoints(self.run_)[-1]))
        run = self.finish(self.run_, training=self.new_coordinator())
        self.assertEqual((run.state, self.starts(run)[-1][1], self.spec_path.read_bytes()), ("succeeded", 4, before))

    def test_problems_found_before_a_second_launch_end_the_attempt(self):
        def remove_dataset():
            (self.store.artifacts.objects / self.request.sft.train_dataset.manifest.sha256).unlink()

        def remove_checkpoint():
            self.execute("UPDATE run_checkpoints SET expired_at = '2026-11-29T00:00:00+00:00'")

        self.prepare_without_launching()
        remove_checkpoint()
        run = self.assert_never_started(self.new_coordinator(), INVALID)
        retry(self.ledger, run.run_id, start_from="beginning")
        self.run_ = self.ledger.get(run.run_id)
        self.prepare_without_launching()
        remove_dataset()
        self.assert_never_started(self.new_coordinator(), ("failed", "dataset_unavailable"))

    def test_a_run_cancelled_during_a_launch_never_starts(self):
        self.prepare_without_launching()
        restarted = self.new_coordinator()
        real = self.ledger.training_config

        def cancel_first(attempt):
            cancel(self.ledger, attempt.run_id, attempt.attempt_id)
            return real(attempt)

        with patch.object(self.ledger, "training_config", side_effect=cancel_first):
            self.assert_never_started(restarted, ("cancelled", "cancelled_by_user"))

    def test_files_changed_between_stages_stop_the_attempt(self):
        for stage, name, expected in (
            ("preflight", "spec.json", ["preflight"]), ("train", "spec.json", ["preflight", "train"]),
            ("train", "resolved-config.json", ["preflight", "train"]),
            ("train", "runtime.json", ["preflight", "train"]),
        ):
            with self.subTest(stage=stage, name=name):
                for path in ("go", f"{stage}.waiting", "stages.jsonl"):
                    (self.control / path).unlink(missing_ok=True)
                run = self.start_until_waiting(stage, self.run_)
                (self.folder(run) / name).write_bytes((self.folder(run) / name).read_bytes() + b" ")
                self.release("go")
                run = self.finish(run)
                self.assertEqual((self.outcome(run), [item["stage"] for item in self.stages()]), (CRASHED, expected))
                self.assertIn("saved settings changed", run.error.message)
                self.assertIsNone(run.artifact)
                retry(self.ledger, run.run_id, run.attempt_id)
                self.run_ = self.ledger.get(run.run_id)


class CheckpointControllerTests(CheckpointTestCase, ControllerTestCase):
    def assert_only_available_files(self, run):
        available = self.checkpoints(run)
        self.assertEqual([name for name in self.saved if any(
            item.attempt_id in name for item in self.checkpoints(run, available=False))],
            sorted(item.checkpoint_id for item in available))
        for item in available:
            self.training.checkpoints.check(self.manifest(item))
        self.assertFalse([name for name in self.saved if name.startswith(".")])

    def test_a_controller_killed_around_any_checkpoint_change_recovers(self):
        self.keep(1)
        self.plan(train={"steps": 3, "save_every": 1})
        # The messages are preflight, values, running, log, then each step's metric and checkpoint.
        points = ["copy:after:1", "copy:before:3", "apply:before:6", "apply:after:6", "apply:before:8", "apply:after:8"]
        points += [f"{name}:{when}:1" for name in ("publish", "discard_checkpoint", "remove")
                   for when in ("before", "after")]
        for point in points:
            with self.subTest(point):
                (self.control / "stages.jsonl").unlink(missing_ok=True)
                with self.controller(point) as first:
                    run_id = self.submit_over_http(point)
                    self.assertEqual(first.wait(timeout=30), -signal.SIGKILL)
                with self.controller():
                    self.released(run_id)
                    # Cleanup runs in the same pass that releases the attempt.
                    self.wait(lambda: len([name for name in self.saved if self.ledger.get(
                        run_id).attempt_id in name]) == 1)
                run = self.ledger.get(run_id)
                self.assertEqual((run.state, run.attempt_number), ("succeeded", 1))
                self.assertEqual((self.steps(run), self.steps(run, "checkpoint_saved")), ([[1, 2, 3]], [[1, 2, 3]]))
                self.assertEqual([item["stage"] for item in self.stages()], ["preflight", "train", "verify"])
                self.assertEqual([item.global_step for item in self.checkpoints(run)], [3])
                self.assert_only_available_files(run)

    def test_a_controller_killed_while_starting_a_resume_still_resumes_once(self):
        for point in ("prepare:before:1", "prepare:after:1", "mark_launched:after:1", "launch:after:1"):
            with self.subTest(point):
                run = self.interrupted(point)
                source = self.checkpoints(run)[-1]
                self.resume_plan()
                (self.control / "stages.jsonl").unlink()
                with self.controller(point) as first:
                    try:
                        self.http("POST", f"/api/runs/{run.run_id}/retry", confirmed(self.ledger, run.run_id))
                    except OSError:
                        pass
                    self.assertEqual(first.wait(timeout=30), -signal.SIGKILL)
                with self.controller():
                    self.released(run.run_id)
                run = self.ledger.get(run.run_id)
                self.assertEqual((run.state, run.attempt_number), ("succeeded", 2))
                self.assertEqual(self.starts(run)[-1], (source.checkpoint_id, 4))
                self.assertEqual([item["stage"] for item in self.stages()], ["preflight", "train", "verify"])
                self.assert_only_available_files(run)

    def test_retry_over_http_resumes_from_the_chosen_checkpoint(self):
        run = self.interrupted()
        (older, newest) = self.checkpoints(run)
        self.resume_plan()
        route = f"/api/runs/{run.run_id}"
        with self.controller():
            listed = self.http("GET", f"{route}/checkpoints")[1]["checkpoints"]
            self.assertEqual([item["checkpoint_id"] for item in listed], [newest.checkpoint_id, older.checkpoint_id])
            status, _ = self.http("POST", f"{route}/retry", {
                **confirmed(self.ledger, run.run_id),
                "start_from": "checkpoint", "checkpoint_id": older.checkpoint_id})
            self.assertEqual(status, 200)
            self.assertEqual(self.released(run.run_id)["state"], "succeeded")
            attempt = self.http("GET", f"{route}/attempts")[1]["attempts"][0]
        self.assertEqual(attempt["start_checkpoint_id"], older.checkpoint_id)
        self.assertEqual(self.steps(self.ledger.get(run.run_id)), [[1, 2, 3, 4, 5], [3, 4, 5, 6]])
