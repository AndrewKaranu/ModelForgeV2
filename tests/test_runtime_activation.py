"""#69 acceptance: consent/journal -> pinned descriptor -> verified payload -> real `load_training_setup` -> switch.

Disposable root only (a temp directory). The install runner is the existing fake: no uv, process, network, SSH or GPU runs.
The venv is a fixture shell script at `runs/<job>/venv/bin/python`, standing in for what a real install would produce.
`load_training_setup` and every other module are the real ones. Crashes are in-process `_Crash` (BaseException) at the
switch, so durable state is the interrupted state; this does not model a process killed between syscalls.

Rehearsal: uv run --locked python -m unittest discover -s tests -p 'test_runtime_activation.py' -v
"""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from modelforge import runtime_activation as ra
from modelforge.artifact_store import ArtifactStore
from modelforge.dataset_contracts import ArtifactRef
from modelforge.install_job_journal import SUCCEEDED
from modelforge.install_runner import NotActivatable
from modelforge.process_lock import try_lock
from modelforge.runtime_activation import ActivationBusy, ReleaseInputs, RuntimeActivator
from modelforge.runtime_payload import materialize_runtime_payload
from modelforge.sft_jobs import load_training_setup

import test_install_runner as base
from test_runtime_payload_proof import payload_manifest
from test_runtime_payload_recover import snapshot

ACT = "fedcba9876543210fedcba9876543210"
NAME = "r2"
RECIPES = Path(__file__).resolve().parents[1] / "runtimes" / "unsloth" / "recipes"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Crash(BaseException):
    pass


class Activation(base.Fixture):
    def setUp(self):
        super().setUp()
        recipe = sorted(RECIPES.glob("*.json"))[0].read_bytes()
        self.members = {"uv.lock": b"lock\n", "sft_stage.py": b"print('sft')\n", "eval_stage.py": b"print('eval')\n", "recipes/r.json": recipe}
        self.bundle = (self.source / "release-bundle.json").read_bytes()
        self.manifest = payload_manifest(self.members, sha(self.bundle))
        from modelforge.release_binding import encode_descriptor
        self.descriptor = encode_descriptor(sha(self.bundle), sha(self.manifest))
        self.inputs = ReleaseInputs(self.descriptor, sha(self.descriptor), self.bundle, self.manifest)

        self.start()  # consent, verified bundle, launch (fake runner)
        self.runner.status = base.exited(0)
        self.assertEqual(self.orch.refresh(base.A).state, SUCCEEDED)
        venv = Path(self.orch.installed_environment(base.A))
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
        (venv / "bin" / "python").chmod(0o755)

        self.act = RuntimeActivator(self.orch)
        old = self.act.releases / "r1"  # the live runtime: a release tree and the pointer at it
        (old / ".venv" / "bin").mkdir(parents=True)
        (old / ".venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
        (old / "PAYLOAD").write_text("old runtime bytes\n")
        os.symlink("releases/r1", self.act.active)

        store = ArtifactStore(self.dir / "artifacts")
        for data in self.members.values():
            store.put(BytesIO(data), expected=ArtifactRef.from_bytes(data))
        materialize_runtime_payload(store, self.manifest, sha(self.manifest), sha(self.bundle), self.act.releases / NAME)

    # -- observation -----------------------------------------------------------------------------------------------
    def old_state(self):
        return snapshot(self.act.releases / "r1"), self.act.pointer()

    def tamper(self):
        member = self.act.releases / NAME / "sft_stage.py"
        os.chmod(member, 0o600)
        member.write_bytes(b"print('evil')\n")

    def activate(self, inputs=None, job=base.A):
        return self.act.activate(ACT, job, NAME, inputs or self.inputs)

    def assert_old_untouched(self, before):
        self.assertEqual(self.old_state(), before)
        self.assertEqual(self.act.pointer()[0], "releases/r1")

    def crash(self, where):
        real = ra._switch

        def switch(temporary, active):
            if where == "before":
                raise _Crash
            real(temporary, active)
            raise _Crash

        return patch.object(ra, "_switch", switch)

    # -- success ---------------------------------------------------------------------------------------------------
    def test_success_switches_to_a_runtime_the_real_interface_accepts(self):
        before = snapshot(self.act.releases / "r1")
        record = self.activate()
        self.assertEqual(record["state"], "active")
        self.assertEqual(self.act.pointer()[0], f"runtimes/{NAME}")
        setup = load_training_setup(self.act.active)
        self.assertEqual(setup.command[0], str(self.act.runtimes / NAME / ".venv" / "bin" / "python"))
        self.assertTrue(setup.recipes and setup.evaluation_command)
        self.assertEqual(snapshot(self.act.releases / "r1"), before)
        self.assertEqual([p.name for p in self.dir.glob("state/.active.tmp*")], [])
        self.assertEqual(self.activate(), record)  # replay does nothing

    def test_a_running_controller_keeps_the_release_it_loaded(self):
        self.activate()
        before = load_training_setup(self.act.active)
        replacement = self.act.runtimes / "replacement"
        self.act._assemble(replacement, self.act.releases / NAME, Path(self.orch.installed_environment(base.A)))
        temporary = self.act.root / ".test-next"
        temporary.symlink_to("runtimes/replacement")
        os.replace(temporary, self.act.active)
        after = load_training_setup(self.act.active)
        self.assertNotEqual(before.command, after.command)
        self.assertTrue(Path(before.command[0]).is_file())
        self.assertTrue(Path(before.command[-1]).is_file())

    # -- before the switch: the old runtime survives ---------------------------------------------------------------
    def test_a_job_that_is_not_succeeded_is_refused_and_nothing_is_written(self):
        before = self.old_state()
        self.orch.start(self.consent(base.B), self.source)  # running, not succeeded
        with self.assertRaises(NotActivatable):
            self.activate(job=base.B)
        self.assertIsNone(self.act.record(ACT))
        self.assert_old_untouched(before)

    def test_descriptor_pin_or_manifest_problems_fail_before_the_disk_is_read(self):
        before = self.old_state()
        other = payload_manifest({**self.members, "sft_stage.py": b"x\n"}, sha(self.bundle))
        for number, (label, inputs) in enumerate({
            "wrong pin": ReleaseInputs(self.descriptor, "9" * 64, self.bundle, self.manifest),
            "swapped payload manifest": ReleaseInputs(self.descriptor, self.inputs.descriptor_pin, self.bundle, other),
        }.items()):
            with self.subTest(label), patch.object(ra, "reconcile_payload_publication", side_effect=AssertionError("disk read")):
                self.assertEqual(self.act.activate(f"{number:032x}", base.A, NAME, inputs)["reason"], "descriptor")
                self.assert_old_untouched(before)

    def test_a_bundle_the_install_consent_did_not_bind_is_refused(self):
        other_bundle = self.bundle.replace(b'"version": "0.1.0"', b'"version": "0.1.1"')
        self.assertNotEqual(other_bundle, self.bundle)
        manifest = payload_manifest(self.members, sha(other_bundle))
        from modelforge.release_binding import encode_descriptor
        descriptor = encode_descriptor(sha(other_bundle), sha(manifest))
        before = self.old_state()
        record = self.activate(ReleaseInputs(descriptor, sha(descriptor), other_bundle, manifest))
        self.assertIn(record["reason"], ("bundle_not_consented", "descriptor"))
        self.assert_old_untouched(before)

    def test_a_tampered_candidate_is_refused(self):
        before = self.old_state()
        self.tamper()
        self.assertEqual(self.activate()["reason"], "payload_corrupt")
        self.assertFalse(self.act._intent_path(ACT).exists())
        self.assert_old_untouched(before)

    def test_a_candidate_the_runtime_interface_rejects_is_refused(self):
        before = self.old_state()
        (self.state / "runs" / base.A / "venv" / "bin" / "python").unlink()
        self.assertEqual(self.activate()["reason"], "runtime_unusable")
        self.assert_old_untouched(before)

    def test_a_candidate_that_changes_after_verification_is_caught_before_the_rename(self):
        before = self.old_state()
        real = ra.load_training_setup

        def load(path):
            result = real(path)
            self.tamper()
            return result

        with patch.object(ra, "load_training_setup", load):
            self.assertEqual(self.activate()["reason"], "candidate_changed")
        self.assert_old_untouched(before)

    def test_a_held_lock_refuses_without_touching_anything(self):
        before = self.old_state()
        holder = try_lock(self.act.state / "activation.lock")
        self.addCleanup(os.close, holder)
        with self.assertRaises(ActivationBusy):
            self.activate()
        self.assertIsNone(self.act.record(ACT))
        self.assert_old_untouched(before)

    # -- interrupted -----------------------------------------------------------------------------------------------
    def test_failed_post_switch_validation_restores_previous_pointer_identity(self):
        before_tree, before_pointer = self.old_state()
        with patch.object(ra, "load_training_setup", side_effect=[None, RuntimeError("post check")]):
            record = self.activate()
        self.assertEqual((record["state"], record["reason"]), ("failed", "post_switch_rolled_back"))
        self.assertEqual(self.act.pointer(), before_pointer)
        self.assertEqual(snapshot(self.act.releases / "r1"), before_tree)

    def test_unavailable_rollback_link_does_not_switch_the_pointer(self):
        before = self.old_state()
        real_link = os.link

        def link(source, target, **options):
            if Path(target).name.startswith(".active.rollback."):
                raise OSError("cannot preserve symlink")
            return real_link(source, target, **options)

        with patch.object(ra.os, "link", side_effect=link):
            self.assertEqual(self.activate()["reason"], "rollback_pointer_unavailable")
        self.assert_old_untouched(before)

    def test_failed_post_switch_validation_does_not_overwrite_a_replacement(self):
        other = self.act.root / ".external-pointer"
        other.symlink_to("releases/operator-runtime")
        inode = other.lstat().st_ino

        def load(path):
            if path == self.act.active:
                os.replace(other, self.act.active)
                raise RuntimeError("post check")

        with patch.object(ra, "load_training_setup", side_effect=load):
            record = self.activate()
        self.assertEqual((record["state"], record["reason"]), ("unknown", "pointer_changed"))
        self.assertEqual(self.act.pointer(), ("releases/operator-runtime", inode))

    def test_a_failed_rollback_is_reported_as_uncertain(self):
        before = self.act.pointer()
        real_switch = ra._switch

        def switch(candidate, active):
            if candidate.name.startswith(".active.rollback."):
                raise OSError("rollback failed")
            real_switch(candidate, active)

        with patch.object(ra, "_switch", switch), patch.object(
            ra, "load_training_setup", side_effect=[None, RuntimeError("post check")],
        ):
            record = self.activate()
        self.assertEqual((record["state"], record["reason"]), ("unknown", "rollback_failed"))
        self.assertEqual(self.act.pointer()[0], f"runtimes/{NAME}")
        backup = self.act.root / f".active.rollback.{ACT}"
        self.assertEqual(self.act._pointer_at(backup), before)
        self.assertEqual(self.act.recover(ACT, self.inputs), record)
        self.assertEqual(self.act._pointer_at(backup), before)

    def test_rollback_intent_prevents_later_adoption_if_the_unknown_record_cannot_be_saved(self):
        before = self.act.pointer()
        real_save, real_switch = self.act._save, ra._switch
        def fail_unknown(record):
            if record.get("reason") == "rollback_failed":
                raise OSError("failed to save terminal unknown state")
            return real_save(record)
        def fail_restore(candidate, active):
            if candidate.name.startswith(".active.rollback."):
                raise OSError("rollback failed")
            real_switch(candidate, active)
        with (patch.object(self.act, "_save", side_effect=fail_unknown),
              patch.object(ra, "_switch", side_effect=fail_restore),
              patch.object(ra, "load_training_setup", side_effect=[None, RuntimeError("post check")])):
            with self.assertRaises(ra.ActivationUncertain):
                self.activate()
        self.assertEqual(self.act.record(ACT)["reason"], "rollback_pending")
        installed = self.act.pointer()
        result = self.act.recover(ACT, self.inputs)
        self.assertEqual((result["state"], result["reason"]), ("unknown", "rollback_failed"))
        self.assertEqual(self.act.pointer(), installed)
        self.assertEqual(self.act._pointer_at(self.act.root / f".active.rollback.{ACT}"), before)

    def test_ordinary_rolled_back_failure_releases_only_its_reserved_candidate_name(self):
        unrelated = self.act.runtimes / f".{NAME}.draft"
        unrelated.mkdir()
        (unrelated / "important").write_text("keep me")
        with patch.object(ra, "load_training_setup", side_effect=[None, RuntimeError("post check")]):
            record = self.activate()
        self.assertEqual(record["reason"], "post_switch_rolled_back")
        self.assertFalse((self.act.runtimes / NAME).exists())
        self.assertEqual((unrelated / "important").read_text(), "keep me")
        newer = self.act.runtimes / NAME
        newer.mkdir()
        (newer / "important").write_text("a later owner")
        self.assertEqual(self.act.recover(ACT, self.inputs), record)
        self.assertEqual((newer / "important").read_text(), "a later owner")
        (newer / "important").unlink()
        newer.rmdir()
        self.assertEqual(self.act.activate("b" * 32, base.A, NAME, self.inputs)["state"], "active")

    def test_preexisting_candidate_and_backup_are_never_cleaned(self):
        candidate = self.act.runtimes / NAME
        candidate.mkdir()
        (candidate / "important").write_text("keep me")
        backup = self.act.root / f".active.rollback.{ACT}"
        os.link(self.act.active, backup, follow_symlinks=False)
        self.assertEqual(self.activate()["reason"], "runtime_unusable")
        self.assertEqual((candidate / "important").read_text(), "keep me")
        self.assertEqual(self.act._pointer_at(backup), self.act.pointer())

    def test_crash_before_the_rename_recovers_to_not_switched(self):
        before = self.old_state()
        with self.crash("before"), self.assertRaises(_Crash):
            self.activate()
        self.assertEqual(self.act.record(ACT)["state"], "switching")
        self.assert_old_untouched(before)
        first = self.act.recover(ACT)
        self.assertEqual((first["state"], first["reason"]), ("failed", "not_switched"))
        self.assertEqual(self.act.recover(ACT), first)
        self.assert_old_untouched(before)

    def test_crash_after_the_rename_recovers_to_active_only_with_trusted_inputs_and_a_good_runtime(self):
        with self.crash("after"), self.assertRaises(_Crash):
            self.activate()
        self.assertEqual(self.act.recover(ACT)["state"], "switching")  # nothing trusted supplied: no guess
        sync, save = ra.sync_directory, self.act._save
        synced = []
        def note_sync(folder):
            sync(folder)
            synced.append(folder)
        def check_save(record):
            if record["state"] == "active":
                self.assertIn(self.act.root, synced)
            return save(record)
        with patch.object(ra, "sync_directory", side_effect=note_sync), patch.object(self.act, "_save", side_effect=check_save):
            recovered = self.act.recover(ACT, self.inputs)
        self.assertEqual(recovered["state"], "active")
        self.assertEqual(self.act.recover(ACT, self.inputs), recovered)
        self.assertTrue(load_training_setup(self.act.active).recipes)

    def test_a_candidate_damaged_after_the_rename_is_unknown_and_nothing_is_rolled_back(self):
        with self.crash("after"), self.assertRaises(_Crash):
            self.activate()
        pointer = self.act.pointer()
        self.tamper()
        recovered = self.act.recover(ACT, self.inputs)
        self.assertEqual((recovered["state"], recovered["reason"]), ("unknown", "payload_corrupt"))
        self.assertEqual(self.act.pointer(), pointer)

    def test_a_pointer_changed_by_someone_else_is_unknown_and_left_alone(self):
        with self.crash("after"), self.assertRaises(_Crash):
            self.activate()
        os.symlink("releases/external", self.act.root / ".third-party")
        os.replace(self.act.root / ".third-party", self.act.active)
        pointer = self.act.pointer()
        recovered = self.act.recover(ACT, self.inputs)
        self.assertEqual((recovered["state"], recovered["reason"]), ("unknown", "pointer_changed"))
        self.assertEqual(self.act.pointer(), pointer)

    def test_an_activation_that_stopped_before_the_switch_is_failed_interrupted(self):
        with patch.object(ra, "load_training_setup", side_effect=_Crash), self.assertRaises(_Crash):
            self.activate()
        self.assertEqual(self.act.record(ACT)["state"], "verifying")
        self.assertEqual(self.act.recover(ACT)["reason"], "interrupted")
        self.assertEqual(self.act.pointer()[0], "releases/r1")
