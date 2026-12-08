"""The install job identity journal: fixture roots only. No installer, process, network or real data directory."""

import ast
import os
import stat
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modelforge import install_job_journal as journal_module
from modelforge.install_job_journal import (
    CANCELLED, FAILED, PENDING, RUNNING, SUCCEEDED, ConfirmationMismatch, CorruptRecord, IllegalTransition,
    InstallJobJournal, InvalidInput, UnknownJob,
)

A, B = "a" * 32, "b" * 32
PLAN, PLAN2 = "1" * 64, "2" * 64
BUNDLE, BUNDLE2 = "3" * 64, "4" * 64


class JournalTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "journal"

    def journal(self):
        return InstallJobJournal(self.root)

    def test_confirm_creates_pending_private_record(self):
        job = self.journal().confirm(A, PLAN, BUNDLE)
        self.assertEqual((job.job_id, job.state, job.revision), (A, PENDING, 1))
        record = self.root / "jobs" / f"{A}.json"
        self.assertEqual(stat.S_IMODE(record.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.root / "jobs").stat().st_mode), 0o700)
        self.assertEqual([p.name for p in (self.root / "jobs").iterdir()], [record.name])

    def test_duplicate_confirmation_returns_same_record(self):
        journal = self.journal()
        self.assertEqual(journal.confirm(A, PLAN, BUNDLE), journal.confirm(A, PLAN, BUNDLE))

    def test_replay_across_restart_and_terminal_states(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        journal.transition(A, RUNNING)
        restarted = self.journal()
        self.assertEqual(restarted.confirm(A, PLAN, BUNDLE).state, RUNNING)
        restarted.transition(A, FAILED)
        again = self.journal().confirm(A, PLAN, BUNDLE)
        self.assertEqual((again.state, again.revision), (FAILED, 3))

    def test_mismatched_inputs_refused_and_record_unchanged(self):
        journal = self.journal()
        original = journal.confirm(A, PLAN, BUNDLE)
        for plan, bundle in ((PLAN2, BUNDLE), (PLAN, BUNDLE2), (PLAN2, BUNDLE2)):
            with self.assertRaises(ConfirmationMismatch):
                journal.confirm(A, plan, bundle)
        self.assertEqual(journal.get(A), original)

    def test_mismatch_refused_after_terminal(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        journal.cancel(A)
        with self.assertRaises(ConfirmationMismatch):
            journal.confirm(A, PLAN2, BUNDLE)
        self.assertEqual(journal.get(A).state, CANCELLED)

    def test_new_confirmation_after_terminal_is_a_new_job(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        journal.cancel(A)
        second = journal.confirm(B, PLAN, BUNDLE)
        self.assertEqual((second.job_id, second.state), (B, PENDING))
        self.assertEqual(journal.get(A).state, CANCELLED)

    def test_invalid_inputs(self):
        journal = self.journal()
        for bad in ("", "A" * 32, "a" * 31, "a" * 33, "../" + "a" * 29, None):
            with self.assertRaises(InvalidInput):
                journal.confirm(bad, PLAN, BUNDLE)
        for bad in ("x", "1" * 63, "G" * 64):
            with self.assertRaises(InvalidInput):
                journal.confirm(A, bad, BUNDLE)
            with self.assertRaises(InvalidInput):
                journal.confirm(A, PLAN, bad)
        self.assertEqual(list((self.root / "jobs").iterdir()), [])

    def test_transitions_target_exact_job_only(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        journal.confirm(B, PLAN, BUNDLE)
        journal.transition(A, RUNNING)
        with self.assertRaises(IllegalTransition):
            journal.cancel(A)
        self.assertEqual(journal.get(A).state, RUNNING)
        journal.transition(A, CANCELLED)  # runner has confirmed exit
        self.assertEqual(journal.get(A).state, CANCELLED)
        self.assertEqual(journal.get(B).state, PENDING)
        with self.assertRaises(UnknownJob):
            journal.cancel("c" * 32)
        with self.assertRaises(InvalidInput):
            journal.cancel(A[:8])

    def test_state_machine(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        with self.assertRaises(IllegalTransition):
            journal.transition(A, SUCCEEDED)
        with self.assertRaises(IllegalTransition):
            journal.transition(A, PENDING)
        with self.assertRaises(InvalidInput):
            journal.transition(A, "applied")
        journal.transition(A, RUNNING)
        self.assertEqual(journal.transition(A, SUCCEEDED).revision, 3)
        for state in (RUNNING, FAILED, CANCELLED, SUCCEEDED):
            with self.assertRaises(IllegalTransition):
                journal.transition(A, state)
        with self.assertRaises(IllegalTransition):
            journal.cancel(A)

    def test_corrupt_or_misnamed_record_is_refused(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        (self.root / "jobs" / f"{B}.json").write_bytes((self.root / "jobs" / f"{A}.json").read_bytes())
        with self.assertRaises(CorruptRecord):
            journal.get(B)
        with self.assertRaises(CorruptRecord):
            journal.confirm(B, PLAN, BUNDLE)
        (self.root / "jobs" / f"{A}.json").write_text("{not json")
        with self.assertRaises(CorruptRecord):
            journal.get(A)

    def test_symlinked_record_is_not_followed(self):
        journal = self.journal()
        target = Path(self.temp.name) / "outside.json"
        target.write_text("{}")
        os.symlink(target, self.root / "jobs" / f"{A}.json")
        with self.assertRaises(OSError):
            journal.get(A)
        self.assertEqual(target.read_text(), "{}")

    def test_concurrent_same_confirmation_makes_one_record(self):
        results, errors = [], []
        barrier = threading.Barrier(8)

        def run():
            try:
                barrier.wait()
                results.append(InstallJobJournal(self.root).confirm(A, PLAN, BUNDLE))
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        threads = [threading.Thread(target=run) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(set(results)), 1)
        self.assertEqual([p.name for p in (self.root / "jobs").iterdir()], [f"{A}.json"])

    def test_concurrent_conflicting_confirmations_have_one_winner(self):
        outcomes = []
        barrier = threading.Barrier(6)

        def run(index):
            barrier.wait()
            plan = PLAN if index % 2 == 0 else PLAN2
            try:
                outcomes.append(InstallJobJournal(self.root).confirm(A, plan, BUNDLE))
            except ConfirmationMismatch as error:
                outcomes.append(error)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        winners = {job.plan_hash for job in outcomes if not isinstance(job, Exception)}
        self.assertEqual(len(winners), 1)
        self.assertEqual(self.journal().get(A).plan_hash, winners.pop())

    def test_concurrent_cancel_and_start_yield_one_consistent_end(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        outcomes = []
        barrier = threading.Barrier(2)

        def move(state):
            barrier.wait()
            try:
                outcomes.append(InstallJobJournal(self.root).transition(A, state).state)
            except IllegalTransition:
                outcomes.append("refused")

        threads = [threading.Thread(target=move, args=(s,)) for s in (RUNNING, CANCELLED)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        final = journal.get(A)
        self.assertIn(final.state, (RUNNING, CANCELLED))
        self.assertEqual(final.revision, 1 + sum(1 for o in outcomes if o != "refused"))

    def test_no_leftover_drafts(self):
        journal = self.journal()
        journal.confirm(A, PLAN, BUNDLE)
        journal.transition(A, RUNNING)
        self.assertEqual([p.name for p in (self.root / "jobs").iterdir()], [f"{A}.json"])


class NoApplyPath(TestCase):
    def test_public_surface_has_no_apply_or_execution(self):
        names = {n for n in dir(InstallJobJournal) if not n.startswith("_")}
        self.assertEqual(names, {"confirm", "get", "transition", "cancel"})
        for name in dir(journal_module):
            self.assertNotRegex(name.lower(), r"apply|install_runtime|execute|spawn|popen|run_install")

    def test_module_imports_no_process_or_network_machinery(self):
        source = Path(journal_module.__file__).read_text()
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertFalse(imported & {"subprocess", "socket", "http", "urllib", "asyncio", "multiprocessing", "shutil"})
        self.assertNotIn("release_bundle", source)
