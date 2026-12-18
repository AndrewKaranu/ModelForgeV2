"""Browser Apply preview server boundary (#69). Fake runner, disposable roots: no uv, process, network, package or GPU.

The service is built from operator-supplied `TrustedRelease` only. Linux is faked with `_is_linux` so the tests also run
on a developer's other OS; the platform refusal has its own test.

Rehearsal: uv run --locked python -m unittest discover -s tests -p 'test_runtime_apply_api.py' -v
"""

import ast
import json
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient
from modelforge import runtime_apply_api as rapi
from modelforge.api import create_app
from modelforge.install_job_journal import SUCCEEDED
from modelforge.runtime_apply_api import RuntimeApplyService, TrustedRelease

import test_install_runner as base
import test_runtime_activation as act

BASE = "/api/compute/runtime-apply"
REPO = Path(__file__).resolve().parents[1]


class ApplyApi(TestCase):
    """Reuses the #69 activation fixture by composition, so its own tests are not inherited and run twice."""

    def setUp(self):
        fixture = act.Activation("test_success_switches_to_a_runtime_the_real_interface_accepts")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        patcher = patch.object(rapi, "_is_linux", lambda: True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.release = TrustedRelease(self.source, act.NAME, self.inputs)
        self.service = RuntimeApplyService(self.orch, self.release)
        self.client = TestClient(create_app(runtime_apply=self.service))
        self.before = self.old_state()

    def __getattr__(self, name):  # directories, orchestrator, fake runner, activator and helpers of the shared fixture
        if name == "fixture":
            raise AttributeError(name)
        return getattr(self.fixture, name)

    # -- helpers ---------------------------------------------------------------------------------------------------
    def proposal(self):
        response = self.client.get(BASE)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def consent(self, proposal, **changes):
        keys = ("confirmation_id", "plan_digest", "bundle_digest", "descriptor_sha256")
        return {**{k: proposal[k] for k in keys}, "confirmed": True, "operation": "install", **changes}

    def install(self):
        proposal = self.proposal()
        response = self.client.post(f"{BASE}/install", json=self.consent(proposal))
        self.assertEqual(response.status_code, 200, response.text)
        return proposal, response.json()

    def finish_install(self, proposal):
        job_id = proposal["confirmation_id"]
        self.runner.status = base.exited(0)
        venv = self.state / "runs" / job_id / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text("#!/bin/sh\nexit 0\n")
        (venv / "python").chmod(0o755)
        return self.client.get(f"{BASE}/{job_id}").json()


class DefaultOff(ApplyApi):
    def test_no_route_exists_unless_an_operator_service_is_passed(self):
        app = create_app()
        self.assertEqual([p for p in app.openapi()["paths"] if "runtime-apply" in p], [])
        client = TestClient(app)
        for method, path in (("GET", BASE), ("POST", f"{BASE}/install"), ("POST", f"{BASE}/activate")):
            self.assertIn(client.request(method, path, json={}).status_code, {404, 405})
        self.assertEqual(self.runner.started[0][0], base.A)  # only the fixture's own install; nothing from the app

    def test_a_bad_configuration_refuses_every_route(self):
        other = RuntimeApplyService(self.orch, TrustedRelease(self.source, act.NAME, act.ReleaseInputs(
            self.descriptor, "9" * 64, self.bundle, self.manifest)))  # wrong pin
        wrong_release = RuntimeApplyService(self.orch, TrustedRelease(self.source, "../x", self.inputs))
        with patch.object(rapi, "_is_linux", lambda: False):
            not_linux = RuntimeApplyService(self.orch, self.release)
        for label, service in {"pin": other, "name": wrong_release, "platform": not_linux}.items():
            with self.subTest(label):
                client = TestClient(create_app(runtime_apply=service))
                response = client.get(BASE)
                self.assertEqual((response.status_code, response.json()["code"]), (503, "apply_unavailable"))
                body = self.consent({"confirmation_id": "a" * 32, "plan_digest": "1" * 64, "bundle_digest": "2" * 64, "descriptor_sha256": "3" * 64})
                self.assertEqual(client.post(f"{BASE}/install", json=body).json()["code"], "apply_unavailable")
                self.assertEqual(client.post(f"{BASE}/activate", json={**body, "operation": "activate"}).json()["code"], "apply_unavailable")
        self.assertEqual(len(self.runner.started), 1)

    def test_a_release_whose_bundle_the_orchestrator_does_not_trust_is_unavailable(self):
        orch = base.InstallOrchestrator(self.dir / "other-state", self.runner, base.UV, trusted_bundle_digest="5" * 64)
        client = TestClient(create_app(runtime_apply=RuntimeApplyService(orch, self.release)))
        self.assertEqual(client.get(BASE).status_code, 503)


class Consent(ApplyApi):
    def test_the_proposal_holds_digests_and_a_name_but_no_path_or_command(self):
        proposal = self.proposal()
        text = json.dumps(proposal)
        for forbidden in (str(self.dir), "argv", "venv", "/"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(proposal["release_name"], act.NAME)
        self.assertEqual(proposal["bundle_digest"], act.sha(self.bundle))
        self.assertEqual(proposal["plan_digest"], self.orch.plan_for(proposal["confirmation_id"])[1])

    def test_every_mismatched_value_is_refused_before_anything_is_written(self):
        proposal = self.proposal()
        for field, wrong in (("plan_digest", "1" * 64), ("bundle_digest", "2" * 64), ("descriptor_sha256", "3" * 64)):
            with self.subTest(field):
                response = self.client.post(f"{BASE}/install", json=self.consent(proposal, **{field: wrong}))
                self.assertEqual((response.status_code, response.json()["code"]), (409, "consent_mismatch"))
        # a plan digest from another job ID is the plan for different paths
        other = self.proposal()
        response = self.client.post(f"{BASE}/install", json=self.consent(proposal, plan_digest=other["plan_digest"]))
        self.assertEqual(response.json()["code"], "consent_mismatch")
        self.assertEqual(len(self.runner.started), 1)
        self.assertFalse((self.state / "runs" / proposal["confirmation_id"]).exists())
        self.assert_old_untouched(self.before)

    def test_unconfirmed_extra_or_client_chosen_inputs_are_refused_as_invalid(self):
        proposal = self.proposal()
        for label, body in {
            "not confirmed": self.consent(proposal, confirmed=False),
            "path": {**self.consent(proposal), "source": "/tmp/elsewhere"},
            "argv": {**self.consent(proposal), "argv": ["sh"]},
            "digest pin": {**self.consent(proposal), "descriptor_pin": "0" * 64},
            "short id": self.consent(proposal, confirmation_id="abc"),
        }.items():
            with self.subTest(label):
                self.assertEqual(self.client.post(f"{BASE}/install", json=body).status_code, 422)
        self.assertEqual(self.client.post(f"{BASE}/install", content=b"x" * 2048, headers={"content-type": "application/json"}).status_code, 413)
        headers = {"content-type": "application/json", "content-length": "10"}
        for endpoint in ("install", "activate"):
            with self.subTest(endpoint=endpoint):
                # The actual stream must be bounded even when its declared size is acceptable.
                response = self.client.post(f"{BASE}/{endpoint}", content=b"x" * 2048, headers=headers)
                self.assertEqual(response.status_code, 413)
                response = self.client.post(f"{BASE}/{endpoint}", content=b"{}", headers=headers)
                self.assertEqual(response.status_code, 422)
        self.assertEqual(len(self.runner.started), 1)

    def test_an_install_consent_cannot_activate_a_job_that_did_not_install(self):
        proposal, status = self.install()
        self.assertEqual((status["install"], status["installed"]), ("running", False))
        response = self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate"))
        self.assertEqual((response.status_code, response.json()["code"]), (409, "not_installed"))
        self.assert_old_untouched(self.before)


class Lifecycle(ApplyApi):
    def test_installed_activated_and_gpu_verified_are_distinct_and_the_last_is_never_claimed(self):
        proposal, status = self.install()
        job_id = proposal["confirmation_id"]
        self.assertEqual(self.runner.started[-1][0], job_id)
        self.assertEqual(self.orch.journal.get(job_id).bundle_digest, act.sha(self.bundle))
        self.assertEqual((status["installed"], status["activated"], status["activation"]), (False, False, "not_started"))

        status = self.finish_install(proposal)
        self.assertEqual((status["install"], status["installed"], status["activated"]), (SUCCEEDED, True, False))
        self.assertEqual(self.act.pointer()[0], "releases/r1")  # installed is not activated

        response = self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate"))
        self.assertEqual(response.status_code, 200, response.text)
        status = response.json()
        self.assertEqual((status["installed"], status["activation"], status["activated"]), (True, "active", True))
        self.assertEqual(self.act.pointer()[0], f"runtimes/{act.NAME}")
        for state in (status, self.client.get(f"{BASE}/{job_id}").json()):
            self.assertEqual((state["gpu_verification"], state["takes_effect"]), ("not_verified", "after_controller_restart"))

    def test_install_confirmation_cannot_be_replayed_on_activation(self):
        proposal, _ = self.install()
        self.finish_install(proposal)
        response = self.client.post(f"{BASE}/activate", json=self.consent(proposal))
        self.assertEqual((response.status_code, response.json()["code"]), (409, "consent_mismatch"))
        self.assert_old_untouched(self.before)

    def test_changing_release_descriptor_cannot_reuse_an_install_with_the_same_bundle(self):
        from modelforge.release_binding import encode_descriptor
        from test_runtime_payload_proof import payload_manifest

        proposal, _ = self.install()
        self.finish_install(proposal)
        changed = payload_manifest({**self.members, "sft_stage.py": b"alternate signed stage"}, act.sha(self.bundle))
        descriptor = encode_descriptor(act.sha(self.bundle), act.sha(changed))
        other = TrustedRelease(self.source, act.NAME, act.ReleaseInputs(descriptor, act.sha(descriptor), self.bundle, changed))
        client = TestClient(create_app(runtime_apply=RuntimeApplyService(self.orch, other)))
        self.assertIsNone(client.get(f"{BASE}/recovery").json())
        status = client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate",
                                                                    descriptor_sha256=act.sha(descriptor)))
        self.assertEqual((status.status_code, status.json()["code"]), (409, "consent_mismatch"))
        self.assert_old_untouched(self.before)

    def test_replay_launches_and_activates_nothing_twice(self):
        proposal, first = self.install()
        again = self.client.post(f"{BASE}/install", json=self.consent(proposal)).json()
        self.assertEqual(again, first)
        self.assertEqual([j for j, _ in self.runner.started].count(proposal["confirmation_id"]), 1)
        self.finish_install(proposal)
        one = self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate")).json()
        pointer = self.act.pointer()
        records = sorted(p.name for p in self.act.state.glob("*.json"))
        self.assertEqual(self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate")).json(), one)
        self.assertEqual((self.act.pointer(), sorted(p.name for p in self.act.state.glob("*.json"))), (pointer, records))

    def test_a_failed_install_is_never_activatable(self):
        proposal, _ = self.install()
        self.runner.status = base.exited(3)
        status = self.client.get(f"{BASE}/{proposal['confirmation_id']}").json()
        self.assertEqual((status["install"], status["installed"]), ("failed", False))
        self.assertEqual(self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate")).json()["code"], "not_installed")
        self.assert_old_untouched(self.before)

    def test_a_tampered_release_leaves_the_old_runtime_and_reports_failed_not_activated(self):
        proposal, _ = self.install()
        self.finish_install(proposal)
        self.tamper()
        status = self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate")).json()
        self.assertEqual((status["installed"], status["activation"], status["activation_reason"], status["activated"]),
                         (True, "failed", "payload_corrupt", False))
        self.assert_old_untouched(self.before)

    def test_a_pointer_moved_by_someone_else_is_reported_unknown_not_active(self):
        proposal, _ = self.install()
        self.finish_install(proposal)
        self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate"))
        os.symlink("releases/external", self.act.root / ".third")
        os.replace(self.act.root / ".third", self.act.active)
        status = self.client.get(f"{BASE}/{proposal['confirmation_id']}").json()
        self.assertEqual((status["activation"], status["activated"]), ("unknown", False))

    def _check_final_journal_failure(self, *, after_replace, initial_activation=False):
        from modelforge import runtime_activation as ra

        proposal, _ = self.install()
        self.finish_install(proposal)
        job_id = proposal["confirmation_id"]
        activator = self.service.activator
        activation_id = rapi.activation_id_for(job_id, proposal["descriptor_sha256"])
        if initial_activation:
            activator.active.unlink()
        before = activator.pointer()
        save, sync = activator._save, ra.sync_directory

        def save_final(record):
            if record["state"] == "active":
                self.assertNotEqual(activator.pointer(), before)
                raise OSError("synthetic failure before final journal rename")
            return save(record)

        def sync_final(folder):
            if folder == activator.state and activator.record(activation_id)["state"] == "active":
                self.assertNotEqual(activator.pointer(), before)
                raise OSError("synthetic failure after final journal rename")
            return sync(folder)

        fault = (patch.object(ra, "sync_directory", side_effect=sync_final) if after_replace
                 else patch.object(activator, "_save", side_effect=save_final))
        with fault:
            response = self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate"))
        self.assertEqual(response.status_code, 200, response.text)
        status = response.json()
        self.assertEqual((status["installed"], status["activation"], status["activation_reason"], status["activated"]),
                         (True, "unknown", "journal_uncertain", False))
        self.assertEqual(activator.pointer()[0], f"runtimes/{act.NAME}")
        backup = activator.root / f".active.rollback.{activation_id}"
        self.assertEqual(activator._pointer_at(backup), before)
        synced = []
        def verify_sync(folder):
            sync(folder)
            synced.append(folder)
        with patch.object(ra, "sync_directory", side_effect=verify_sync):
            settled = self.client.get(f"{BASE}/{job_id}")
        self.assertEqual(settled.status_code, 200, settled.text)
        self.assertEqual((settled.json()["activation"], settled.json()["activated"]), ("active", True))
        self.assertIn(activator.root, synced)
        self.assertIn(activator.state, synced)
        self.assertFalse(os.path.lexists(backup))

    def test_final_activation_write_before_record_rename_reports_uncertainty_then_recovers(self):
        self._check_final_journal_failure(after_replace=False)

    def test_final_activation_write_after_record_rename_reports_uncertainty_then_recovers(self):
        self._check_final_journal_failure(after_replace=True)

    def test_first_activation_recovers_apparently_active_record_without_a_backup(self):
        self._check_final_journal_failure(after_replace=True, initial_activation=True)

    def test_recreated_same_target_pointer_is_not_active(self):
        proposal, _ = self.install()
        self.finish_install(proposal)
        self.assertTrue(self.client.post(f"{BASE}/activate", json=self.consent(proposal, operation="activate")).json()["activated"])
        activator = self.service.activator
        target, inode = activator.pointer()
        other = activator.root / ".different-inode"
        other.symlink_to(target)
        os.replace(other, activator.active)
        self.assertNotEqual(activator.pointer()[1], inode)
        status = self.client.get(f"{BASE}/{proposal['confirmation_id']}").json()
        self.assertEqual((status["activation"], status["activation_reason"], status["activated"]),
                         ("unknown", "pointer_changed", False))

    def test_a_second_install_is_refused_while_one_is_running(self):
        self.install()
        other = self.proposal()
        response = self.client.post(f"{BASE}/install", json=self.consent(other))
        self.assertEqual((response.status_code, response.json()["code"]), (409, "busy"))

    def test_an_unknown_job_is_not_found_and_invents_no_state(self):
        self.assertEqual(self.client.get(f"{BASE}/{'e' * 32}").status_code, 404)
        self.assertEqual(self.client.get(f"{BASE}/not-an-id").status_code, 422)


class Recovery(ApplyApi):
    def test_running_and_installed_job_reopen_with_original_consent_and_no_activation(self):
        recovery = f"{BASE}/recovery"
        self.assertIsNone(self.client.get(recovery).json())
        proposal, _ = self.install()
        newer_unconfirmed = self.proposal()
        self.assertNotEqual(newer_unconfirmed["confirmation_id"], proposal["confirmation_id"])
        restarted = TestClient(create_app(runtime_apply=RuntimeApplyService(self.orch, self.release)))
        response = restarted.get(recovery)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["proposal"], proposal)
        self.assertEqual(response.json()["status"]["install"], "running")
        self.finish_install(proposal)
        state = restarted.get(recovery).json()
        self.assertEqual(state["proposal"], proposal)
        self.assertEqual((state["status"]["install"], state["status"]["activation"]), ("succeeded", "not_started"))
        self.assertEqual([job for job, _ in self.runner.started].count(proposal["confirmation_id"]), 1)
        self.assert_old_untouched(self.before)

    def test_durable_consent_can_retry_after_failure_before_journal_creation(self):
        proposal = self.proposal()
        identifier = proposal["confirmation_id"]
        with patch.object(self.orch, "start", side_effect=OSError):
            response = self.client.post(f"{BASE}/install", json=self.consent(proposal))
        self.assertEqual(response.json()["code"], "install_refused")
        recovered = self.client.get(f"{BASE}/recovery").json()
        self.assertEqual(recovered["proposal"], proposal)
        self.assertEqual(recovered["status"]["install"], "pending")
        self.assertEqual(self.client.get(f"{BASE}/{identifier}").json(), recovered["status"])
        self.assertNotIn(identifier, [job for job, _ in self.runner.started])
        again = self.client.post(f"{BASE}/install", json=self.consent(proposal))
        self.assertEqual(again.json()["confirmation_id"], identifier)
        self.assertEqual(again.json()["install"], "running")
        self.assertEqual([job for job, _ in self.runner.started].count(identifier), 1)
        self.assert_old_untouched(self.before)

    def test_pending_job_with_prior_launch_intent_is_failed_and_never_relaunched(self):
        proposal = self.proposal()
        consent = rapi.ApplyConsent.model_validate(self.consent(proposal))
        identifier = proposal["confirmation_id"]
        self.service._record_consent(consent)
        self.orch.journal.confirm(identifier, consent.plan_digest, consent.bundle_digest)
        self.orch._intent(identifier).write_text("interrupted before durable running state")
        recovered = self.client.get(f"{BASE}/recovery").json()
        self.assertEqual(recovered["status"]["install"], "failed")
        repeated = self.client.post(f"{BASE}/install", json=self.consent(proposal))
        self.assertEqual(repeated.json()["install"], "failed")
        self.assertNotIn(identifier, [job for job, _ in self.runner.started])

    def test_orphaned_launch_intent_is_not_displayed_as_retryable_pending(self):
        proposal = self.proposal()
        identifier = proposal["confirmation_id"]
        self.service._record_consent(rapi.ApplyConsent.model_validate(self.consent(proposal)))
        self.orch._intent(identifier).write_text("journal is missing but a launch was authorized")
        self.assertEqual(self.client.get(f"{BASE}/recovery").json()["code"], "recovery_unavailable")
        self.assertEqual(self.client.get(f"{BASE}/{identifier}").json()["code"], "recovery_unavailable")
        self.assertNotIn(identifier, [job for job, _ in self.runner.started])

    def test_corrupt_or_capped_recovery_is_not_reported_as_no_saved_install(self):
        proposal, _ = self.install()
        with patch.object(rapi, "_MAX_RECOVERY_ENTRIES", 0):
            self.assertEqual(self.client.get(f"{BASE}/recovery").json()["code"], "recovery_unavailable")
        saved = self.state / "apply-consents" / f"{proposal['confirmation_id']}.json"
        saved.unlink()
        saved.symlink_to("missing")
        self.assertEqual(self.client.get(f"{BASE}/recovery").status_code, 503)
        self.assertEqual(self.client.get(f"{BASE}/{proposal['confirmation_id']}").status_code, 503)

    def test_running_install_takes_priority_over_newer_saved_pending_consent(self):
        running, _ = self.install()
        pending = self.proposal()
        self.service._record_consent(rapi.ApplyConsent.model_validate(self.consent(pending)))
        self.assertEqual(self.client.get(f"{BASE}/recovery").json()["proposal"], running)
        self.finish_install(running)
        self.assertEqual(self.client.get(f"{BASE}/recovery").json()["proposal"], pending)


class Boundary(ApplyApi):
    def test_the_module_starts_no_process_and_the_default_app_and_its_contract_are_unchanged(self):
        source = (REPO / "packages" / "modelforge" / "runtime_apply_api.py").read_text()
        imported = {a.name.split(".")[0] for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import) for a in n.names}
        imported |= {(n.module or "").split(".")[0] for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and not n.level}
        self.assertFalse(imported & {"subprocess", "socket", "urllib", "http", "multiprocessing", "requests", "shutil"})
        default = create_app(compute=None).openapi()["paths"]
        self.assertFalse([p for p in default if "runtime-apply" in p])
        self.assertTrue([p for p in self.client.app.openapi()["paths"] if "runtime-apply" in p])
