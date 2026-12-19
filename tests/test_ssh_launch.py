"""Exercise the worker-side fixed launch operation with a fake process. No SSH, GPU, or real supervisor."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_ssh_input_transfer import ATTEMPT_ID, FENCE, HOST_ID, PAYLOADS, RECIPE, TRAIN, VALIDATION
from test_ssh_worker import frame

from modelforge import local_attempt_host, ssh_agent, ssh_worker
from modelforge.attempt_launch import LAUNCH_INTENT
from modelforge.attempt_preparation import prepare_attempt
from modelforge.dataset_contracts import ArtifactRef
from modelforge.ssh_agent import serve_request
from modelforge.ssh_worker import _decode
from modelforge.training_contracts import (
    ArtifactFile, DatasetVersionRef, ModelRecipe, SftRequest, resolve_sft_request,
)
from modelforge.worker_protocol import KILL, SPEC, STARTED, STOP, AttemptSpec

COMMAND = ("/operator/python", "--stage", "fixed")


class FakeProcess:
    def poll(self):
        return None


class SshLaunchTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.folder = self.scratch / "attempts" / ATTEMPT_ID
        recipe = ModelRecipe.model_validate_json(RECIPE.read_bytes())
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="dataset", version_id="train",
                                            manifest=ArtifactRef.from_bytes(b"train manifest")),
            validation_dataset=DatasetVersionRef(dataset_id="dataset", version_id="validation",
                                                 manifest=ArtifactRef.from_bytes(b"validation manifest")),
        )
        self.spec = AttemptSpec(
            schema_version=1, run_id="run-1", attempt_id=ATTEMPT_ID, fence=FENCE,
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path=TRAIN, artifact=ArtifactRef.from_bytes(PAYLOADS[TRAIN])),),
            validation=(ArtifactFile(path=VALIDATION, artifact=ArtifactRef.from_bytes(PAYLOADS[VALIDATION])),),
        )
        self.digest = ArtifactRef.from_bytes(self.spec.encode()).sha256
        self.spawns = []

    def publish(self):
        prepare_attempt(self.scratch, self.spec.encode(), input_version=1,
                        inputs={name: io.BytesIO(data) for name, data in PAYLOADS.items()})

    def allow(self, attempt_id, fence):
        return self.digest if (attempt_id, fence) == (ATTEMPT_ID, FENCE) else None

    def fake_popen(self, argv, **options):
        self.spawns.append((argv, options))
        if self.start_on_spawn:
            (self.folder / STARTED).write_bytes(b"{}")
        return FakeProcess()

    start_on_spawn = False

    def launch(self, *, authorize="default", operator_command=COMMAND, **fields):
        request = {
            "version": 1, "operation": "launch", "host_id": HOST_ID, "attempt_id": ATTEMPT_ID,
            "fence": FENCE, "spec_sha256": self.digest,
        } | fields
        output = io.BytesIO()
        with TemporaryFile() as source, patch.object(local_attempt_host.subprocess, "Popen", self.fake_popen):
            source.write(frame(json.dumps(request, separators=(",", ":")).encode()))
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=HOST_ID, scratch_root=self.scratch,
                authorize=self.allow if authorize == "default" else authorize, launch_command=operator_command,
            )
        return status, output.getvalue()

    def test_launch_starts_one_fixed_supervisor_and_acknowledges(self):
        self.publish()
        status, response = self.launch()
        self.assertEqual(status, 0)
        self.assertEqual(_decode(response)["launched"], True)
        self.assertEqual(len(self.spawns), 1)
        argv, options = self.spawns[0]
        self.assertEqual(argv, [
            COMMAND[0], "-P", "-m", "modelforge.sft_supervisor", str(self.folder), self.digest, *COMMAND[1:],
        ])
        self.assertTrue(options["start_new_session"])
        self.assertTrue((self.folder / LAUNCH_INTENT).is_file())

    def test_client_lost_ack_retry_is_bound_to_the_same_launch(self):
        self.publish()
        self.start_on_spawn = True
        client = ssh_worker.SshWorkerTransport(ssh_worker.SshWorkerConfig(
            "worker.example", "trainer", self.root / "known_hosts", self.root / "identity", HOST_ID,
        ))
        seen = []

        def exchange(_argv, request, _timeout):
            decoded = _decode(request)
            seen.append(decoded)
            status, reply = self.launch(**decoded)
            self.assertEqual(status, 0)
            if len(seen) == 1:
                raise ssh_worker.SshTimedOut("Lost reply")
            return reply

        with patch.object(ssh_worker, "_exchange", side_effect=exchange):
            with self.assertRaises(ssh_worker.SshTimedOut):
                client.launch(ATTEMPT_ID, fence=FENCE, spec_sha256=self.digest)
            client.launch(ATTEMPT_ID, fence=FENCE, spec_sha256=self.digest)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(len(self.spawns), 1)

    def test_disabled_unless_authorizer_and_operator_command_are_both_wired(self):
        self.publish()
        before = sorted(os.listdir(self.folder))
        for kwargs in ({"authorize": None}, {"operator_command": None}, {"operator_command": ()}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.launch(**kwargs), (2, b""))
        self.assertEqual(self.spawns, [])
        self.assertEqual(sorted(os.listdir(self.folder)), before)

    def test_production_entry_point_never_launches(self):
        self.publish()
        argv = ["modelforge-agent", "--host-id", HOST_ID, "--scratch-root", str(self.scratch)]
        request = {"version": 1, "operation": "launch", "host_id": HOST_ID, "attempt_id": ATTEMPT_ID,
                   "fence": FENCE, "spec_sha256": self.digest}
        with (
            patch.object(ssh_agent.sys, "argv", argv),
            patch.dict(os.environ, {"SSH_ORIGINAL_COMMAND": argv[0]}),
            patch.object(local_attempt_host.subprocess, "Popen", self.fake_popen),
            TemporaryFile() as source,
        ):
            source.write(frame(json.dumps(request).encode()))
            source.seek(0)
            output = io.BytesIO()
            with (
                patch.object(ssh_agent.sys, "stdin", source),
                patch.object(ssh_agent.sys, "stdout", SimpleNamespace(buffer=output)),
            ):
                self.assertEqual(ssh_agent.main(), 2)
        self.assertEqual((self.spawns, output.getvalue()), ([], b""))

    def test_cli_grant_binds_one_attempt_and_uses_the_operator_stage(self):
        self.publish()
        grant, stage = self.root / "grant.json", self.root / "stage.py"
        grant.write_text(json.dumps({"attempt_id": ATTEMPT_ID, "fence": FENCE, "spec_sha256": self.digest}))
        grant.chmod(0o600)
        stage.write_text("# trusted rehearsal stage\n")
        argv = ["modelforge-agent", "--host-id", HOST_ID, "--scratch-root", str(self.scratch),
                "--launch-grant", str(grant), "--sft-stage", str(stage)]

        def invoke(**changes):
            request = {"version": 1, "operation": "launch", "host_id": HOST_ID, "attempt_id": ATTEMPT_ID,
                       "fence": FENCE, "spec_sha256": self.digest} | changes
            with TemporaryFile() as source:
                source.write(frame(json.dumps(request).encode()))
                source.seek(0)
                output = io.BytesIO()
                with (patch.object(ssh_agent.sys, "argv", argv), patch.dict(os.environ, {"SSH_ORIGINAL_COMMAND": argv[0]}),
                      patch.object(ssh_agent.sys, "stdin", source),
                      patch.object(ssh_agent.sys, "stdout", SimpleNamespace(buffer=output)),
                      patch.object(local_attempt_host.subprocess, "Popen", self.fake_popen)):
                    return ssh_agent.main(), output.getvalue()

        self.assertEqual(invoke(fence="not-granted"), (2, b""))
        grant.chmod(0o644)
        self.assertEqual(invoke(), (2, b""))
        grant.chmod(0o600)
        self.assertFalse(self.spawns)
        status, reply = invoke()
        self.assertEqual(status, 0)
        self.assertEqual(_decode(reply)["spec_sha256"], self.digest)
        (spawn,) = self.spawns
        self.assertEqual(spawn[0][-3:], [ssh_agent.sys.executable, "-P", str(stage)])

    def test_authorization_must_agree_exactly_on_digest_attempt_and_fence(self):
        self.publish()
        other = "0" * 64
        cases = (
            {"authorize": lambda *_: None},
            {"authorize": lambda *_: other},
            {"authorize": lambda *_: (_ for _ in ()).throw(RuntimeError("store down"))},
            {"spec_sha256": other},
            {"spec_sha256": self.digest.upper()},
            {"spec_sha256": 7},
            {"fence": "other-fence"},
            {"attempt_id": "other-attempt"},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                status, response = self.launch(**fields)
                self.assertNotEqual(status, 0)
                self.assertEqual(response, b"")
        self.assertEqual(self.spawns, [])

    def test_requests_cannot_carry_a_command_or_runtime_path(self):
        self.publish()
        for fields in ({"command": ["/bin/sh"]}, {"path": "/tmp/x"}, {"python": "/usr/bin/python3"}, {"argv": []}):
            with self.subTest(fields=fields):
                status, response = self.launch(**fields)
                self.assertNotEqual(status, 0)
                self.assertEqual(response, b"")
        self.assertEqual(self.spawns, [])

    def test_requires_a_published_spec(self):
        self.assertNotEqual(self.launch()[0], 0)
        # A receive draft is not a published attempt.
        draft = self.scratch / "attempts" / f".{ATTEMPT_ID}.receive"
        draft.mkdir(mode=0o700)
        (draft / SPEC).write_bytes(self.spec.encode())
        os.chmod(draft / SPEC, 0o600)
        self.assertNotEqual(self.launch()[0], 0)
        self.assertEqual(self.spawns, [])

    def test_stored_spec_must_match_the_independent_digest(self):
        self.publish()
        stored = self.folder / SPEC
        stored.write_bytes(self.spec.model_copy(update={"run_id": "other-run"}).encode())
        self.assertNotEqual(self.launch()[0], 0)
        self.assertEqual(self.spawns, [])

    def test_a_retry_after_a_lost_ack_acknowledges_without_a_second_spawn(self):
        self.publish()
        self.start_on_spawn = True
        self.assertEqual(self.launch()[0], 0)
        status, response = self.launch()
        self.assertEqual(status, 0)
        self.assertEqual(_decode(response)["launched"], True)
        self.assertEqual(len(self.spawns), 1)

    def test_intent_without_a_recorded_start_is_ambiguous_and_never_relaunches(self):
        self.publish()
        self.assertEqual(self.launch()[0], 0)
        # The supervisor has not recorded a start yet, or it died before doing so.
        for _ in range(2):
            self.assertEqual(self.launch(), (2, b""))
        self.assertEqual(len(self.spawns), 1)

    def test_a_failed_spawn_leaves_intent_and_refuses_retries(self):
        self.publish()

        def failing(argv, **options):
            self.spawns.append((argv, options))
            raise OSError("spawn failed")

        self.fake_popen = failing
        for _ in range(2):
            status, response = self.launch()
            self.assertEqual(status, 0)
            self.assertIs(_decode(response)["launched"], False)
            self.assertEqual(_decode(response)["spec_sha256"], self.digest)
        self.assertTrue((self.folder / LAUNCH_INTENT).exists())
        self.assertEqual(len(self.spawns), 1)

    def test_stop_or_kill_requests_prevent_launch(self):
        self.publish()
        for name in (STOP, KILL):
            with self.subTest(name=name):
                (self.folder / name).write_bytes(b"")
                os.chmod(self.folder / name, 0o600)
                self.assertEqual(self.launch(), (2, b""))
                (self.folder / name).unlink()
        self.assertEqual(self.spawns, [])
        self.assertFalse((self.folder / LAUNCH_INTENT).exists())

    def test_unexpected_input_files_prevent_the_first_launch(self):
        self.publish()
        (self.folder / "inputs" / "train" / "extra.jsonl").write_bytes(b"x")
        self.assertEqual(self.launch(), (2, b""))
        self.assertEqual(self.spawns, [])
        self.assertFalse((self.folder / LAUNCH_INTENT).exists())

    def test_handshake_does_not_advertise_launch(self):
        output = io.BytesIO()
        request = {"version": 1, "operation": "handshake", "host_id": HOST_ID}
        with TemporaryFile() as source:
            source.write(frame(json.dumps(request).encode()))
            source.seek(0)
            self.assertEqual(
                serve_request(source.fileno(), output, host_id=HOST_ID, scratch_root=self.scratch,
                              authorize=self.allow, launch_command=COMMAND), 0)
        self.assertEqual(_decode(output.getvalue())["capabilities"], ["probe", "request_stop"])
