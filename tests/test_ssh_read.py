"""Exercise the remote read path: journal frames and verified artifact retrieval. Fixtures only.

The agent half is the real `serve_request` over a real `LocalAttemptHost` journal in a temporary
scratch folder. The controller half is the real `SshAttemptJournal`. The only fake is the
transport between them, which runs the agent in process and can damage what it returns.
No SSH, network, process launch or GPU is involved.
"""

import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_ssh_input_transfer import PAYLOADS, RECIPE, TRAIN, VALIDATION
from test_ssh_worker import frame

from modelforge import ssh_agent, ssh_read_contract as contract, ssh_worker
from modelforge.attempt_preparation import prepare_attempt
from modelforge.dataset_contracts import ArtifactRef
from modelforge.job_ledger import AttemptOwner
from modelforge.ssh_agent import serve_request
from modelforge.ssh_attempt_observer import SshAttemptObserver
from modelforge.ssh_read_client import SshAttemptJournal, _read_cancel, exchange_spooled
from modelforge.ssh_worker import (
    SshIdentityError, SshProtocolError, SshTimedOut, SshUnavailable, SshWorkerConfig, SshWorkerError,
    SshWorkerTransport, _decode,
)
from modelforge.training_contracts import (
    ArtifactFile, CheckpointManifest, DatasetVersionRef, LogLine, ModelArtifactManifest, ModelRecipe, SftRequest,
    resolve_sft_request,
)
from modelforge.worker_protocol import (
    JOURNAL, SPEC, AttemptSpec, CheckpointReported, ModelSaved, PreflightReported, WorkerMessage,
)

HOST_ID = "scratch-agent"
ATTEMPT = "att_a1"
RUN = "run_a"
FENCE = "fence-1"
FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "fixtures" / "training"
REPORT = b"preflight ok\n"


def rewrite(data, edit=None, **changes):
    """Re-encode a response with a consistent header around an edited body, as a forger would."""
    header, start = contract.split_header(data)
    body = data[start:]
    if edit is not None:
        body = edit(body)
        header = header | {"body_bytes": len(body), "body_sha256": contract.body_digest(body),
                           "count": body.count(b"\n")}
    return contract.encode_header(header | changes) + body


class SshReadTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.folder = self.scratch / "attempts" / ATTEMPT
        recipe = ModelRecipe.model_validate_json(RECIPE.read_bytes())
        request = SftRequest(
            schema_version=1, method="sft_lora", recipe=recipe.ref, acknowledge_unverified_recipe=True,
            train_dataset=DatasetVersionRef(dataset_id="dataset", version_id="train",
                                            manifest=ArtifactRef.from_bytes(b"train manifest")),
            validation_dataset=DatasetVersionRef(dataset_id="dataset", version_id="validation",
                                                 manifest=ArtifactRef.from_bytes(b"validation manifest")),
        )
        self.spec = AttemptSpec(
            schema_version=1, run_id=RUN, attempt_id=ATTEMPT, fence=FENCE,
            config=resolve_sft_request(request, {recipe.recipe_id: recipe}),
            train=(ArtifactFile(path=TRAIN, artifact=ArtifactRef.from_bytes(PAYLOADS[TRAIN])),),
            validation=(ArtifactFile(path=VALIDATION, artifact=ArtifactRef.from_bytes(PAYLOADS[VALIDATION])),),
        )
        self.digest = ArtifactRef.from_bytes(self.spec.encode()).sha256
        prepare_attempt(self.scratch, self.spec.encode(), input_version=1,
                        inputs={name: io.BytesIO(data) for name, data in PAYLOADS.items()})
        self.config = SshWorkerConfig(
            "worker.example", "trainer", self.root / "known_hosts", self.root / "identity", HOST_ID,
        )
        self.messages = []
        self.calls = []
        self.spools = []
        self.tamper = None
        self.fail = None
        self.authorize = self.allow

    # ==================== Fixtures ====================

    def allow(self, attempt_id, fence):
        return self.digest if (attempt_id, fence) == (ATTEMPT, FENCE) else None

    def transport(self, argv, request, timeout, limit):
        """Run the agent in process. A nonzero status is a failed SSH session, as with the real exit code."""
        self.calls.append((argv, request, timeout, limit))
        if self.fail is not None:
            raise self.fail
        status, output = self.serve_frame(request, authorize=self.authorize)
        if status != 0:
            raise SshUnavailable("SSH worker session failed")
        if len(output) > limit:
            raise SshProtocolError("SSH worker response exceeded its limit")
        spool = io.BytesIO(output if self.tamper is None else self.tamper(output))
        self.spools.append(spool)
        return spool

    def serve_frame(self, packet, *, authorize):
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=HOST_ID, scratch_root=self.scratch, authorize=authorize,
            )
        return status, output.getvalue()

    def serve(self, request, *, authorize="default"):
        packet = frame(json.dumps(request, separators=(",", ":")).encode())
        return self.serve_frame(packet, authorize=self.allow if authorize == "default" else authorize)

    def client(self, **binding):
        binding = {"attempt_id": ATTEMPT, "fence": FENCE, "spec_sha256": self.digest} | binding
        return SshAttemptJournal(self.config, transport=self.transport, **binding)

    def message(self, number, body, **fields):
        return WorkerMessage(
            schema_version=1, attempt_id=fields.get("attempt_id", ATTEMPT), fence=fields.get("fence", FENCE),
            number=number, at=datetime(2026, 1, 2, tzinfo=UTC), body=body,
        )

    def write_journal(self, partial=b""):
        path = self.folder / JOURNAL
        path.write_bytes(b"".join(m.model_dump_json().encode() + b"\n" for m in self.messages) + partial)
        os.chmod(path, 0o600)

    def add(self, body, **fields):
        self.messages.append(self.message(len(self.messages) + 1, body, **fields))
        self.write_journal()
        return self.messages[-1]

    def log(self, count=1):
        for index in range(count):
            self.add(LogLine(type="log", stream="stdout", text=f"line {len(self.messages) + 1} {index}"))

    def put_outbox(self, folder, name, data):
        path = self.folder / "outbox" / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, 0o600)
        return ArtifactFile(path=name, artifact=ArtifactRef.from_bytes(data))

    def report(self):
        file = self.put_outbox("", "preflight.json", REPORT)
        self.add(PreflightReported(report=file))
        return file

    def manifest(self, name, model, folder):
        raw = json.loads((FIXTURES / name).read_text())
        data = {}
        for entry in raw["files"]:
            # One empty file covers zero-length retrieval.
            content = b"" if entry["path"] == "chat_template.jinja" else f"{folder} {entry['path']}".encode()
            file = self.put_outbox(folder, entry["path"], content)
            entry["artifact"] = file.artifact.model_dump()
            data[entry["path"]] = (file, content)
        return model.model_validate_json(json.dumps(raw)), data

    def save_model(self):
        manifest, files = self.manifest("model-artifact.json", ModelArtifactManifest, "model")
        saved = self.put_outbox("", "model.manifest.json", manifest.model_dump_json().encode())
        self.add(ModelSaved(manifest=saved))
        return saved, files

    def save_checkpoint(self):
        manifest, files = self.manifest("checkpoint-weights-only.json", CheckpointManifest, "checkpoints/96")
        saved = self.put_outbox("", "checkpoint-96.manifest.json", manifest.model_dump_json().encode())
        self.add(CheckpointReported(manifest=saved))
        return saved, files

    def artifact_request(self, folder, path, data, **changes):
        ref = ArtifactRef.from_bytes(data)
        return contract.artifact_request(
            HOST_ID, ATTEMPT, FENCE, self.digest, folder=folder, path=path, size_bytes=ref.size_bytes,
            sha256=ref.sha256,
        ) | changes

    def assertRefused(self, request, **options):
        status, output = self.serve(request, **options)
        self.assertNotEqual(status, 0, request)
        self.assertEqual(output, b"", request)

    def tree(self):
        return sorted((str(path.relative_to(self.scratch)), path.stat().st_mtime_ns) for path in self.scratch.rglob("*"))

    # ==================== Journal ====================

    def test_reads_complete_messages_by_saved_cursor(self):
        self.log(5)
        journal = self.client()
        self.assertEqual([m.number for m in journal.read_messages(ATTEMPT, 2)], [3, 4, 5])
        # The identity of each message survives the transfer exactly.
        self.assertEqual([m.key for m in journal.read_messages(ATTEMPT, 2)], [m.key for m in self.messages[2:]])
        self.assertEqual(list(journal.read_messages(ATTEMPT, 5)), [])
        self.assertEqual(list(journal.read_messages(ATTEMPT, 99)), [])
        self.log()
        # A fresh client, as after a restart, resumes from the saved number alone.
        self.assertEqual([m.number for m in self.client().read_messages(ATTEMPT, 5)], [6])
        self.assertEqual([m.number for m in self.client().read_messages(ATTEMPT, 0)], [1, 2, 3, 4, 5, 6])

    def test_missing_journal_is_empty_and_an_unfinished_last_line_is_never_sent(self):
        self.assertEqual(list(self.client().read_messages(ATTEMPT, 0)), [])
        self.log(2)
        self.write_journal(partial=b'{"schema_version":1,"attempt')
        self.assertEqual([m.number for m in self.client().read_messages(ATTEMPT, 0)], [1, 2])

    def test_responses_carry_a_fixed_bounded_number_of_whole_messages(self):
        self.log(5)
        with patch.object(contract, "MAX_JOURNAL_MESSAGES", 2):
            numbers = [m.number for m in self.client().read_messages(ATTEMPT, 0)]
        self.assertEqual(numbers, [1, 2, 3, 4, 5])
        self.assertEqual([_decode(call[1])["after"] for call in self.calls], [0, 2, 4])
        for _argv, _request, _timeout, limit in self.calls:
            self.assertEqual(limit, contract.HEADER_LIMIT + contract.MAX_JOURNAL_BYTES)

    def test_a_message_too_large_for_one_response_is_refused_not_split(self):
        self.log(2)
        with patch.object(contract, "MAX_JOURNAL_BYTES", 50):
            with self.assertRaises(SshUnavailable):
                list(self.client().read_messages(ATTEMPT, 0))
            status, output = self.serve(contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0))
        self.assertEqual((status, output), (2, b""))

    def test_the_binding_and_cursor_are_checked_before_any_call(self):
        self.log()
        journal = self.client()
        for after in (-1, True, 2**31, "0", 1.0):
            with self.subTest(after=after), self.assertRaises(ValueError):
                list(journal.read_messages(ATTEMPT, after))
        with self.assertRaises(ValueError):
            list(journal.read_messages("other-attempt", 0))
        self.assertEqual(self.calls, [])

    def test_every_call_uses_the_pinned_fixed_command_and_no_request_command(self):
        self.report()
        journal = self.client()
        list(journal.read_messages(ATTEMPT, 0))
        journal.open_output_file(ATTEMPT, ArtifactFile(path="preflight.json", artifact=ArtifactRef.from_bytes(REPORT))).close()
        self.assertEqual(len(self.calls), 2)
        for argv, request, _timeout, _limit in self.calls:
            self.assertEqual(argv, SshWorkerTransport(self.config)._argv())
            self.assertEqual(argv[-1], "modelforge-agent")
            fields = _decode(request)
            self.assertFalse({"command", "argv", "offset", "range", "start", "end"} & fields.keys())

    # ==================== Authorization ====================

    def test_requires_the_exact_attempt_fence_and_independent_digest(self):
        self.report()
        before = self.tree()
        cases = {
            "no authorizer": {"authorize": None},
            "authorizer refuses": {"authorize": lambda *_: None},
            "authorizer disagrees": {"authorize": lambda *_: "0" * 64},
            "authorizer fails": {"authorize": lambda *_: (_ for _ in ()).throw(RuntimeError("store down"))},
        }
        for name, options in cases.items():
            with self.subTest(name):
                self.assertRefused(contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0), **options)
                self.assertRefused(self.artifact_request("", "preflight.json", REPORT), **options)
        for name, binding in {
            "digest": {"spec_sha256": "0" * 64}, "fence": {"fence": "other-fence"},
            "attempt": {"attempt_id": "other-attempt"},
        }.items():
            with self.subTest(name), self.assertRaises(SshUnavailable):
                list(self.client(**binding).read_messages(binding.get("attempt_id", ATTEMPT), 0))
        self.assertEqual(self.tree(), before)

    def test_the_stored_spec_must_hash_to_the_authorized_digest(self):
        self.log()
        (self.folder / SPEC).write_bytes(self.spec.model_copy(update={"run_id": "other-run"}).encode())
        self.assertRefused(contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0))
        (self.folder / SPEC).write_bytes(self.spec.encode())
        self.assertEqual(self.serve(contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0))[0], 0)

    def test_an_unpublished_attempt_and_a_receive_draft_cannot_be_read(self):
        self.log()
        request = contract.journal_request(HOST_ID, "att_zz", FENCE, self.digest, 0)
        self.assertRefused(request, authorize=lambda *_: self.digest)
        draft = self.scratch / "attempts" / ".att_zz.receive"
        draft.mkdir(mode=0o700)
        (draft / SPEC).write_bytes(self.spec.encode())
        os.chmod(draft / SPEC, 0o600)
        self.assertRefused(request, authorize=lambda *_: self.digest)

    def test_requests_cannot_carry_commands_ranges_or_other_fields(self):
        self.report()
        journal = contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0)
        artifact = self.artifact_request("", "preflight.json", REPORT)
        extras = ({"command": ["/bin/sh"]}, {"offset": 5}, {"range": "0-10"}, {"path": "/tmp/x"}, {"argv": []})
        for extra in extras:
            with self.subTest(extra=extra):
                self.assertRefused(journal | extra)
                self.assertRefused(artifact | extra)
        for name in ("after", "spec_sha256"):
            self.assertRefused({k: v for k, v in journal.items() if k != name})
        for name in ("folder", "path", "size_bytes", "sha256"):
            self.assertRefused({k: v for k, v in artifact.items() if k != name})
        self.assertRefused(journal | {"host_id": "other-agent"})

    def test_production_entry_point_serves_no_reads(self):
        self.report()
        argv = ["modelforge-agent", "--host-id", HOST_ID, "--scratch-root", str(self.scratch)]
        for request in (contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0),
                        self.artifact_request("", "preflight.json", REPORT)):
            with (
                patch.object(ssh_agent.sys, "argv", argv),
                patch.dict(os.environ, {"SSH_ORIGINAL_COMMAND": argv[0]}),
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
            self.assertEqual(output.getvalue(), b"")

    def test_reads_are_not_advertised_and_change_nothing(self):
        self.assertEqual(ssh_worker._CAPABILITIES, ("probe", "request_stop"))
        self.report()
        self.save_model()
        before = self.tree()
        journal = self.client()
        list(journal.read_messages(ATTEMPT, 0))
        journal.open_output_file(ATTEMPT, ArtifactFile(path="preflight.json", artifact=ArtifactRef.from_bytes(REPORT))).close()
        self.assertEqual(self.tree(), before)

    def test_a_journal_for_another_attempt_or_with_bad_records_is_refused_whole(self):
        self.log(2)
        request = contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0)
        self.add(LogLine(type="log", stream="stdout", text="foreign"), fence="other-fence")
        self.assertRefused(request)
        self.messages.pop()
        self.write_journal()
        self.assertEqual(self.serve(request)[0], 0)
        # Out of order numbering.
        self.messages.append(self.message(5, LogLine(type="log", stream="stdout", text="gap")))
        self.write_journal()
        self.assertRefused(request)
        self.messages.pop()
        # A file path that escapes the outbox can't even be parsed.
        good = self.message(3, PreflightReported(report=ArtifactFile(path="x.json", artifact=ArtifactRef.from_bytes(b""))))
        line = good.model_dump_json().replace("x.json", "../spec.json").encode() + b"\n"
        self.write_journal()
        with (self.folder / JOURNAL).open("ab") as stream:
            stream.write(line)
        self.assertRefused(request)
        self.assertRefused(self.artifact_request("", "spec.json", self.spec.encode()))

    def test_a_linked_journal_is_refused(self):
        self.log()
        (self.folder / JOURNAL).rename(self.folder / "real-journal")
        (self.folder / JOURNAL).symlink_to(self.folder / "real-journal")
        self.assertRefused(contract.journal_request(HOST_ID, ATTEMPT, FENCE, self.digest, 0))

    def test_the_observer_accepts_the_journal_client(self):
        observer = SshAttemptObserver(
            AttemptOwner(RUN, ATTEMPT, FENCE), SshWorkerTransport(self.config), journal=self.client(),
        )
        self.log(2)
        self.assertEqual([m.number for m in observer.journal.read_messages(ATTEMPT, 1)], [2])

    # ==================== Tampered and interrupted journal reads ====================

    def test_tampered_or_interrupted_journal_responses_yield_nothing(self):
        self.log(3)
        journal = self.client()
        cases = {
            "truncated": lambda d: d[:-5],
            "trailing bytes": lambda d: d + b"x",
            "empty": lambda d: b"",
            "flipped": lambda d: d[:-3] + bytes([d[-3] ^ 1]) + d[-2:],
            "dropped message, consistent digest": lambda d: rewrite(d, lambda b: b"".join(b.splitlines(True)[::2])),
            "other attempt, consistent digest": lambda d: rewrite(
                d, lambda b: b.replace(b'"attempt_id":"att_a1"', b'"attempt_id":"att_zz"', 1)),
            "not canonical, consistent digest": lambda d: rewrite(
                d, lambda b: b.replace(b'"number":1,', b'"number": 1,', 1)),
            "half a message": lambda d: rewrite(d, lambda b: b[:-20]),
            "different cursor echoed": lambda d: rewrite(d, after=1),
            "claims more with nothing": lambda d: rewrite(d, lambda b: b"", more=True),
            "count beyond the bound": lambda d: rewrite(d, count=contract.MAX_JOURNAL_MESSAGES + 1),
            "wrong agent": lambda d: rewrite(d, host_id="other-agent"),
            "extra field": lambda d: rewrite(d, extra=1),
        }
        for name, tamper in cases.items():
            with self.subTest(name):
                self.tamper = tamper
                with self.assertRaises(SshWorkerError):
                    list(journal.read_messages(ATTEMPT, 0))
        self.tamper = None
        self.fail = SshTimedOut("Lost reply")
        with self.assertRaises(SshTimedOut):
            list(journal.read_messages(ATTEMPT, 0))
        self.fail = None
        self.assertEqual([m.number for m in journal.read_messages(ATTEMPT, 0)], [1, 2, 3])

    def test_a_wrong_agent_in_a_response_is_an_identity_failure(self):
        self.log()
        self.tamper = lambda d: rewrite(d, host_id="other-agent")
        with self.assertRaises(SshIdentityError):
            list(self.client().read_messages(ATTEMPT, 0))

    # ==================== Artifacts ====================

    def test_whole_files_named_by_journal_messages_are_retrieved_and_verified(self):
        report = self.report()
        model_manifest, model_files = self.save_model()
        checkpoint_manifest, checkpoint_files = self.save_checkpoint()
        journal = self.client()
        retrievals = [("", report, REPORT), ("", model_manifest, None), ("", checkpoint_manifest, None)]
        retrievals += [("model", file, data) for file, data in model_files.values()]
        retrievals += [("checkpoints/96", file, data) for file, data in checkpoint_files.values()]
        for folder, file, expected in retrievals:
            with self.subTest(folder=folder, path=file.path):
                if expected is None:
                    expected = (self.folder / "outbox" / file.path).read_bytes()
                with journal.open_output_file(ATTEMPT, file, folder) as stream:
                    self.assertEqual(stream.read(), expected)
        # The same file can be read as many times as the controller asks, always whole.
        with journal.open_output_file(ATTEMPT, report) as stream:
            self.assertEqual(stream.read(4), REPORT[:4])
            self.assertEqual(stream.read(), REPORT[4:])
        self.assertTrue(any(file.artifact.size_bytes == 0 for file, _ in model_files.values()))
        for _argv, request, _timeout, _limit in self.calls:
            self.assertNotIn(_decode(request)["operation"], ("probe", "request_stop", "launch"))

    def test_only_files_named_by_validated_journal_messages_can_be_read(self):
        self.report()
        _saved, model_files = self.save_model()
        _saved, checkpoint_files = self.save_checkpoint()
        secret = self.put_outbox("", "secret.txt", b"private example data")
        self.put_outbox("model", "unlisted.bin", b"not in the manifest")
        # Named files work, then the refusals below are all for the same kind of request.
        self.assertEqual(self.serve(self.artifact_request("", "preflight.json", REPORT))[0], 0)

        _file, model_config_data = model_files["adapter_config.json"]
        _file, checkpoint_config_data = checkpoint_files["adapter_config.json"]
        refused = {
            "unnamed outbox file": self.artifact_request("", "secret.txt", b"private example data"),
            "unlisted file in model": self.artifact_request("model", "unlisted.bin", b"not in the manifest"),
            "spec": self.artifact_request("", "spec.json", self.spec.encode()),
            "journal": self.artifact_request("", "journal.jsonl", (self.folder / JOURNAL).read_bytes()),
            "worker log": self.artifact_request("", "worker.log", b""),
            "input file": self.artifact_request("", "inputs/train/0.jsonl", PAYLOADS[TRAIN]),
            "model file in the outbox root": self.artifact_request("", "adapter_config.json", model_config_data),
            "checkpoint file in model": self.artifact_request("model", "adapter_config.json", checkpoint_config_data),
            "model file in a checkpoint": self.artifact_request("checkpoints/96", "adapter_config.json", model_config_data),
            "checkpoint file in another step": self.artifact_request("checkpoints/95", "adapter_config.json", checkpoint_config_data),
            "right path, other bytes": self.artifact_request("", "preflight.json", b"other"),
            "right bytes, other size": self.artifact_request("", "preflight.json", REPORT, size_bytes=len(REPORT) + 1),
        }
        for name, request in refused.items():
            with self.subTest(name):
                self.assertRefused(request)
        for name, folder, path in (
            ("parent path", "", "../spec.json"), ("absolute", "", "/etc/passwd"), ("dot segment", "model", "a/../b"),
            ("dot", "", "./preflight.json"), ("empty", "", ""), ("double slash", "", "a//b"),
            ("backslash", "", "a\\b"), ("folder escape", "../outbox", "preflight.json"),
            ("folder slash", "model/", "adapter_config.json"), ("step zero", "checkpoints/0", "adapter_config.json"),
            ("step padded", "checkpoints/096", "adapter_config.json"), ("nested", "checkpoints/96/x", "a"),
            ("folder is the attempt", "inputs", "train/0.jsonl"),
        ):
            with self.subTest(name):
                self.assertRefused(self.artifact_request("", "preflight.json", REPORT) | {"folder": folder, "path": path})
        for name, changes in (("bool size", {"size_bytes": True}), ("negative size", {"size_bytes": -1}),
                              ("huge size", {"size_bytes": contract.MAX_ARTIFACT_BYTES + 1}),
                              ("upper digest", {"sha256": "A" * 64}), ("long path", {"path": "a" * 600})):
            with self.subTest(name):
                self.assertRefused(self.artifact_request("", "preflight.json", REPORT) | changes)
        # Client-side validation stops path tricks before any call.
        journal = self.client()
        before = len(self.calls)
        for folder, path in (("../x", "a"), ("", "a/../b"), ("", "/abs")):
            with self.subTest(folder=folder, path=path), self.assertRaises(ValueError):
                journal.open_output_file(ATTEMPT, ArtifactFile.model_construct(path=path, artifact=secret.artifact), folder)
        with self.assertRaises(SshUnavailable):
            journal.open_output_file(ATTEMPT, secret)
        self.assertEqual(len(self.calls), before + 1)

    def test_a_manifest_that_changed_after_it_was_journaled_names_nothing(self):
        _saved, files = self.save_model()
        file, data = files["adapter_config.json"]
        request = self.artifact_request("model", "adapter_config.json", data)
        self.assertEqual(self.serve(request)[0], 0)
        (self.folder / "outbox" / "model.manifest.json").write_bytes(b'{"files":[]}')
        self.assertRefused(request)

    def test_a_manifest_for_another_attempt_or_run_names_nothing(self):
        raw = json.loads((FIXTURES / "model-artifact.json").read_text())
        for field, value in (("attempt_id", "att_zz"), ("run_id", "run_zz")):
            with self.subTest(field):
                self.messages.clear()
                data = {}
                for entry in raw["files"]:
                    file = self.put_outbox("model", entry["path"], entry["path"].encode())
                    entry["artifact"] = file.artifact.model_dump()
                    data[entry["path"]] = entry["path"].encode()
                manifest = ModelArtifactManifest.model_validate_json(json.dumps(raw | {field: value}))
                saved = self.put_outbox("", "model.manifest.json", manifest.model_dump_json().encode())
                self.add(ModelSaved(manifest=saved))
                self.assertRefused(self.artifact_request("model", "adapter_config.json", data["adapter_config.json"]))

    def test_unsafe_or_changed_outbox_files_are_not_sent(self):
        self.report()
        request = self.artifact_request("", "preflight.json", REPORT)
        path = self.folder / "outbox" / "preflight.json"
        self.assertEqual(self.serve(request)[0], 0)

        extra = self.folder / "hardlink"
        os.link(path, extra)
        self.assertRefused(request)
        extra.unlink()
        self.assertEqual(self.serve(request)[0], 0)

        path.write_bytes(REPORT + b"more")
        self.assertRefused(request)
        path.write_bytes(REPORT[:-1])
        self.assertRefused(request)
        # Same size, different bytes: the session fails, so the controller discards whatever arrived.
        path.write_bytes(b"X" * len(REPORT))
        self.assertNotEqual(self.serve(request)[0], 0)
        with self.assertRaises(SshUnavailable):
            self.client().open_output_file(ATTEMPT, ArtifactFile(path="preflight.json", artifact=ArtifactRef.from_bytes(REPORT)))

        path.unlink()
        path.symlink_to(self.folder / SPEC)
        self.assertRefused(request)
        path.unlink()
        self.assertRefused(request)
        # A good file is refused when the outbox itself is a link.
        path.write_bytes(REPORT)
        os.chmod(path, 0o600)
        self.assertEqual(self.serve(request)[0], 0)
        path.parent.rename(self.folder / "elsewhere")
        (self.folder / "outbox").symlink_to(self.folder / "elsewhere")
        self.assertRefused(request)

    # ==================== Tampered and interrupted artifact reads ====================

    def test_tampered_or_interrupted_artifact_transfers_are_never_returned(self):
        report = self.report()
        journal = self.client()
        cases = {
            "truncated": lambda d: d[:-1],
            "header only": lambda d: d[:contract.split_header(d)[1]],
            "trailing byte": lambda d: d + b"x",
            "flipped byte": lambda d: d[:-1] + bytes([d[-1] ^ 1]),
            "empty": lambda d: b"",
            "half a header": lambda d: d[:10],
            "other path echoed": lambda d: rewrite(d, path="other.json"),
            "other folder echoed": lambda d: rewrite(d, folder="model"),
            "other digest echoed": lambda d: rewrite(d, sha256="0" * 64),
            "other size declared": lambda d: rewrite(d, body_bytes=1),
            "wrong agent": lambda d: rewrite(d, host_id="other-agent"),
            "extra field": lambda d: rewrite(d, extra=1),
            "missing field": lambda d: contract.encode_header(
                {k: v for k, v in contract.split_header(d)[0].items() if k != "body_bytes"}) + d[contract.split_header(d)[1]:],
        }
        for name, tamper in cases.items():
            with self.subTest(name):
                self.tamper = tamper
                before = len(self.spools)
                with self.assertRaises(SshWorkerError):
                    journal.open_output_file(ATTEMPT, report)
                # Whatever was received is closed, not handed to anyone.
                self.assertTrue(all(spool.closed for spool in self.spools[before:]))
        self.tamper = None
        self.fail = SshTimedOut("Lost reply")
        with self.assertRaises(SshTimedOut):
            journal.open_output_file(ATTEMPT, report)
        self.fail = None
        with journal.open_output_file(ATTEMPT, report) as stream:
            self.assertEqual(stream.read(), REPORT)

    def test_an_interrupted_transfer_is_repeated_whole_with_no_resume_position(self):
        report = self.report()
        journal = self.client()
        self.tamper = lambda d: d[:-4]
        with self.assertRaises(SshProtocolError):
            journal.open_output_file(ATTEMPT, report)
        self.tamper = None
        with journal.open_output_file(ATTEMPT, report) as stream:
            self.assertEqual(stream.read(), REPORT)
        first, second = self.calls
        self.assertEqual(first[1], second[1])
        self.assertEqual(set(_decode(first[1])), set(contract.ARTIFACT_FIELDS))

    def test_the_artifact_deadline_and_limit_scale_with_the_declared_size_only(self):
        data = b"x" * (3 * 1024 * 1024)
        file = self.put_outbox("", "big.bin", data)
        self.add(PreflightReported(report=file))
        with self.client().open_output_file(ATTEMPT, file) as stream:
            self.assertEqual(stream.read(), data)
        _argv, _request, timeout, limit = self.calls[-1]
        self.assertEqual(limit, contract.HEADER_LIMIT + len(data))
        self.assertAlmostEqual(timeout, self.config.timeout + 48)

    # ==================== Real exchange ====================

    def run_exchange(self, script, *, timeout=5.0, limit=1024, request=b"request"):
        return exchange_spooled([sys.executable, "-I", "-c", script], request, timeout, limit)

    def test_exchange_spools_a_clean_session_and_enforces_its_limits(self):
        with self.run_exchange(
            "import sys; sys.stdout.buffer.write(b'ok:' + sys.stdin.buffer.read())"
        ) as spool:
            self.assertEqual(spool.read(), b"ok:request")
        with self.assertRaises(SshProtocolError):
            self.run_exchange("import sys; sys.stdout.buffer.write(b'x' * 100)", limit=10)
        with self.assertRaises(SshUnavailable):
            self.run_exchange("import sys; sys.stdout.buffer.write(b'partial'); sys.exit(3)")
        with self.assertRaises(SshTimedOut):
            self.run_exchange("import time; time.sleep(30)", timeout=0.5)
        with self.assertRaises(SshUnavailable):
            exchange_spooled([str(self.root / "no-such-ssh")], b"request", 1.0, 10)


class SpoolCancellationTests(TestCase):
    def test_cancel_breaks_a_stalled_transport_and_releases_the_reader(self):
        with TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=1) as pool:
            seen = Path(temp) / "entered"
            cancel = Event()

            def read():
                token = _read_cancel.set(cancel)
                try:
                    return exchange_spooled(
                        [sys.executable, "-c", "from pathlib import Path; import sys,time; "
                         "Path(sys.argv[1]).touch(); time.sleep(20)", str(seen)],
                        b"request", 10, 128,
                    )
                finally:
                    _read_cancel.reset(token)

            pending = pool.submit(read)
            deadline = time.monotonic() + 4
            try:
                while not seen.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(seen.exists())
                self.assertFalse(pending.done())
            finally:
                cancel.set()
            with self.assertRaisesRegex(SshUnavailable, "cancelled"):
                pending.result(timeout=2)
            self.assertEqual(pool.submit(lambda: "next read can run").result(timeout=2), "next read can run")
