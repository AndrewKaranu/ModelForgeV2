"""Exercise bounded worker-side preparation framing with synthetic streams and local pipes."""

import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_ssh_worker import frame

from modelforge import ssh_agent
from modelforge.attempt_preparation import _input_layout, prepare_attempt
from modelforge.dataset_contracts import ArtifactRef
from modelforge.ssh_agent import serve_request
from modelforge.ssh_worker import _MAX_PAYLOAD, _decode
from modelforge.training_contracts import (
    ArtifactFile, DatasetVersionRef, ModelRecipe, SftRequest, resolve_sft_request,
)
from modelforge.worker_protocol import SPEC, START_CHECKPOINT, AttemptSpec

HOST_ID = "scratch-agent"
ATTEMPT_ID = "attempt-1"
FENCE = "fence-1"
TRAIN = "inputs/train/0.jsonl"
VALIDATION = "inputs/validation/0.jsonl"
PAYLOADS = {TRAIN: b"train fixture\n", VALIDATION: b""}
RECIPE = Path(__file__).resolve().parents[1] / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json"
MIB = 1024**2
PIPE_TIMEOUT = 5.0

# Test-only wire agent: one fresh local process serves exactly one frame over a pipe.
# The authorizer is independent of scratch and only vouches for the exact attempt, fence,
# and digest supplied by this test. It never enables preparation in the production agent.
PIPE_CHILD = """\
import sys
from pathlib import Path

from modelforge.ssh_agent import serve_request

host_id, scratch_root, attempt_id, fence, digest = sys.argv[1:6]

def authorize(candidate_attempt, candidate_fence):
    if (candidate_attempt, candidate_fence) == (attempt_id, fence):
        return digest
    return None

raise SystemExit(serve_request(
    sys.stdin.fileno(), sys.stdout.buffer, host_id=host_id,
    scratch_root=Path(scratch_root), authorize=authorize,
))
"""


class SshInputTransferTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.attempts = self.scratch / "attempts"
        self.final = self.attempts / ATTEMPT_ID
        self.draft = self.attempts / f".{ATTEMPT_ID}.receive"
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
        self.spec_sha256 = ArtifactRef.from_bytes(self.spec.encode()).sha256

    def allow(self, attempt_id, fence):
        if (attempt_id, fence) == (ATTEMPT_ID, FENCE):
            return self.spec_sha256
        return None

    def request(self, operation, **fields):
        return {
            "version": 1, "operation": operation, "host_id": HOST_ID,
            "attempt_id": ATTEMPT_ID, "fence": FENCE,
        } | fields

    def packet(self, request, payload=b""):
        return frame(json.dumps(request, separators=(",", ":")).encode("utf-8")) + payload

    def serve(self, packet, *, authorize, unread=b""):
        output = io.BytesIO()
        with TemporaryFile() as source:
            source.write(packet)
            source.seek(0)
            status = serve_request(
                source.fileno(), output, host_id=HOST_ID, scratch_root=self.scratch, authorize=authorize,
            )
            if unread:
                self.assertEqual(source.read(), unread)
        return status, output.getvalue()

    def spec_request(self, spec_json=None):
        spec_json = self.spec.encode() if spec_json is None else spec_json
        ref = ArtifactRef.from_bytes(spec_json)
        return self.request("put_spec", size_bytes=ref.size_bytes, sha256=ref.sha256)

    def input_request(self, name):
        ref = ArtifactRef.from_bytes(PAYLOADS[name])
        return self.request("put_input", path=name, size_bytes=ref.size_bytes, sha256=ref.sha256)

    def put_spec(self, *, authorize=None, spec_json=None):
        spec_json = self.spec.encode() if spec_json is None else spec_json
        return self.serve(
            self.packet(self.spec_request(spec_json), spec_json),
            authorize=self.allow if authorize is None else authorize,
        )

    def put_input(self, name, *, authorize=None):
        return self.serve(
            self.packet(self.input_request(name), PAYLOADS[name]),
            authorize=self.allow if authorize is None else authorize,
        )

    def publish(self, *, authorize=None, payload=b""):
        return self.serve(
            self.packet(self.request("publish"), payload),
            authorize=self.allow if authorize is None else authorize,
        )

    def snapshot(self, directory):
        return {
            path.relative_to(directory): (path.stat().st_ino, path.stat().st_mtime_ns)
            for path in [directory, *directory.rglob("*")]
        }

    def pipe_request(self, packet, *, discard_ack=False):
        """Serve one frame in a fresh child over local pipes and return its single bounded ack."""
        environment = {
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "packages"), "LC_ALL": "C",
        }
        command = [
            sys.executable, "-c", PIPE_CHILD, HOST_ID, str(self.scratch),
            ATTEMPT_ID, FENCE, self.spec_sha256,
        ]
        completed = subprocess.run(
            command, input=packet, stderr=subprocess.PIPE, env=environment,
            stdout=subprocess.DEVNULL if discard_ack else subprocess.PIPE, timeout=PIPE_TIMEOUT,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", "replace"))
        self.assertEqual(completed.stderr, b"")
        if discard_ack:
            return None
        self.assertLessEqual(len(completed.stdout) - 4, _MAX_PAYLOAD)
        return _decode(completed.stdout)

    def test_local_pipe_child_roundtrip_retries_a_discarded_ack_and_replays_idempotently(self):
        spec_json = self.spec.encode()
        spec_request = self.spec_request(spec_json)
        spec_ack = spec_request | {"stored": True}
        self.assertEqual(self.pipe_request(self.packet(spec_request, spec_json)), spec_ack)

        # The first acknowledgment is discarded by the OS; the same request then succeeds.
        self.assertIsNone(self.pipe_request(self.packet(spec_request, spec_json), discard_ack=True))
        self.assertEqual(self.pipe_request(self.packet(spec_request, spec_json)), spec_ack)

        input_acks = {}
        for name, payload in PAYLOADS.items():
            request = self.input_request(name)
            expected = {key: value for key, value in request.items() if key != "path"} | {"stored": True}
            self.assertEqual(self.pipe_request(self.packet(request, payload)), expected)
            input_acks[name] = (request, payload, expected)

        publish_request = self.request("publish")
        publish_ack = publish_request | {"published": True}
        self.assertIsNone(self.pipe_request(self.packet(publish_request), discard_ack=True))
        self.assertEqual(self.pipe_request(self.packet(publish_request)), publish_ack)

        self.assertFalse(self.draft.exists())
        self.assertEqual(
            {
                path.relative_to(self.final).as_posix(): path.read_bytes()
                for path in self.final.rglob("*") if path.is_file()
            },
            {SPEC: spec_json, TRAIN: PAYLOADS[TRAIN], VALIDATION: PAYLOADS[VALIDATION]},
        )
        before = self.snapshot(self.final)

        # Every request is replayed through its own new child and leaves the tree untouched.
        self.assertEqual(self.pipe_request(self.packet(spec_request, spec_json)), spec_ack)
        for request, payload, expected in input_acks.values():
            self.assertEqual(self.pipe_request(self.packet(request, payload)), expected)
        self.assertEqual(self.pipe_request(self.packet(publish_request)), publish_ack)
        self.assertEqual(self.snapshot(self.final), before)
        self.assertFalse(self.draft.exists())

    def test_put_spec_inputs_and_publish_produce_the_declared_tree(self):
        calls = []

        def authorize(attempt_id, fence):
            calls.append((attempt_id, fence))
            return self.allow(attempt_id, fence)

        spec_json = self.spec.encode()
        spec_request = self.spec_request(spec_json)
        status, response = self.serve(self.packet(spec_request, spec_json), authorize=authorize)
        self.assertEqual(status, 0)
        self.assertEqual(_decode(response), spec_request | {"stored": True})
        self.assertFalse(self.final.exists())

        for name, payload in PAYLOADS.items():
            request = self.input_request(name)
            status, response = self.serve(self.packet(request, payload), authorize=authorize)
            self.assertEqual(status, 0)
            self.assertEqual(
                _decode(response), {k: v for k, v in request.items() if k != "path"} | {"stored": True},
            )
            self.assertFalse(self.final.exists())

        request = self.request("publish")
        status, response = self.serve(self.packet(request), authorize=authorize)
        self.assertEqual(status, 0)
        self.assertEqual(_decode(response), request | {"published": True})

        self.assertFalse(self.draft.exists())
        self.assertEqual((self.final / SPEC).read_bytes(), spec_json)
        self.assertEqual(
            {path.relative_to(self.final).as_posix() for path in self.final.rglob("*") if path.is_file()},
            {SPEC, *PAYLOADS},
        )
        for name, payload in PAYLOADS.items():
            self.assertEqual((self.final / name).read_bytes(), payload)
        for entry in (self.final, *self.final.rglob("*")):
            self.assertEqual(stat.S_IMODE(entry.stat().st_mode), 0o700 if entry.is_dir() else 0o600)
        self.assertEqual(calls, [(ATTEMPT_ID, FENCE)] * 4)
        # The local publication path shares the same exact layout and bytes.
        self.assertEqual(
            prepare_attempt(self.scratch, spec_json, input_version=1,
                            inputs={name: io.BytesIO(data) for name, data in PAYLOADS.items()}),
            self.final,
        )

    def test_put_input_acknowledgment_fits_the_frame_at_a_unicode_path_boundary(self):
        # A declared input may use 16 path components of 255 UTF-8 bytes each. JSON escaping
        # expands non-ASCII characters, so this legal path brings the request to the frame
        # limit. A full echo would then add "stored" and exceed the response limit.
        component = "a" * 234 + "€" * 7
        path = "/".join(("inputs", *((component,) * 14)))
        payload = b"unicode payload\n"
        ref = ArtifactRef.from_bytes(payload)
        spec = self.spec.model_copy(update={"train": (ArtifactFile(path=path, artifact=ref),)})
        self.assertIn(path, _input_layout(spec)[0])
        self.assertTrue(all(len(part.encode("utf-8")) <= 255 for part in path.split("/")))
        spec_sha256 = ArtifactRef.from_bytes(spec.encode()).sha256
        request = self.request("put_input", path=path, size_bytes=ref.size_bytes, sha256=ref.sha256)
        request_json = json.dumps(request, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(request_json), _MAX_PAYLOAD)
        self.assertGreater(
            len(json.dumps(request | {"stored": True}, separators=(",", ":")).encode("utf-8")),
            _MAX_PAYLOAD,
        )

        calls = []

        class RecordingReceiver:
            def __init__(self, scratch_root, *, attempt_id, fence, spec_sha256):
                calls.append(("init", scratch_root, attempt_id, fence, spec_sha256))

            def put_input(self, declared, source, *, size_bytes, sha256):
                calls.append((declared, source.read(), size_bytes, sha256))

        with patch.object(ssh_agent, "AttemptInputReceiver", RecordingReceiver):
            status, response = self.serve(
                self.packet(request, payload), authorize=lambda *_: spec_sha256,
            )

        self.assertEqual(status, 0)
        self.assertEqual(calls, [
            ("init", self.scratch, ATTEMPT_ID, FENCE, spec_sha256),
            (path, payload, ref.size_bytes, ref.sha256),
        ])
        acknowledgment = _decode(response)
        self.assertEqual(acknowledgment, {
            "version": 1, "operation": "put_input", "host_id": HOST_ID,
            "attempt_id": ATTEMPT_ID, "fence": FENCE, "stored": True,
            "size_bytes": ref.size_bytes, "sha256": ref.sha256,
        })
        self.assertNotIn("path", acknowledgment)
        self.assertNotIn(path.encode("utf-8"), response)
        self.assertLessEqual(len(response) - 4, _MAX_PAYLOAD)

    def test_preparation_is_denied_by_default_and_by_an_injected_authorizer(self):
        spec_json = self.spec.encode()
        packet = self.packet(self.spec_request(), spec_json)
        self.assertEqual(self.serve(packet, authorize=None, unread=spec_json), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

        calls = []

        def deny(attempt_id, fence):
            calls.append((attempt_id, fence))
            return None

        self.assertEqual(self.serve(packet, authorize=deny, unread=spec_json), (2, b""))
        self.assertEqual(calls, [(ATTEMPT_ID, FENCE)])
        self.assertEqual(list(self.scratch.iterdir()), [])

        def broken(attempt_id, fence):
            raise RuntimeError("authorization store unavailable")

        self.assertEqual(self.serve(packet, authorize=broken, unread=spec_json), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_invalid_authorization_digests_are_refused(self):
        spec_json = self.spec.encode()
        packet = self.packet(self.spec_request(), spec_json)
        for invalid in (True, False, "", "x" * 64, "A" * 64, "0" * 63):
            with self.subTest(invalid=invalid):
                self.assertEqual(
                    self.serve(packet, authorize=lambda *_: invalid, unread=spec_json), (2, b""),
                )
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_exact_attempt_and_fence_are_required_before_reading_the_payload(self):
        spec_json = self.spec.encode()
        for fields in ({"attempt_id": "other-attempt"}, {"fence": "other-fence"}):
            with self.subTest(fields=fields):
                packet = self.packet(self.spec_request() | fields, spec_json)
                self.assertEqual(self.serve(packet, authorize=self.allow, unread=spec_json), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_authorized_spec_bytes_must_also_match_attempt_and_fence(self):
        other = self.spec.model_copy(update={"fence": "other-fence"}).encode()
        digest = ArtifactRef.from_bytes(other).sha256
        self.assertEqual(self.put_spec(spec_json=other, authorize=lambda *_: digest), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_put_spec_requires_the_independent_digest_before_reading_payload(self):
        other = self.spec.model_copy(update={"run_id": "other-run"}).encode()
        packet = self.packet(self.spec_request(other), other)
        self.assertEqual(self.serve(packet, authorize=self.allow, unread=other), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.put_spec()[0], 0)

    def test_later_operations_verify_the_stored_spec_against_the_authorized_digest(self):
        self.assertEqual(self.put_spec()[0], 0)
        stored = self.draft / SPEC
        spec_json = stored.read_bytes()
        changed = self.spec.model_copy(update={"run_id": "other-run"}).encode()
        stored.write_bytes(changed)
        payload = PAYLOADS[TRAIN]
        packet = self.packet(self.input_request(TRAIN), payload)
        self.assertEqual(self.serve(packet, authorize=self.allow, unread=payload), (2, b""))
        self.assertFalse((self.draft / TRAIN).exists())

        stored.write_bytes(spec_json)
        for name in PAYLOADS:
            self.assertEqual(self.put_input(name)[0], 0)
        stored.write_bytes(changed)
        self.assertEqual(self.publish(), (2, b""))
        self.assertFalse(self.final.exists())
        self.assertEqual(stored.read_bytes(), changed)
        stored.write_bytes(spec_json)
        self.assertEqual(self.publish()[0], 0)

    def test_header_bounds_and_unknown_operations_have_no_side_effects(self):
        spec_json = self.spec.encode()
        good = self.spec_request(spec_json)
        cases = [
            ("wrong host", self.packet(good | {"host_id": "other"}, spec_json), 1),
            ("missing digest", self.packet({k: v for k, v in good.items() if k != "sha256"}, spec_json), 1),
            ("extra field", self.packet(good | {"destination": "/tmp/elsewhere"}, spec_json), 1),
            ("oversized frame", frame(b"{}", length=4097), 1),
            ("bad version", self.packet(good | {"version": True}, spec_json), 1),
            ("invalid digest", self.packet(good | {"sha256": "A" * 64}, spec_json), 2),
            ("boolean size", self.packet(good | {"size_bytes": True}, spec_json), 2),
            ("empty spec", self.packet(good | {"size_bytes": 0}, spec_json), 2),
            ("oversized spec", self.packet(good | {"size_bytes": MIB + 1}, spec_json), 2),
            ("read", self.packet(self.request("read"), b""), 1),
            ("launch", self.packet(self.request("launch"), b""), 1),
            ("discard", self.packet(self.request("discard_inputs"), b""), 1),
        ]
        for name, packet, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(self.serve(packet, authorize=self.allow), (expected, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_input_request_bounds_are_checked_before_the_payload_is_read(self):
        self.assertEqual(self.put_spec()[0], 0)
        good = self.input_request(TRAIN)
        payload = PAYLOADS[TRAIN]
        cases = [
            good | {"size_bytes": 16 * MIB + 1},
            good | {"size_bytes": -1},
            good | {"size_bytes": True},
            good | {"sha256": "not-a-digest"},
        ]
        for request in cases:
            with self.subTest(request=request):
                self.assertEqual(
                    self.serve(self.packet(request, payload), authorize=self.allow, unread=payload), (2, b""),
                )
                self.assertFalse((self.draft / TRAIN).exists())

    def test_payload_must_be_exact_and_end_at_eof(self):
        spec_json = self.spec.encode()
        request = self.spec_request(spec_json)
        for name, payload in (
            ("truncated", spec_json[:-1]),
            ("trailing", spec_json + b"x"),
            ("same size wrong bytes", b"x" * len(spec_json)),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    self.serve(self.packet(request, payload), authorize=self.allow), (2, b""),
                )
                self.assertFalse(self.draft.exists())
                self.assertFalse(self.final.exists())
        self.assertEqual(self.serve(self.packet(request, spec_json), authorize=self.allow)[0], 0)
        self.assertEqual((self.draft / SPEC).read_bytes(), spec_json)

        self.assertEqual(self.put_input(TRAIN)[0], 0)
        good = ArtifactRef.from_bytes(PAYLOADS[TRAIN])
        for name, payload in (
            ("truncated", PAYLOADS[TRAIN][:-1]),
            ("trailing", PAYLOADS[TRAIN] + b"x"),
            ("same size wrong bytes", b"x" * good.size_bytes),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    self.serve(self.packet(self.input_request(TRAIN), payload), authorize=self.allow),
                    (2, b""),
                )
                self.assertFalse((self.draft / ".incoming").exists())
        self.assertEqual((self.draft / TRAIN).stat().st_size, good.size_bytes)

    def test_undeclared_paths_are_refused_before_any_file_is_written(self):
        self.assertEqual(self.put_spec()[0], 0)
        good = ArtifactRef.from_bytes(PAYLOADS[TRAIN])
        for name in (
            "../outside", str(self.root / "outside"), SPEC,
            f"{START_CHECKPOINT}/adapter_config.json", "inputs/train/extra",
        ):
            with self.subTest(name=name):
                request = self.request(
                    "put_input", path=name, size_bytes=good.size_bytes, sha256=good.sha256,
                )
                self.assertEqual(self.serve(self.packet(request, PAYLOADS[TRAIN]), authorize=self.allow), (2, b""))
        self.assertFalse((self.draft / TRAIN).exists())
        self.assertFalse((self.root / "outside").exists())

    def test_publish_verifies_the_full_tree_and_digests(self):
        self.assertEqual(self.put_spec()[0], 0)
        for name in PAYLOADS:
            self.assertEqual(self.put_input(name)[0], 0)
        stored = self.draft / TRAIN
        original = stored.read_bytes()
        stored.write_bytes(b"x" * len(original))
        self.assertEqual(self.publish()[0], 2)
        self.assertFalse(self.final.exists())
        stored.write_bytes(original)
        extra = self.draft / "extra"
        extra.write_bytes(b"x")
        self.assertEqual(self.publish()[0], 2)
        self.assertFalse(self.final.exists())
        extra.unlink()
        self.assertEqual(self.publish()[0], 0)
        self.assertTrue((self.final / TRAIN).is_file())

    def test_publish_is_frame_only_and_requires_eof(self):
        self.assertEqual(self.put_spec()[0], 0)
        for name in PAYLOADS:
            self.assertEqual(self.put_input(name)[0], 0)
        self.assertEqual(self.publish(payload=b"x")[0], 2)
        self.assertFalse(self.final.exists())
        with patch.object(ssh_agent.time, "monotonic", side_effect=[0.0, 0.0, 4.0, 6.0]):
            self.assertEqual(self.publish(), (2, b""))
        self.assertFalse(self.final.exists())
        self.assertEqual(self.publish()[0], 0)
        self.assertTrue(self.final.is_dir())

    def test_replaying_every_operation_does_not_rewrite_verified_files(self):
        self.assertEqual(self.put_spec()[0], 0)
        for name in PAYLOADS:
            self.assertEqual(self.put_input(name)[0], 0)
        self.assertEqual(self.publish()[0], 0)
        before = self.snapshot(self.final)

        self.assertEqual(self.put_spec()[0], 0)
        for name in PAYLOADS:
            self.assertEqual(self.put_input(name)[0], 0)
        self.assertEqual(self.publish()[0], 0)
        self.assertEqual(self.snapshot(self.final), before)
        self.assertFalse(self.draft.exists())

    def test_payload_deadlines_bound_no_progress_and_total_time(self):
        spec_json = self.spec.encode()
        request = self.spec_request(spec_json)
        partial = self.packet(request, spec_json[:8])
        for name, patch_name, value in (
            ("idle", "_PAYLOAD_IDLE_TIMEOUT", 0.1),
            ("total", "_PAYLOAD_TOTAL_TIMEOUT", 0.1),
        ):
            with self.subTest(name=name), patch.object(ssh_agent, patch_name, value):
                read_fd, write_fd = os.pipe()
                try:
                    os.write(write_fd, partial)
                    output = io.BytesIO()
                    status = serve_request(
                        read_fd, output, host_id=HOST_ID, scratch_root=self.scratch, authorize=self.allow,
                    )
                    self.assertEqual((status, output.getvalue()), (2, b""))
                finally:
                    os.close(read_fd)
                    os.close(write_fd)
                self.assertFalse(self.draft.exists())
                self.assertFalse(self.final.exists())

    def test_total_upload_deadline_includes_frame_and_authorization(self):
        spec_json = self.spec.encode()
        packet = self.packet(self.spec_request(), spec_json)
        with (
            patch.object(ssh_agent, "_PAYLOAD_TOTAL_TIMEOUT", 5),
            patch.object(ssh_agent.time, "monotonic", side_effect=[0.0, 0.0, 4.0, 6.0]),
        ):
            self.assertEqual(self.serve(packet, authorize=self.allow, unread=spec_json), (2, b""))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_forced_command_refuses_preparation_and_advertises_only_probe_and_stop(self):
        argv = ["modelforge-agent", "--host-id", HOST_ID, "--scratch-root", str(self.scratch)]
        handshake = {"version": 1, "operation": "handshake", "host_id": HOST_ID}
        cases = (
            (self.spec_request(), self.spec.encode(), 2),
            (self.input_request(TRAIN), PAYLOADS[TRAIN], 2),
            (self.request("publish"), b"", 2),
            (handshake, b"", 0),
        )
        with (
            patch.object(ssh_agent.sys, "argv", argv),
            patch.dict(os.environ, {"SSH_ORIGINAL_COMMAND": argv[0]}),
            patch.object(ssh_agent, "AttemptInputReceiver") as receiver,
        ):
            for request, payload, expected in cases:
                with self.subTest(operation=request["operation"]), TemporaryFile() as source:
                    source.write(self.packet(request, payload))
                    source.seek(0)
                    output = io.BytesIO()
                    with (
                        patch.object(ssh_agent.sys, "stdin", source),
                        patch.object(ssh_agent.sys, "stdout", SimpleNamespace(buffer=output)),
                    ):
                        status = ssh_agent.main()
                    self.assertEqual(status, expected)
                    if expected == 0:
                        self.assertEqual(_decode(output.getvalue())["capabilities"], ["probe", "request_stop"])
                    else:
                        self.assertEqual(output.getvalue(), b"")
                        self.assertEqual(source.read(), payload)
        receiver.assert_not_called()
        self.assertEqual(list(self.scratch.iterdir()), [])
