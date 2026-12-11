"""Exercise the internal preparation client with injected and local-pipe transports only."""

import json
import struct
import sys
from pathlib import Path
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef
from modelforge.ssh_preparation_client import SshPreparationClient
from modelforge.ssh_worker import (
    SshProtocolError, SshUnavailable, SshWorkerConfig, SshWorkerTransport, _decode, _exchange,
)

HOST_ID = "training-worker"
ATTEMPT_ID = "attempt-1"
FENCE = "fence-1"
PATH = "inputs/train/0.jsonl"
SPEC = b'{"attempt_id":"attempt-1"}'
TRAIN = b"train fixture\n"
PACKAGES = str(Path(__file__).resolve().parents[1] / "packages")

CONFIG = SshWorkerConfig(
    host="worker.example.test", user="modelforge", known_hosts=Path("/pins/known_hosts"),
    identity_file=Path("/keys/id_ed25519"), host_id=HOST_ID,
)


def frame(fields: dict[str, object]) -> bytes:
    payload = json.dumps(fields, separators=(",", ":")).encode("utf-8")
    return struct.pack("!I", len(payload)) + payload


def split(packet: bytes) -> tuple[dict[str, object], bytes]:
    (length,) = struct.unpack_from("!I", packet)
    return _decode(packet[:4 + length]), packet[4 + length:]


def acknowledge(packet: bytes) -> bytes:
    request, _ = split(packet)
    request.pop("path", None)
    if request["operation"] == "publish":
        return frame(request | {"published": True})
    return frame(request | {"stored": True})


class RecordingTransport:
    def __init__(self, respond=acknowledge):
        self.calls = []
        self.respond = respond

    def __call__(self, argv, request, timeout):
        self.calls.append((argv, request, timeout))
        return self.respond(request)


class SshPreparationClientTests(TestCase):
    def test_requires_an_explicit_transport(self):
        with self.assertRaises(TypeError):
            SshPreparationClient(CONFIG)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            SshPreparationClient(CONFIG, transport=None)  # type: ignore[arg-type]

    def test_sends_the_three_operations_over_the_pinned_argv(self):
        transport = RecordingTransport()
        client = SshPreparationClient(CONFIG, transport=transport)
        client.put_spec(attempt_id=ATTEMPT_ID, fence=FENCE, spec=SPEC)
        client.put_input(attempt_id=ATTEMPT_ID, fence=FENCE, path=PATH, content=TRAIN)
        client.put_input(attempt_id=ATTEMPT_ID, fence=FENCE, path="inputs/validation/0.jsonl", content=b"")
        client.publish(attempt_id=ATTEMPT_ID, fence=FENCE)

        pinned = SshWorkerTransport(CONFIG)._argv()
        self.assertEqual([call[0] for call in transport.calls], [pinned] * 4)
        self.assertEqual({call[2] for call in transport.calls}, {CONFIG.timeout})
        self.assertEqual(pinned[-1], "modelforge-agent")
        sent = [split(call[1]) for call in transport.calls]
        self.assertEqual([fields["operation"] for fields, _ in sent],
                         ["put_spec", "put_input", "put_input", "publish"])
        self.assertEqual([payload for _, payload in sent], [SPEC, TRAIN, b"", b""])
        self.assertEqual(sent[0][0]["sha256"], ArtifactRef.from_bytes(SPEC).sha256)
        self.assertEqual(sent[1][0]["path"], PATH)
        self.assertEqual(sent[3][0].keys(), {"version", "operation", "host_id", "attempt_id", "fence"})
        self.assertTrue(all(fields["host_id"] == HOST_ID for fields, _ in sent))

    def test_invalid_requests_never_reach_the_transport(self):
        transport = RecordingTransport()
        client = SshPreparationClient(CONFIG, transport=transport)
        calls = (
            lambda: client.put_spec(attempt_id="bad;id", fence=FENCE, spec=SPEC),
            lambda: client.put_spec(attempt_id=ATTEMPT_ID, fence=FENCE, spec=b""),
            lambda: client.put_spec(attempt_id=ATTEMPT_ID, fence=FENCE, spec=b"x" * (1024**2 + 1)),
            lambda: client.put_spec(attempt_id=ATTEMPT_ID, fence=FENCE, spec="text"),  # type: ignore[arg-type]
            lambda: client.put_input(attempt_id=ATTEMPT_ID, fence=FENCE, path="", content=TRAIN),
            lambda: client.put_input(
                attempt_id=ATTEMPT_ID, fence=FENCE, path=PATH, content=b"x" * (16 * 1024**2 + 1)),
            lambda: client.put_input(
                attempt_id=ATTEMPT_ID, fence=FENCE, path="inputs/" + "€" * 700, content=TRAIN),
            lambda: client.publish(attempt_id=ATTEMPT_ID, fence=""),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaises((TypeError, ValueError)):
                call()
        self.assertEqual(transport.calls, [])

    def test_rejects_every_unexpected_acknowledgment(self):
        def altered(**changes):
            def respond(packet):
                return frame(_decode(acknowledge(packet)) | changes)
            return respond

        bad = {
            "wrong host": altered(host_id="other"),
            "wrong fence": altered(fence="fence-2"),
            "stored false": altered(stored=False),
            "digest": altered(sha256="0" * 64),
            "extra": altered(extra=1),
            "empty": lambda packet: b"",
            "trailing": lambda packet: acknowledge(packet) + b"\n",
        }
        for name, respond in bad.items():
            with self.subTest(name=name), self.assertRaises(SshProtocolError):
                SshPreparationClient(CONFIG, transport=RecordingTransport(respond)).put_spec(
                    attempt_id=ATTEMPT_ID, fence=FENCE, spec=SPEC)
        with self.assertRaises(SshProtocolError):
            SshPreparationClient(CONFIG, transport=RecordingTransport(
                lambda packet: frame(_decode(acknowledge(packet)) | {"published": False}),
            )).publish(attempt_id=ATTEMPT_ID, fence=FENCE)

    def test_transport_failures_propagate(self):
        def fail(argv, request, timeout):
            raise SshUnavailable("SSH worker session failed")

        with self.assertRaises(SshUnavailable):
            SshPreparationClient(CONFIG, transport=fail).publish(attempt_id=ATTEMPT_ID, fence=FENCE)


# A stand-in agent process: replies with the exact acknowledgment or exits nonzero.
CHILD = """\
import struct, sys, json
sys.path.insert(0, sys.argv[1])
mode = sys.argv[2]
data = sys.stdin.buffer.read()
(length,) = struct.unpack_from("!I", data)
request = json.loads(data[4:4 + length])
request.pop("path", None)
request["published" if request["operation"] == "publish" else "stored"] = True
payload = json.dumps(request, separators=(",", ":")).encode()
sys.stdout.buffer.write(struct.pack("!I", len(payload)) + payload)
sys.stdout.buffer.flush()
raise SystemExit(0 if mode == "ok" else 2)
"""


class SshPreparationClientPipeTests(TestCase):
    def client(self, mode):
        def transport(argv, request, timeout):
            # Only the local pipe logic is real; the pinned ssh argv is swapped for a child.
            self.assertEqual(argv, SshWorkerTransport(CONFIG)._argv())
            return _exchange([sys.executable, "-c", CHILD, PACKAGES, mode], request, timeout)
        return SshPreparationClient(CONFIG, transport=transport)

    def test_roundtrips_over_local_pipes_and_requires_a_clean_exit(self):
        client = self.client("ok")
        client.put_spec(attempt_id=ATTEMPT_ID, fence=FENCE, spec=SPEC)
        client.put_input(attempt_id=ATTEMPT_ID, fence=FENCE, path=PATH, content=TRAIN * 100_000)
        client.publish(attempt_id=ATTEMPT_ID, fence=FENCE)

        with self.assertRaises(SshUnavailable):
            self.client("fail").publish(attempt_id=ATTEMPT_ID, fence=FENCE)
