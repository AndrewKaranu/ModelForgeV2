"""Exercise the pure preparation send contract with synthetic frames only."""

import json
import struct
from unittest import TestCase

from modelforge.dataset_contracts import ArtifactRef
from modelforge.ssh_send_contract import (
    PreparationRequest,
    build_publish_request,
    build_put_input_request,
    build_put_spec_request,
    build_request,
    validate_response,
)
from modelforge.ssh_worker import SshProtocolError, _MAX_PAYLOAD, _decode

HOST_ID = "training-worker"
ATTEMPT_ID = "attempt-1"
FENCE = "fence-1"
SPEC = b'{"schema_version":1,"attempt_id":"attempt-1","fence":"fence-1"}'
TRAIN_PATH = "inputs/train/0.jsonl"
TRAIN = b"train fixture\n"


def frame(payload: bytes, *, length: int | None = None) -> bytes:
    return struct.pack("!I", len(payload) if length is None else length) + payload


def encode(fields: dict[str, object]) -> bytes:
    return frame(json.dumps(fields, separators=(",", ":")).encode("utf-8"))


class SendContractBuilderTests(TestCase):
    def test_builds_only_the_three_exact_requests(self):
        spec = ArtifactRef.from_bytes(SPEC)
        spec_frame = build_put_spec_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=SPEC,
        )
        self.assertEqual(_decode(spec_frame), {
            "version": 1, "operation": "put_spec", "host_id": HOST_ID,
            "attempt_id": ATTEMPT_ID, "fence": FENCE,
            "size_bytes": len(SPEC), "sha256": spec.sha256,
        })
        self.assertEqual(
            build_put_spec_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=spec,
            ),
            spec_frame,
        )

        input_frame = build_put_input_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, path=TRAIN_PATH, payload=TRAIN,
        )
        self.assertEqual(_decode(input_frame), {
            "version": 1, "operation": "put_input", "host_id": HOST_ID,
            "attempt_id": ATTEMPT_ID, "fence": FENCE, "path": TRAIN_PATH,
            "size_bytes": len(TRAIN), "sha256": ArtifactRef.from_bytes(TRAIN).sha256,
        })

        publish_frame = build_publish_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
        )
        self.assertEqual(_decode(publish_frame), {
            "version": 1, "operation": "publish", "host_id": HOST_ID,
            "attempt_id": ATTEMPT_ID, "fence": FENCE,
        })

        self.assertEqual(
            build_request(
                "put_spec", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=SPEC,
            ),
            spec_frame,
        )
        self.assertEqual(
            build_request(
                "put_input", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
                path=TRAIN_PATH, payload=TRAIN,
            ),
            input_frame,
        )
        self.assertEqual(
            build_request("publish", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE),
            publish_frame,
        )

    def test_zero_length_inputs_and_unicode_paths_are_bound_without_a_local_file(self):
        request = build_put_input_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
            path="inputs/validation/€.jsonl", payload=b"",
        )
        fields = _decode(request)
        self.assertEqual(fields["path"], "inputs/validation/€.jsonl")
        self.assertEqual(fields["size_bytes"], 0)
        self.assertEqual(fields["sha256"], ArtifactRef.from_bytes(b"").sha256)

    def test_builder_refuses_unsupported_or_unbounded_requests(self):
        ref = ArtifactRef.from_bytes(TRAIN)
        bad_calls = (
            ("unsupported", lambda: build_request(
                "read", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
            )),
            ("empty host", lambda: build_publish_request(
                host_id="", attempt_id=ATTEMPT_ID, fence=FENCE,
            )),
            ("bad attempt", lambda: build_publish_request(
                host_id=HOST_ID, attempt_id="attempt;1", fence=FENCE,
            )),
            ("long fence", lambda: build_publish_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence="f" * 129,
            )),
            ("non-string token", lambda: build_publish_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=1,  # type: ignore[arg-type]
            )),
            ("empty spec", lambda: build_put_spec_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=b"",
            )),
            ("oversized spec", lambda: build_put_spec_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
                payload=ArtifactRef(sha256=ref.sha256, size_bytes=1024**2 + 1),
            )),
            ("oversized input", lambda: build_put_input_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, path=TRAIN_PATH,
                payload=ArtifactRef(sha256=ref.sha256, size_bytes=16 * 1024**2 + 1),
            )),
            ("missing input path", lambda: build_request(
                "put_input", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=TRAIN,
            )),
            ("empty input path", lambda: build_put_input_request(
                host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, path="", payload=TRAIN,
            )),
            ("spec with a path", lambda: PreparationRequest(
                "put_spec", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=ref.size_bytes,
                sha256=ref.sha256, path=TRAIN_PATH,
            )),
            ("publish with a payload", lambda: PreparationRequest(
                "publish", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=ref.size_bytes,
                sha256=ref.sha256,
            )),
            ("boolean size", lambda: PreparationRequest(
                "put_input", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=True,  # type: ignore[arg-type]
                sha256=ref.sha256, path=TRAIN_PATH,
            )),
            ("negative size", lambda: PreparationRequest(
                "put_input", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=-1,
                sha256=ref.sha256, path=TRAIN_PATH,
            )),
            ("uppercase digest", lambda: PreparationRequest(
                "put_input", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=1,
                sha256="A" * 64, path=TRAIN_PATH,
            )),
            ("short digest", lambda: PreparationRequest(
                "put_input", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=1,
                sha256="0" * 63, path=TRAIN_PATH,
            )),
            ("put_spec through dispatch with a path", lambda: build_request(
                "put_spec", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
                path=TRAIN_PATH, payload=SPEC,
            )),
            ("publish through dispatch with a payload", lambda: build_request(
                "publish", host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=SPEC,
            )),
        )
        for name, call in bad_calls:
            with self.subTest(name=name), self.assertRaises((TypeError, ValueError)):
                call()

        # A legal path can still not push the request frame beyond the wire limit.
        oversize = PreparationRequest(
            "put_input", HOST_ID, ATTEMPT_ID, FENCE, size_bytes=1,
            sha256=ref.sha256, path="inputs/" + "€" * 700,
        )
        with self.assertRaisesRegex(ValueError, "frame limit"):
            oversize.encode()
        self.assertLessEqual(len(build_publish_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
        )) - 4, _MAX_PAYLOAD)


class SendContractResponseTests(TestCase):
    def setUp(self):
        self.spec = ArtifactRef.from_bytes(SPEC)
        self.input = ArtifactRef.from_bytes(TRAIN)
        self.spec_request = build_put_spec_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, payload=SPEC,
        )
        self.input_request = build_put_input_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE, path=TRAIN_PATH, payload=TRAIN,
        )
        self.publish_request = build_publish_request(
            host_id=HOST_ID, attempt_id=ATTEMPT_ID, fence=FENCE,
        )

    def spec_response(self, **fields):
        return encode(_decode(self.spec_request) | {
            "stored": True, "size_bytes": self.spec.size_bytes, "sha256": self.spec.sha256,
        } | fields)

    def input_response(self, **fields):
        response = _decode(self.input_request)
        response.pop("path")
        return encode(response | {
            "stored": True, "size_bytes": self.input.size_bytes, "sha256": self.input.sha256,
        } | fields)

    def publish_response(self, **fields):
        return encode(_decode(self.publish_request) | {"published": True} | fields)

    def test_accepts_only_the_exact_acknowledgment_for_each_operation(self):
        for request, response in (
            (self.spec_request, self.spec_response()),
            (self.input_request, self.input_response()),
            (self.publish_request, self.publish_response()),
        ):
            with self.subTest(operation=_decode(request)["operation"]):
                self.assertEqual(validate_response(request, response), _decode(response))

        # The object form binds the same authority-relevant values without re-decoding.
        spec = PreparationRequest(
            "put_spec", HOST_ID, ATTEMPT_ID, FENCE,
            size_bytes=self.spec.size_bytes, sha256=self.spec.sha256,
        )
        self.assertEqual(spec.validate_response(self.spec_response()), _decode(self.spec_response()))
        self.assertNotIn("path", _decode(self.input_response()))

    def test_rejects_a_different_envelope_status_size_digest_or_extra_field(self):
        spec_cases = {
            "boolean version": self.spec_response(version=True),
            "future version": self.spec_response(version=2),
            "string version": self.spec_response(version="1"),
            "operation": self.spec_response(operation="put_input"),
            "host": self.spec_response(host_id="other-worker"),
            "attempt": self.spec_response(attempt_id="attempt-2"),
            "fence": self.spec_response(fence="fence-2"),
            "stored false": self.spec_response(stored=False),
            "stored one": self.spec_response(stored=1),
            "stored string": self.spec_response(stored="true"),
            "size changed": self.spec_response(size_bytes=self.spec.size_bytes + 1),
            "size boolean": self.spec_response(size_bytes=True),
            "size string": self.spec_response(size_bytes=str(self.spec.size_bytes)),
            "digest changed": self.spec_response(sha256="0" * 64),
            "digest uppercase": self.spec_response(sha256=self.spec.sha256.upper()),
            "path echoed": self.spec_response(path=TRAIN_PATH),
            "extra field": self.spec_response(extra=True),
        }
        missing = _decode(self.spec_request) | {
            "stored": True, "size_bytes": self.spec.size_bytes, "sha256": self.spec.sha256,
        }
        for name in ("stored", "size_bytes", "sha256"):
            without = dict(missing)
            without.pop(name)
            spec_cases[f"missing {name}"] = encode(without)

        input_cases = {
            "path echoed": self.input_response(path=TRAIN_PATH),
            "wrong input digest": self.input_response(sha256=self.spec.sha256),
        }
        publish_cases = {
            "published false": self.publish_response(published=False),
            "published one": self.publish_response(published=1),
            "published string": self.publish_response(published="true"),
            "publish size": self.publish_response(size_bytes=self.spec.size_bytes),
            "publish digest": self.publish_response(sha256=self.spec.sha256),
            "publish stored": self.publish_response(stored=True),
        }

        for name, response in spec_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SshProtocolError):
                    validate_response(self.spec_request, response)
        for name, response in input_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SshProtocolError):
                    validate_response(self.input_request, response)
        for name, response in publish_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SshProtocolError):
                    validate_response(self.publish_request, response)

    def test_rejects_trailing_and_malformed_response_frames(self):
        good = self.spec_response()
        cases = {
            "empty": b"",
            "short header": good[:3],
            "short payload": good[:-1],
            "zero length": frame(b""),
            "oversized": frame(b"{}", length=4097),
            "trailing byte": good + b"\n",
            "second frame": good + good,
            "bad utf8": frame(b"\xff"),
            "bad json": frame(b"{"),
            "array": frame(b"[]"),
            "scalar": frame(b"true"),
            "duplicate field": frame(good[4:-1] + b', "stored": false}'),
        }
        for name, response in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SshProtocolError):
                    validate_response(self.spec_request, response)

    def test_rejects_malformed_or_noncanonical_request_frames(self):
        good = _decode(self.spec_request)
        cases = {
            "malformed": b"",
            "unsupported operation": encode(good | {"operation": "read"}),
            "array operation": encode(good | {"operation": []}),
            "missing field": encode({k: v for k, v in good.items() if k != "fence"}),
            "extra field": encode(good | {"destination": "/tmp/elsewhere"}),
            "boolean version": encode(good | {"version": True}),
            "float version": encode(good | {"version": 1.0}),
            "boolean size": encode(good | {"size_bytes": True}),
            "wrong digest shape": encode(good | {"sha256": "A" * 64}),
            "input missing path": encode({
                "version": 1, "operation": "put_input", "host_id": HOST_ID,
                "attempt_id": ATTEMPT_ID, "fence": FENCE,
                "size_bytes": self.input.size_bytes, "sha256": self.input.sha256,
            }),
        }
        for name, request in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(SshProtocolError):
                    validate_response(request, self.spec_response())
