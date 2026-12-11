"""Build and verify preparation requests for a model-training attempt's SSH wire.

The functions here are transport-independent. They turn an already-encoded training
manifest or a declared input reference into one bounded request frame, and check one
acknowledgment frame against the exact request. They never read files, open a connection,
authorize an attempt, advertise a capability, or publish anything.
"""

import re
from dataclasses import dataclass
from typing import Literal

from .dataset_contracts import ArtifactRef
from .ssh_worker import (
    _MAX_PAYLOAD, _TOKEN, _VERSION, SshProtocolError, _decode, _encode,
)

PreparationOperation = Literal["put_spec", "put_input", "publish"]
_OPERATIONS = frozenset({"put_spec", "put_input", "publish"})
_ENVELOPE_FIELDS = frozenset({"version", "operation", "host_id", "attempt_id", "fence"})
_MAX_SPEC_BYTES = 1024 * 1024
# Matches the worker receiver's per-input limit.
_MAX_INPUT_BYTES = 16 * 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _artifact(payload: bytes | ArtifactRef) -> ArtifactRef:
    if isinstance(payload, ArtifactRef):
        return payload
    if type(payload) is not bytes:
        raise TypeError("Preparation payload must be bytes or an ArtifactRef")
    return ArtifactRef.from_bytes(payload)


def _checked_token(name: str, value: object) -> str:
    if type(value) is not str or not _TOKEN.fullmatch(value):
        raise ValueError(f"Invalid {name}")
    return value


@dataclass(frozen=True)
class PreparationRequest:
    """One exact `put_spec`, `put_input`, or `publish` request frame.

    The object owns the authority-relevant values. Its acknowledgment must carry the
    same version, operation, host, attempt and fence, plus only the result fields for
    that operation. A `put_input` acknowledgment never echoes the declared path.
    """

    operation: PreparationOperation
    host_id: str
    attempt_id: str
    fence: str
    size_bytes: int | None = None
    sha256: str | None = None
    path: str | None = None

    def __post_init__(self) -> None:
        if type(self.operation) is not str or self.operation not in _OPERATIONS:
            raise ValueError("Unsupported preparation operation")
        _checked_token("host ID", self.host_id)
        _checked_token("attempt ID", self.attempt_id)
        _checked_token("fence", self.fence)

        if self.operation == "publish":
            if self.size_bytes is not None or self.sha256 is not None or self.path is not None:
                raise ValueError("A publish request has no payload")
            return

        if type(self.size_bytes) is not int:
            raise ValueError("Invalid payload size")
        if type(self.sha256) is not str or not _DIGEST.fullmatch(self.sha256):
            raise ValueError("Invalid payload digest")
        if self.operation == "put_spec":
            if self.path is not None:
                raise ValueError("A spec request has no path")
            if not 0 < self.size_bytes <= _MAX_SPEC_BYTES:
                raise ValueError("Attempt spec exceeds the receive size limit")
        else:
            if type(self.path) is not str or not self.path:
                raise ValueError("Expected a declared input path")
            if not 0 <= self.size_bytes <= _MAX_INPUT_BYTES:
                raise ValueError("Attempt input exceeds the receive size limit")

    def fields(self) -> dict[str, object]:
        """The exact JSON object carried by the request frame."""
        request: dict[str, object] = {
            "version": _VERSION,
            "operation": self.operation,
            "host_id": self.host_id,
            "attempt_id": self.attempt_id,
            "fence": self.fence,
        }
        if self.operation == "put_input":
            request["path"] = self.path
        if self.operation != "publish":
            request["size_bytes"] = self.size_bytes
            request["sha256"] = self.sha256
        return request

    def encode(self) -> bytes:
        """Return one length-prefixed request frame, leaving the payload to the caller."""
        frame = _encode(self.fields())
        if len(frame) - 4 > _MAX_PAYLOAD:
            raise ValueError("Preparation request exceeds the frame limit")
        return frame

    def validate_response(self, response: bytes | bytearray) -> dict[str, object]:
        """Reject anything but the exact acknowledgment for this request.

        The frame must end at EOF, contain one JSON object, and carry only the fixed
        envelope and this operation's result. A put result must repeat the requested
        size and digest exactly; a publish result must be the bare acknowledgment.
        """
        decoded = _decode(response)
        result: dict[str, object]
        if self.operation == "publish":
            result = {"published": True}
        else:
            result = {"stored": True, "size_bytes": self.size_bytes, "sha256": self.sha256}
        if decoded.keys() != _ENVELOPE_FIELDS | result.keys():
            raise SshProtocolError("Worker preparation response has an invalid envelope")
        if type(decoded["version"]) is not int or decoded["version"] != _VERSION:
            raise SshProtocolError("Worker preparation response has an invalid protocol version")
        for name in ("operation", "host_id", "attempt_id", "fence"):
            if decoded[name] != getattr(self, name):
                raise SshProtocolError(f"Worker preparation response has a different {name}")
        if self.operation == "publish":
            if decoded["published"] is not True:
                raise SshProtocolError("Worker did not acknowledge publication")
            return decoded

        if decoded["stored"] is not True:
            raise SshProtocolError("Worker did not acknowledge the stored payload")
        if type(decoded["size_bytes"]) is not int or decoded["size_bytes"] != self.size_bytes:
            raise SshProtocolError("Worker preparation response has a different payload size")
        if type(decoded["sha256"]) is not str or decoded["sha256"] != self.sha256:
            raise SshProtocolError("Worker preparation response has a different payload digest")
        return decoded


def build_put_spec_request(
    *, host_id: str, attempt_id: str, fence: str, payload: bytes | ArtifactRef,
) -> bytes:
    """Frame the exact training manifest bytes or their already-computed reference."""
    ref = _artifact(payload)
    return PreparationRequest(
        "put_spec", host_id, attempt_id, fence, size_bytes=ref.size_bytes, sha256=ref.sha256,
    ).encode()


def build_put_input_request(
    *, host_id: str, attempt_id: str, fence: str, path: str,
    payload: bytes | ArtifactRef,
) -> bytes:
    """Frame one declared input's path and exact content identity."""
    ref = _artifact(payload)
    return PreparationRequest(
        "put_input", host_id, attempt_id, fence, size_bytes=ref.size_bytes, sha256=ref.sha256,
        path=path,
    ).encode()


def build_publish_request(*, host_id: str, attempt_id: str, fence: str) -> bytes:
    """Frame the payload-free request that publishes a fully received attempt."""
    return PreparationRequest("publish", host_id, attempt_id, fence).encode()


def build_request(
    operation: str, *, host_id: str, attempt_id: str, fence: str,
    path: str | None = None, payload: bytes | ArtifactRef | None = None,
) -> bytes:
    """Dispatch to the one operation named by the request."""
    if operation == "put_spec":
        if path is not None or payload is None:
            raise ValueError("A spec request needs a payload and no path")
        return build_put_spec_request(
            host_id=host_id, attempt_id=attempt_id, fence=fence, payload=payload,
        )
    if operation == "put_input":
        if path is None or payload is None:
            raise ValueError("An input request needs a path and a payload")
        return build_put_input_request(
            host_id=host_id, attempt_id=attempt_id, fence=fence, path=path, payload=payload,
        )
    if operation == "publish":
        if path is not None or payload is not None:
            raise ValueError("A publish request has no path or payload")
        return build_publish_request(host_id=host_id, attempt_id=attempt_id, fence=fence)
    raise ValueError("Unsupported preparation operation")


def validate_response(request: bytes | bytearray, response: bytes | bytearray) -> dict[str, object]:
    """Check the single response from the same exchange as this request.

    Input paths are authorized against the manifest by the receiver. A response
    intentionally does not echo the path and cannot be matched across exchanges.
    """
    request_fields = _decode(request)
    operation = request_fields.get("operation")
    if type(operation) is not str or operation not in _OPERATIONS:
        raise SshProtocolError("Unsupported preparation request")
    try:
        expected = PreparationRequest(
            operation,  # type: ignore[arg-type]
            request_fields["host_id"],  # type: ignore[arg-type]
            request_fields["attempt_id"],  # type: ignore[arg-type]
            request_fields["fence"],  # type: ignore[arg-type]
            size_bytes=request_fields.get("size_bytes"),  # type: ignore[arg-type]
            sha256=request_fields.get("sha256"),  # type: ignore[arg-type]
            path=request_fields.get("path"),  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError):
        raise SshProtocolError("Worker preparation request has an invalid envelope") from None
    if type(request_fields.get("version")) is not int or expected.fields() != request_fields:
        raise SshProtocolError("Worker preparation request has an invalid envelope")
    return expected.validate_response(response)
