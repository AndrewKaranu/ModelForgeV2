"""Release descriptor for #69: binds one release bundle manifest digest to one runtime payload manifest digest.

Neither the bundle manifest (`release-bundle.json`) nor the payload manifest can vouch for the other, and neither
schema changes here. The descriptor is a third, tiny document: exactly `schema`, `bundle_manifest_sha256` and
`payload_manifest_sha256`, in one canonical encoding. Its own sha256, the *descriptor pin*, must come from the release
authority through a channel that is separate from both artifacts and from any disk the artifacts travelled on. This
module only receives that pin as an argument. It never reads a file, the environment or the network, so it cannot learn
a pin from disk, and it refuses a pin equal to either artifact digest (a sign it was copied from the artifacts).

Pure function over bytes. It does not activate, publish, install or load anything, and a `BoundRelease` is not
permission to run: it only says "these two manifests are the pair the authority pinned". See
docs/tasks/compute-release-binding.md for how a future release authority supplies the pin.
"""

import hashlib
import json
import re
from dataclasses import dataclass

from .release_bundle import MAX_TEXT, _record_findings
from .runtime_payload import MAX_MANIFEST_BYTES, PayloadError, _parse_manifest

DESCRIPTOR_SCHEMA = 1
MAX_DESCRIPTOR_BYTES = 4096
MAX_BUNDLE_MANIFEST_BYTES = MAX_TEXT
MAX_PAYLOAD_MANIFEST_BYTES = MAX_MANIFEST_BYTES
_KEYS = {"schema", "bundle_manifest_sha256", "payload_manifest_sha256"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


class DescriptorError(Exception):
    """The descriptor, the pin, or one of the two manifests is not acceptable. Nothing was bound."""


@dataclass(frozen=True)
class BoundRelease:
    bundle_manifest_sha256: str
    payload_manifest_sha256: str
    descriptor_sha256: str


def _digest(value: object, what: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise DescriptorError(f"{what} is not a lowercase sha256 hex digest")
    return value


def encode_descriptor(bundle_manifest_sha256: str, payload_manifest_sha256: str) -> bytes:
    """The one canonical encoding. Used by the release authority to build the descriptor, and to check the input."""
    bundle = _digest(bundle_manifest_sha256, "bundle manifest digest")
    payload = _digest(payload_manifest_sha256, "payload manifest digest")
    if bundle == payload:
        raise DescriptorError("inconsistent descriptor: the bundle and payload digests are equal")
    record = {"schema": DESCRIPTOR_SCHEMA, "bundle_manifest_sha256": bundle, "payload_manifest_sha256": payload}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    record: dict = {}
    for key, value in pairs:
        if key in record:
            raise DescriptorError("JSON object repeats a key")
        record[key] = value
    return record


def _refuse_constant(name: str) -> None:
    raise DescriptorError("JSON has a non-finite number")


def _load(raw: bytes, what: str) -> object:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_refuse_constant)
    except (ValueError, RecursionError) as error:
        raise DescriptorError(f"{what} is not valid JSON") from error


def _bounded(value: object, limit: int, what: str) -> bytes:
    if not isinstance(value, bytes):
        raise DescriptorError(f"{what} is not bytes")
    if len(value) > limit:
        raise DescriptorError(f"{what} is too large")
    return value


def _parse_descriptor(raw: bytes) -> tuple[str, str]:
    record = _load(raw, "descriptor")
    if not isinstance(record, dict) or set(record) != _KEYS:
        raise DescriptorError("descriptor has an unknown shape")
    if type(record["schema"]) is not int or record["schema"] != DESCRIPTOR_SCHEMA:
        raise DescriptorError("descriptor has an unknown schema")
    bundle = _digest(record["bundle_manifest_sha256"], "descriptor bundle digest")
    payload = _digest(record["payload_manifest_sha256"], "descriptor payload digest")
    if bundle == payload:
        raise DescriptorError("inconsistent descriptor: the bundle and payload digests are equal")
    if raw != encode_descriptor(bundle, payload):
        raise DescriptorError("descriptor is not in its one canonical encoding")
    return bundle, payload


def bind_release(
    descriptor: bytes, trusted_descriptor_sha256: str, bundle_manifest: bytes, payload_manifest: bytes
) -> BoundRelease:
    """Accept a bundle manifest and payload manifest only as the pair named by a descriptor the authority pinned.

    `trusted_descriptor_sha256` is the descriptor pin and must be supplied from outside every artifact passed here.
    Order: bounds, pin form, pin independence, descriptor against pin, descriptor shape, then each manifest against the
    descriptor, then each manifest's own shape and the payload's recorded bundle. Raises DescriptorError on any failure.
    """
    descriptor = _bounded(descriptor, MAX_DESCRIPTOR_BYTES, "descriptor")
    bundle_manifest = _bounded(bundle_manifest, MAX_BUNDLE_MANIFEST_BYTES, "bundle manifest")
    payload_manifest = _bounded(payload_manifest, MAX_PAYLOAD_MANIFEST_BYTES, "payload manifest")
    pin = _digest(trusted_descriptor_sha256, "descriptor pin")
    bundle_sha, payload_sha = hashlib.sha256(bundle_manifest).hexdigest(), hashlib.sha256(payload_manifest).hexdigest()
    if pin in (bundle_sha, payload_sha):
        raise DescriptorError("descriptor pin equals an artifact digest; it must come from the release authority")
    if hashlib.sha256(descriptor).hexdigest() != pin:
        raise DescriptorError("descriptor does not match the trusted pin")
    want_bundle, want_payload = _parse_descriptor(descriptor)
    if bundle_sha != want_bundle:
        raise DescriptorError("bundle manifest does not match the pinned descriptor")
    if payload_sha != want_payload:
        raise DescriptorError("payload manifest does not match the pinned descriptor")
    if _record_findings(_load(bundle_manifest, "bundle manifest")):
        raise DescriptorError("bundle manifest has an unknown shape")
    try:
        _parse_manifest(payload_manifest, payload_sha, bundle_sha)
    except PayloadError as error:
        raise DescriptorError(f"payload manifest rejected: {error}") from error
    return BoundRelease(bundle_sha, payload_sha, pin)
