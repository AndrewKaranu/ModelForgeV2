"""Internal, opt-in client for the three fixed attempt-preparation operations.

The client sends exactly one `put_spec`, `put_input`, or `publish` request per one-shot
call, using the pinned SSH argv of `SshWorkerTransport`. It has no default transport: the
caller must inject one, so constructing the client never opens a connection. It runs no
shell command, authorizes nothing, advertises no capability, and launches nothing. The
production agent still refuses these operations unless it is given an authorizer.
"""

from collections.abc import Callable

from .dataset_contracts import ArtifactRef
from .ssh_send_contract import PreparationRequest
from .ssh_worker import SshWorkerConfig, SshWorkerTransport

# (argv, request bytes, timeout seconds) -> one response frame. The transport must bound
# the response, enforce the deadline, and raise unless the session exits cleanly. The
# pipe exchange in `ssh_worker._exchange` has exactly that contract.
PreparationTransport = Callable[[list[str], bytes, float], bytes | bytearray]


class SshPreparationClient:
    def __init__(self, config: SshWorkerConfig, *, transport: PreparationTransport) -> None:
        if not callable(transport):
            raise TypeError("An explicit preparation transport is required")
        self._config = config
        self._transport = transport
        # Reuse the strict host-key pin, key, and forced-command argv unchanged.
        self._argv = SshWorkerTransport(config)._argv()

    def put_spec(self, *, attempt_id: str, fence: str, spec: bytes) -> None:
        """Send the exact attempt spec bytes."""
        ref = self._payload(spec)
        self._send(PreparationRequest(
            "put_spec", self._config.host_id, attempt_id, fence,
            size_bytes=ref.size_bytes, sha256=ref.sha256,
        ), spec)

    def put_input(self, *, attempt_id: str, fence: str, path: str, content: bytes) -> None:
        """Send one declared input's exact bytes."""
        ref = self._payload(content)
        self._send(PreparationRequest(
            "put_input", self._config.host_id, attempt_id, fence,
            size_bytes=ref.size_bytes, sha256=ref.sha256, path=path,
        ), content)

    def publish(self, *, attempt_id: str, fence: str) -> None:
        """Ask the agent to publish a fully received attempt."""
        self._send(PreparationRequest("publish", self._config.host_id, attempt_id, fence), b"")

    @staticmethod
    def _payload(payload: bytes) -> ArtifactRef:
        if type(payload) is not bytes:
            raise TypeError("Preparation payload must be bytes")
        return ArtifactRef.from_bytes(payload)

    def _send(self, request: PreparationRequest, payload: bytes) -> None:
        # Every bound is checked while building the frame, before the transport is called.
        packet = request.encode() + payload
        response = self._transport(list(self._argv), packet, self._config.timeout)
        request.validate_response(response)
