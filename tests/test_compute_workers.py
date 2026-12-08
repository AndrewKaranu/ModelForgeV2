"""The read-only, redacted saved-worker list. Nothing here connects, runs ssh, or uses a real profile or GPU."""

import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from local_client import TestClient

from modelforge import compute_workers, ssh_worker
from modelforge.api import create_app
from modelforge.compute_inventory import ComputeInventoryService
from modelforge.compute_workers import MAX_ENTRIES, MAX_PROFILE_BYTES, SshWorkerList, read_ssh_workers

NOT_CONFIGURED = SimpleNamespace(available=False, recipes={})
SECRETS = ("secret-host.example", "secret-user", "/secret/key/path", "AAAAC3NzaC1lZDI1NTE5", "ssh-ed25519", "2222")


def _ed25519_blob():
    name = b"ssh-ed25519"
    return base64.b64encode(len(name).to_bytes(4, "big") + name + (32).to_bytes(4, "big") + bytes(range(32))).decode()


PIN = f"[secret-host.example]:2222 ssh-ed25519 {_ed25519_blob()}\n"


def record(worker_id="Worker-1", **changes):
    value = {
        "schema_version": 1, "host_id": worker_id, "host": "secret-host.example", "port": 2222, "user": "secret-user",
        "host_key_pin": PIN,
        "identity_file": "/secret/key/path/id", "timeout": 5.0, "protocol_version": 1, "agent_version": "0.1.0",
        "capabilities": ["probe", "request_stop"],
    }
    return value | changes


@skipUnless(os.name == "posix", "SSH worker profiles are POSIX only")
class SavedWorkerTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))).resolve()
        self.data = self.root / "data"
        self.store = self.data / "ssh-workers"
        # Any attempt to connect, or to run a program, fails the test.
        self.enterContext(patch.object(ssh_worker, "_exchange", side_effect=AssertionError("Connected")))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("Started a process")))

    def save(self, name="worker-1.json", value=None, mode=0o600, raw=None):
        self.store.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.data.chmod(0o700)
        self.store.chmod(0o700)
        path = self.store / name
        path.write_bytes(raw if raw is not None else json.dumps(record() if value is None else value).encode())
        path.chmod(mode)
        return path

    def client(self):
        service = ComputeInventoryService(self.data, NOT_CONFIGURED, probe=lambda **_: ())
        return TestClient(create_app(compute=service))

    def get(self):
        response = self.client().get("/api/compute/ssh-workers")
        self.assertEqual(response.status_code, 200)
        return response

    def test_no_data_folder_and_no_profile_folder_are_empty_and_nothing_is_created(self):
        self.assertEqual(self.get().json()["state"], "empty")
        self.assertFalse(self.data.exists())
        self.data.mkdir(mode=0o700)
        self.assertEqual(self.get().json()["state"], "empty")
        self.assertEqual(list(self.data.iterdir()), [])

    def test_an_empty_profile_folder_is_empty(self):
        self.store.mkdir(parents=True, mode=0o700)
        body = self.get().json()
        self.assertEqual((body["state"], body["workers"], body["invalid_count"], body["truncated"]), ("empty", [], 0, False))

    def test_a_saved_worker_is_listed_with_only_its_id_and_saved_evidence(self):
        self.save()
        self.save("worker-2.json", record("worker-2", agent_version="0.2.0"))
        response = self.get()
        found = SshWorkerList.model_validate_json(response.text)
        self.assertEqual((found.read_only, found.state, found.invalid_count, found.truncated), (True, "listed", 0, False))
        self.assertEqual([(w.worker_id, w.agent_version) for w in found.workers], [("Worker-1", "0.1.0"), ("worker-2", "0.2.0")])
        self.assertEqual(
            set(response.json()["workers"][0]), {"worker_id", "protocol_version", "agent_version", "capabilities"},
        )
        self.assertIn("Nothing here connects", found.notice)

    def test_the_response_has_no_host_user_port_path_or_key_data(self):
        self.save()
        self.save("bad.json", raw=b"secret-host.example not json /secret/key/path")
        text = self.get().text
        for secret in (*SECRETS, str(self.root), "identity_file", "known_hosts", "host_key_pin"):
            self.assertNotIn(secret, text)

    def test_reading_never_connects_runs_a_program_or_changes_the_folder(self):
        self.save()
        before = sorted((str(p), p.stat().st_mtime_ns, p.stat().st_mode) for p in self.data.rglob("*"))
        self.get()
        self.get()
        self.assertEqual(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_mode) for p in self.data.rglob("*")), before)

    def test_malformed_entries_are_counted_and_never_shown(self):
        self.save()
        self.save("broken.json", raw=b"{not json")
        self.save("array.json", raw=b"[]")
        self.save("wrong-version.json", record("wrong-version", schema_version=2))
        self.save("extra.json", record("extra", unexpected="value"))
        self.save("bad-capability.json", record("bad-capability", capabilities=["probe", "shell"]))
        self.save("missing-capability.json", record("missing-capability", capabilities=["probe"]))
        self.save("name-mismatch.json", record("other-id"))
        self.save("bad-id.json", record("bad id!"))
        self.save("bad-version.json", record("bad-version", agent_version="1.0\n<script>"))
        self.save("bool-port.json", record("bool-port", port=True))
        self.save("empty.json", raw=b"")
        self.save("Upper.JSON", record("upper"))
        body = self.get().json()
        self.assertEqual(body["state"], "listed")
        self.assertEqual([w["worker_id"] for w in body["workers"]], ["Worker-1"])
        self.assertEqual(body["invalid_count"], 12)
        for name in ("broken", "wrong-version", "bad-id", "script", "other-id"):
            self.assertNotIn(name, json.dumps(body))

    def test_invalid_stored_fields_and_duplicate_keys_are_counted_not_listed(self):
        good = json.dumps(record("dup"))
        cases = {
            "dup": ("dup", good[:-1] + ', "port": 2223}'),
            "empty-host": record("empty-host", host=""),
            "empty-pin": record("empty-pin", host_key_pin=""),
            "short-pin": record("short-pin", host_key_pin="[secret-host.example]:2222 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIA\n"),
            "other-pin": record("other-pin", host_key_pin=PIN.replace("2222", "2223")),
            "no-newline": record("no-newline", host_key_pin=PIN.strip()),
            "relative-key": record("relative-key", identity_file="keys/id"),
            "empty-key": record("empty-key", identity_file=""),
            "bad-user": record("bad-user", user="a b"),
            "bool-schema": record("bool-schema", schema_version=True),
            "float-schema": record("float-schema", schema_version=1.0),
            "bool-protocol": record("bool-protocol", protocol_version=True),
            "float-protocol": record("float-protocol", protocol_version=1.0),
            "bool-timeout": record("bool-timeout", timeout=True),
            "long-version": record("long-version", agent_version="1" * 129),
        }
        for name, value in cases.items():
            if isinstance(value, tuple):
                self.save(f"{name}.json", raw=value[1].encode())
            else:
                self.save(f"{name}.json", value)
        self.assertEqual(self.get().json()["invalid_count"], len(cases))
        self.assertEqual(self.get().json()["workers"], [])

    def test_writer_output_is_read_back_including_a_long_agent_version(self):
        for number, version in enumerate(("0.1.0", "1" * 65, "1" * 128)):
            self.save(f"w{number}.json", record(f"w{number}", agent_version=version))
        workers = self.get().json()["workers"]
        self.assertEqual([w["agent_version"] for w in workers], ["0.1.0", "1" * 65, "1" * 128])

    def test_enrollment_output_is_listed_for_a_65_character_version(self):
        from modelforge import ssh_enrollment
        version = "1" * 65
        config = ssh_worker.SshWorkerConfig(
            host="secret-host.example", user="secret-user", known_hosts=self.root / "known_hosts",
            identity_file=self.root / "id", host_id="Worker-1", port=2222,
        )
        self.root.chmod(0o700)
        (self.root / "known_hosts").write_text(PIN)
        (self.root / "id").write_text("key")
        (self.root / "id").chmod(0o600)
        verified = ssh_worker.VerifiedSshWorkerProfile(config, 1, version, ("probe", "request_stop"))
        with patch.object(ssh_enrollment.SshWorkerTransport, "verify_profile", return_value=verified):
            ssh_enrollment.enroll_ssh_worker(config, self.data)
        found = read_ssh_workers(self.data)
        self.assertEqual([(w.worker_id, w.agent_version) for w in found.workers], [("Worker-1", version)])

    def test_only_a_missing_folder_is_empty_other_failures_are_unavailable(self):
        self.data.mkdir(mode=0o700)
        for error in (PermissionError(13, "denied"), OSError(5, "io")):
            with patch.object(compute_workers.os, "open", side_effect=error):
                self.assertEqual(read_ssh_workers(self.data).state, "unavailable")
        with patch.object(Path, "resolve", side_effect=PermissionError(13, "denied")):
            self.assertEqual(read_ssh_workers(self.data).state, "unavailable")
        with patch.object(Path, "resolve", side_effect=RuntimeError("loop")):
            self.assertEqual(read_ssh_workers(self.data).state, "unavailable")
        self.assertEqual(read_ssh_workers(self.root / "missing").state, "empty")

    def test_only_invalid_entries_are_listed_state_with_no_workers(self):
        self.save("broken.json", raw=b"nope")
        body = self.get().json()
        self.assertEqual((body["state"], body["workers"], body["invalid_count"]), ("listed", [], 1))

    def test_unsafe_files_are_ignored(self):
        self.save()
        target = self.save("target.json", record("target"))
        (self.store / "link.json").symlink_to(target)
        os.link(target, self.store / "hard.json")
        self.save("open.json", record("open"), mode=0o640)
        (self.store / "folder.json").mkdir()
        os.mkfifo(self.store / "fifo.json")
        body = self.get().json()
        # The target is also a hard link now, so it is refused too.
        self.assertEqual([w["worker_id"] for w in body["workers"]], ["Worker-1"])
        self.assertEqual(body["invalid_count"], 6)

    def test_an_oversized_profile_is_refused_without_parsing_it(self):
        padding = "x" * MAX_PROFILE_BYTES
        self.save()
        self.save("big.json", record("big", user=padding))
        with patch.object(compute_workers, "_summary", wraps=compute_workers._summary) as summarize:
            body = self.get().json()
        self.assertEqual((len(body["workers"]), body["invalid_count"]), (1, 1))
        summarize.assert_called_once()
        self.assertEqual(summarize.call_args.args[0], "worker-1.json")

    def test_deeply_nested_json_is_invalid_not_a_server_error(self):
        self.save("deep.json", raw=b"[" * 5000 + b"]" * 5000)
        self.assertEqual(self.get().json()["invalid_count"], 1)

    def test_a_large_folder_is_bounded_and_says_it_was_cut_short(self):
        for number in range(MAX_ENTRIES + 20):
            self.save(f"w{number:03}.json", record(f"w{number:03}"))
        body = self.get().json()
        self.assertTrue(body["truncated"])
        self.assertEqual(len(body["workers"]) + body["invalid_count"], MAX_ENTRIES)

    def test_an_unsafe_profile_folder_is_unavailable(self):
        self.save()
        self.store.chmod(0o755)
        body = self.get().json()
        self.assertEqual((body["state"], body["workers"]), ("unavailable", []))
        self.store.chmod(0o700)
        self.data.chmod(0o777)
        self.assertEqual(self.get().json()["state"], "unavailable")

    def test_a_linked_profile_folder_is_unavailable(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        self.data.mkdir(mode=0o700)
        (self.data / "ssh-workers").symlink_to(elsewhere)
        self.assertEqual(self.get().json()["state"], "unavailable")

    def test_a_profile_folder_that_is_a_file_is_unavailable(self):
        self.data.mkdir(mode=0o700)
        (self.data / "ssh-workers").write_text("x")
        self.assertEqual(self.get().json()["state"], "unavailable")

    def test_a_data_folder_reached_through_a_link_still_reads(self):
        self.save()
        alias = self.root / "alias"
        alias.symlink_to(self.data)
        service = ComputeInventoryService(alias, NOT_CONFIGURED, probe=lambda **_: ())
        found = read_ssh_workers(service.data_dir)
        self.assertEqual([w.worker_id for w in found.workers], ["Worker-1"])

    def test_a_failed_read_is_a_503_without_its_message(self):
        self.save()
        def broken(_):
            raise OSError("/private/should-not-be-copied")
        with patch.object(compute_workers, "read_ssh_workers", broken):
            response = self.client().get("/api/compute/ssh-workers")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "inventory_unavailable")
        self.assertNotIn("should-not-be-copied", response.text)

    def test_the_route_is_a_parameterless_get_only(self):
        self.save()
        client = self.client()
        # Included FastAPI routers are nested; the public schema describes the route.
        for method in ("post", "put", "patch", "delete"):
            self.assertEqual(getattr(client, method)("/api/compute/ssh-workers").status_code, 405)
        self.assertEqual(client.get("/api/compute/ssh-workers?host=evil.example&path=/etc").json()["workers"][0]["worker_id"], "Worker-1")
        schema = client.get("/openapi.json").json()["paths"]["/api/compute/ssh-workers"]
        self.assertEqual(list(schema), ["get"])
        self.assertNotIn("parameters", schema["get"])

    def test_local_request_checks_apply(self):
        self.save()
        client = self.client()
        refused = client.get("/api/compute/ssh-workers", headers={"Host": "rebind.example"})
        self.assertEqual((refused.status_code, refused.json()["code"]), (400, "invalid_host"))
        refused = client.get("/api/compute/ssh-workers", headers={"Origin": "https://evil.example"})
        self.assertEqual((refused.status_code, refused.json()["code"]), (403, "cross_origin_request"))
        self.assertNotIn("Worker-1", refused.text)

    def test_the_module_cannot_start_a_process_or_connect(self):
        source = Path(compute_workers.__file__).read_text()
        for name in ("subprocess", "socket", "SshWorkerTransport", "verify_profile", "os.system", "os.mkdir", "write_new"):
            self.assertNotIn(name, source)
