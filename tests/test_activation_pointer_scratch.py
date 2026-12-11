"""Private scratch test (#69): the activation pointer contract, fixture only.

This file is deliberately self-contained. It models a release tree, an `active`/`previous` symlink pair, a durable
intent and a readback record under one temporary directory. It never imports or writes production activation code,
never creates the real install-root pointer, starts no launcher, worker, uv, GPU or network client, reads no real
bundle, and does not touch another worktree or any system setting.

The fixture is the test's subject: it exists to pin down four behaviours before the production module is written.
- A switch is one `os.replace` of a symlink over `active`; readers see the old or the new release, never nothing.
- A controller pins the resolved release path it started with, so a later pointer move does not change its command,
  and an in-flight attempt still uses that path after a controller restart.
- A failed validation leaves the pointer target, the pointer inode and every release tree byte-for-byte unchanged.
- A crash before or after the rename is reconciled by reading durable state. Readback never reruns validation.

Crash injection is an in-process `_InjectedCrash` raised at the marked point. There is no `finally` cleanup on that
path, so the durable state a fresh fixture sees is the interrupted state. It does not exercise a process that died
between syscalls, lost page cache, or a real controller launcher.
"""

import errno
import hashlib
import json
import os
import stat
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

A, B = "a" * 32, "b" * 32
OLD, NEW = "r1", "r2"


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.EBADF):
                raise
    finally:
        os.close(fd)


def _write_json(path, body):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(body, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pointer_snapshot(path):
    path = Path(path)
    info = os.lstat(path)
    if not stat.S_ISLNK(info.st_mode):
        raise AssertionError(f"{path} is not a symlink")
    return {"target": os.readlink(path), "inode": info.st_ino, "mode": stat.S_IMODE(info.st_mode)}


def _tree_manifest(root):
    root = Path(root)
    entries = {}

    def visit(directory):
        for child in sorted(directory.iterdir(), key=lambda item: item.name):
            relative = child.relative_to(root).as_posix()
            if child.is_symlink():
                entries[relative] = ["link", os.readlink(child)]
            elif child.is_dir():
                entries[relative] = ["dir"]
                visit(child)
            else:
                data = child.read_bytes()
                entries[relative] = ["file", hashlib.sha256(data).hexdigest(), len(data)]

    visit(root)
    return entries


def _tree_digest(root):
    manifest = _tree_manifest(root)
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


class _InjectedCrash(BaseException):
    """An abrupt stop at a marked point, with no cleanup and no rollback."""


class _CountingCheck:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.calls = []

    def __call__(self, release):
        self.calls.append(Path(release).name)
        return self.accepted


class _ActivationFixture:
    """A private, disposable stand-in for the activation record and release pointer."""

    def __init__(self, root, validation=None):
        self.root = Path(root).resolve()
        self.releases = self.root / "releases"
        self.activation = self.root / "activation"
        self.active = self.root / "active"
        self.previous = self.root / "previous"
        for directory in (self.root, self.releases, self.activation):
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
        self.validation = validation
        self.validation_calls = 0

    # -- fixture construction ---------------------------------------------------------------------------------
    def seed_release(self, name, payload):
        path = self.releases / name
        path.mkdir()
        (path / "PAYLOAD").write_text(payload, encoding="utf-8")
        (path / "uv.lock").write_text(f"lock for {name}\n", encoding="utf-8")
        (path / "sft_stage.py").write_text(f"RELEASE = {name!r}\n", encoding="utf-8")
        (path / "recipes").mkdir()
        (path / "recipes" / "train.json").write_text('{"steps": 1}\n', encoding="utf-8")
        (path / ".venv" / "bin").mkdir(parents=True)
        (path / ".venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return path

    def set_pointer(self, name):
        target = f"releases/{name}"
        temporary = self.root / f".setup.{name}"
        os.symlink(target, temporary)
        os.replace(temporary, self.active)
        _fsync_dir(self.root)

    def set_previous(self, name):
        target = f"releases/{name}"
        temporary = self.root / f".setup.previous.{name}"
        os.symlink(target, temporary)
        os.replace(temporary, self.previous)
        _fsync_dir(self.root)

    # -- records ----------------------------------------------------------------------------------------------
    def record_path(self, activation_id):
        return self.activation / f"{activation_id}.json"

    def intent_path(self, activation_id):
        return self.activation / f"{activation_id}.intent"

    def record(self, activation_id):
        return _read_json(self.record_path(activation_id))

    def _write_record(self, activation_id, state, revision, **extra):
        body = {
            "activation_id": activation_id,
            "state": state,
            "revision": revision,
            **extra,
        }
        _write_json(self.record_path(activation_id), body)
        return body

    def _update_record(self, activation_id, state, reason=None):
        body = self.record(activation_id)
        if body.get("state") == state and body.get("reason") == reason:
            return body
        body["state"] = state
        body["revision"] = int(body.get("revision", 0)) + 1
        if reason is None:
            body.pop("reason", None)
        else:
            body["reason"] = reason
        _write_json(self.record_path(activation_id), body)
        return body

    # -- pointer ----------------------------------------------------------------------------------------------
    def resolved_active(self):
        target = os.readlink(self.active)
        path = Path(target)
        if not path.is_absolute():
            path = self.root / path
        resolved = path.resolve(strict=True)
        if self.releases not in resolved.parents:
            raise AssertionError(f"active resolves outside releases: {resolved}")
        return resolved

    # -- activation and readback ------------------------------------------------------------------------------
    def activate(self, release_name, *, activation_id=A, crash_at=None, validation=None):
        release = self.releases / release_name
        if not release.is_dir():
            raise AssertionError(f"missing fixture release {release_name}")

        from_target = os.readlink(self.active) if self.active.is_symlink() else None
        from_inode = os.lstat(self.active).st_ino if self.active.is_symlink() else None
        to_target = f"releases/{release_name}"
        self._write_record(
            activation_id, "pending", 1,
            from_target=from_target, to_target=to_target,
        )
        self._update_record(activation_id, "validating")

        check = self.validation if validation is None else validation
        if check is not None:
            self.validation_calls += 1
            try:
                accepted = check(release)
            except Exception as error:  # a refused validation is evidence, not a crash
                self._update_record(
                    activation_id, "failed", reason=f"validation:{type(error).__name__}",
                )
                return self.record(activation_id)
            if not accepted:
                self._update_record(activation_id, "failed", reason="validation")
                return self.record(activation_id)

        self._update_record(activation_id, "switching")
        temporary = self.root / f".active.tmp.{activation_id}"
        os.symlink(to_target, temporary)
        _fsync_dir(self.root)
        intent = {
            "activation_id": activation_id,
            "from_target": from_target,
            "from_inode": from_inode,
            "to_target": to_target,
            "to_inode": os.lstat(temporary).st_ino,
            "tmp_name": temporary.name,
            "nonce": activation_id,
        }
        _write_json(self.intent_path(activation_id), intent)
        _fsync_dir(self.activation)

        if crash_at == "before_replace":
            raise _InjectedCrash("before replace")
        os.replace(temporary, self.active)
        _fsync_dir(self.root)
        if crash_at == "after_replace":
            raise _InjectedCrash("after replace")

        if from_target is not None:
            previous_tmp = self.root / f".previous.tmp.{activation_id}"
            os.symlink(from_target, previous_tmp)
            os.replace(previous_tmp, self.previous)
            _fsync_dir(self.root)
        self._update_record(activation_id, "active")
        return self.record(activation_id)

    def recover(self, activation_id):
        """Read durable state and classify the pointer. This path has no validation call or child process."""
        try:
            record = self.record(activation_id)
        except (OSError, ValueError, TypeError):
            return {"state": "unknown", "reason": "corrupt_record"}

        intent_path = self.intent_path(activation_id)
        if not intent_path.exists():
            state = record.get("state")
            if state in {"active", "failed", "rolled_back", "unknown"}:
                return record
            self._update_record(activation_id, "failed", reason="interrupted")
            return self.record(activation_id)

        try:
            intent = _read_json(intent_path)
        except (OSError, ValueError, TypeError):
            self._update_record(activation_id, "unknown", reason="corrupt_intent")
            return self.record(activation_id)

        try:
            pointer = _pointer_snapshot(self.active)
        except OSError:
            self._update_record(activation_id, "unknown", reason="pointer_missing")
            return self.record(activation_id)

        if (
            pointer["target"] == intent.get("from_target")
            and (intent.get("from_inode") is None or pointer["inode"] == intent.get("from_inode"))
        ):
            self._update_record(activation_id, "failed", reason="not_switched")
            return self.record(activation_id)

        if pointer["target"] == intent.get("to_target") and pointer["inode"] == intent.get("to_inode"):
            self._update_record(activation_id, "active")
            return self.record(activation_id)

        self._update_record(activation_id, "unknown", reason="pointer_changed")
        return self.record(activation_id)


class _PinnedController:
    """The part of a controller that matters here: resolve once, pin the path, keep using it."""

    def __init__(self, fixture):
        self.fixture = fixture
        self.runtime = None
        self.command = None

    def start(self):
        self.runtime = self.fixture.resolved_active()
        self.command = (
            str(self.runtime / ".venv" / "bin" / "python"),
            str(self.runtime / "sft_stage.py"),
        )
        return self.runtime

    def pin(self, path):
        _write_json(path, {"runtime": str(self.runtime), "command": list(self.command)})

    @classmethod
    def resume(cls, fixture, path):
        body = _read_json(path)
        controller = cls(fixture)
        controller.runtime = Path(body["runtime"])
        controller.command = tuple(body["command"])
        return controller

    def release_payload(self):
        return (self.runtime / "PAYLOAD").read_text(encoding="utf-8")


class ActivationPointerScratchTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="activation-pointer-")))
        self.fixture = _ActivationFixture(self.root)
        self.fixture.seed_release(OLD, "old runtime bytes")
        self.fixture.seed_release(NEW, "new runtime bytes")
        self.fixture.set_pointer(OLD)

    def test_switch_is_atomic_to_a_reader(self):
        before_pointer = _pointer_snapshot(self.fixture.active)
        before_releases = _tree_digest(self.fixture.releases)
        ready_for_switch = threading.Event()
        may_finish = threading.Event()
        finished = threading.Event()
        seen, errors = [], []

        def reader():
            try:
                for index in range(10_000):
                    if index == 100:
                        ready_for_switch.set()
                        may_finish.wait(5)
                    target = os.readlink(self.fixture.active)
                    payload = (self.fixture.active / "PAYLOAD").read_text(encoding="utf-8")
                    seen.append((target, payload))
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)
            finally:
                finished.set()

        thread = threading.Thread(target=reader)
        thread.start()
        self.assertTrue(ready_for_switch.wait(5), "reader did not reach the switch point")
        self.fixture.activate(NEW)
        may_finish.set()
        self.assertTrue(finished.wait(10), "reader did not finish")
        thread.join(1)
        self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(seen), 10_000)
        self.assertEqual({target for target, _ in seen}, {f"releases/{OLD}", f"releases/{NEW}"})
        self.assertEqual({payload for _, payload in seen}, {"old runtime bytes", "new runtime bytes"})
        self.assertEqual(_pointer_snapshot(self.fixture.active)["target"], f"releases/{NEW}")
        self.assertEqual(os.readlink(self.fixture.previous), f"releases/{OLD}")
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)
        self.assertEqual(_pointer_snapshot(self.fixture.active)["mode"], before_pointer["mode"])

    def test_resolved_release_is_pinned_across_a_pointer_switch_and_restart(self):
        pinned = self.root / "attempt.pin"
        controller = _PinnedController(self.fixture)
        self.assertEqual(controller.start(), self.fixture.releases / OLD)
        self.assertEqual(controller.command[0], str(self.fixture.releases / OLD / ".venv" / "bin" / "python"))
        controller.pin(pinned)
        pinned_body = _read_json(pinned)
        self.assertEqual(pinned_body["runtime"], str(self.fixture.releases / OLD))
        self.assertNotIn(str(self.fixture.active), " ".join(pinned_body["command"]))

        self.fixture.activate(NEW)
        self.assertEqual(self.fixture.resolved_active(), self.fixture.releases / NEW)
        self.assertEqual(controller.release_payload(), "old runtime bytes")

        restarted = _PinnedController.resume(self.fixture, pinned)
        self.assertEqual(restarted.runtime, self.fixture.releases / OLD)
        self.assertEqual(restarted.release_payload(), "old runtime bytes")
        self.assertEqual(restarted.command[0], controller.command[0])

        fresh = _PinnedController(self.fixture)
        self.assertEqual(fresh.start(), self.fixture.releases / NEW)
        self.assertEqual(fresh.release_payload(), "new runtime bytes")

    def test_failed_validation_preserves_pointer_and_old_runtime_bytes(self):
        self.fixture.seed_release("r0", "older runtime bytes")
        self.fixture.set_previous("r0")
        before_active = _pointer_snapshot(self.fixture.active)
        before_previous = _pointer_snapshot(self.fixture.previous)
        before_releases = _tree_digest(self.fixture.releases)

        def refuse(_release):
            raise RuntimeError("synthetic validation refusal")

        result = self.fixture.activate(NEW, validation=refuse)
        self.assertEqual(result["state"], "failed")
        self.assertEqual(result["reason"], "validation:RuntimeError")

        self.assertEqual(_pointer_snapshot(self.fixture.active), before_active)
        self.assertEqual(_pointer_snapshot(self.fixture.previous), before_previous)
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)
        self.assertEqual(os.readlink(self.fixture.active), f"releases/{OLD}")
        self.assertFalse((self.root / f".active.tmp.{A}").exists())
        self.assertFalse(self.fixture.intent_path(A).exists())

    def test_crash_before_replace_readback_does_not_validate(self):
        before_pointer = _pointer_snapshot(self.fixture.active)
        before_releases = _tree_digest(self.fixture.releases)
        check = _CountingCheck(accepted=True)

        with self.assertRaises(_InjectedCrash):
            self.fixture.activate(NEW, crash_at="before_replace", validation=check)
        self.assertEqual(len(check.calls), 1)
        self.assertEqual(_pointer_snapshot(self.fixture.active), before_pointer)
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)
        self.assertEqual(self.fixture.record(A)["state"], "switching")

        forbidden = _CountingCheck(accepted=True)
        recoverer = _ActivationFixture(self.root, validation=forbidden)
        recovered = recoverer.recover(A)
        self.assertEqual((recovered["state"], recovered["reason"]), ("failed", "not_switched"))
        self.assertEqual(forbidden.calls, [])
        self.assertEqual(len(check.calls), 1)
        self.assertEqual(_pointer_snapshot(self.fixture.active), before_pointer)
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)

        record_bytes = self.fixture.record_path(A).read_bytes()
        again = recoverer.recover(A)
        self.assertEqual((again["state"], again["reason"]), ("failed", "not_switched"))
        self.assertEqual(self.fixture.record_path(A).read_bytes(), record_bytes)
        self.assertEqual(forbidden.calls, [])

    def test_crash_after_replace_readback_does_not_validate(self):
        before_releases = _tree_digest(self.fixture.releases)
        check = _CountingCheck(accepted=True)

        with self.assertRaises(_InjectedCrash):
            self.fixture.activate(NEW, activation_id=B, crash_at="after_replace", validation=check)
        self.assertEqual(len(check.calls), 1)
        self.assertEqual(_pointer_snapshot(self.fixture.active)["target"], f"releases/{NEW}")
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)
        self.assertEqual(self.fixture.record(B)["state"], "switching")

        forbidden = _CountingCheck(accepted=True)
        recoverer = _ActivationFixture(self.root, validation=forbidden)
        recovered = recoverer.recover(B)
        self.assertEqual(recovered["state"], "active")
        self.assertNotIn("reason", recovered)
        self.assertEqual(forbidden.calls, [])
        self.assertEqual(len(check.calls), 1)
        self.assertEqual(os.readlink(self.fixture.active), f"releases/{NEW}")
        self.assertEqual(_tree_digest(self.fixture.releases), before_releases)

        record_bytes = self.fixture.record_path(B).read_bytes()
        again = recoverer.recover(B)
        self.assertEqual(again["state"], "active")
        self.assertEqual(self.fixture.record_path(B).read_bytes(), record_bytes)
        self.assertEqual(forbidden.calls, [])
