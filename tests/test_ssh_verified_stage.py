"""CPU, local-only checks of the stage bytes used by remote-attempt supervisors."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modelforge.sft_stage_pin import VerifiedSftStage
from modelforge.worker_preflight import STAGE_FILE, trainer_sha256
from modelforge.worker_protocol import UnsafeFileError


class VerifiedStageTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.runtime = self.root / "runtime"
        self.runtime.mkdir(mode=0o700)
        self.stage = self.runtime / STAGE_FILE

    def version(self, value):
        source = (
            "import json, sys\n"
            "from modelforge.worker_preflight import STAGE_FILE, stage_runtime_dir, trainer_sha256\n"
            "runtime = stage_runtime_dir(__file__)\n"
            f"print(json.dumps([{value!r}, sys.argv[1], str(runtime), trainer_sha256([runtime / STAGE_FILE])]))\n"
        ).encode()
        self.stage.write_bytes(source)
        return source

    def invoke(self, command, phase):
        self.assertEqual(command[0], sys.executable)
        return subprocess.run(
            [*command[1:], phase, str(self.scratch)], cwd=self.scratch, capture_output=True, text=True,
            timeout=5, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )

    def test_runtime_rotation_cannot_change_an_existing_attempts_stage_bytes_or_evidence(self):
        original = self.version("original")
        fingerprint = trainer_sha256([self.stage])
        pinned = VerifiedSftStage.read(self.stage, self.scratch, sha256(original).hexdigest())
        self.assertEqual(tuple(self.scratch.iterdir()), ())  # Readiness doesn't install a version.
        command = pinned.command(self.scratch)
        self.assertEqual(command, pinned.command(self.scratch))  # Idempotent, no replacement.
        first = self.invoke(command, "preflight")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(json.loads(first.stdout), ["original", "preflight", str(self.runtime), fingerprint])

        replacement = self.version("updated")
        replacement_fingerprint = trainer_sha256([self.stage])
        with self.assertRaises(UnsafeFileError):
            VerifiedSftStage.read(self.stage, self.scratch, pinned.digest)
        next_command = VerifiedSftStage.read(self.stage, self.scratch, sha256(replacement).hexdigest()).command(self.scratch)
        self.assertNotEqual(command, next_command)
        for phase in ("train", "verify"):
            old = self.invoke(command, phase)
            new = self.invoke(next_command, phase)
            self.assertEqual(old.returncode, 0, old.stderr)
            self.assertEqual(new.returncode, 0, new.stderr)
            self.assertEqual(json.loads(old.stdout), ["original", phase, str(self.runtime), fingerprint])
            self.assertEqual(json.loads(new.stdout), ["updated", phase, str(self.runtime), replacement_fingerprint])

    def test_changed_retained_version_is_refused_without_running_a_stage(self):
        original = self.version("original")
        pinned = VerifiedSftStage.read(self.stage, self.scratch, sha256(original).hexdigest())
        command = pinned.command(self.scratch)
        retained = Path(command[-3])
        retained.write_bytes(b"# damaged retained file")
        reply = self.invoke(command, "train")
        self.assertEqual((reply.returncode, reply.stdout), (2, ""))
        with self.assertRaises(UnsafeFileError):
            pinned.command(self.scratch)
