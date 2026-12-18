"""Loopback Chromium fixture: real Apply routes and activation, no real installer."""

import atexit
import os
from pathlib import Path
from unittest.mock import patch

from modelforge import runtime_apply_api
from modelforge.api import build_local_app
from modelforge.runtime_apply_api import RuntimeApplyService, TrustedRelease

from test_install_runner import exited
from test_runtime_activation import Activation, NAME


def create():
    fixture = Activation("test_success_switches_to_a_runtime_the_real_interface_accepts")
    atexit.register(fixture.doCleanups)
    fixture.setUp()
    start = fixture.runner.start

    def complete(job_id, plan):
        start(job_id, plan)
        python = Path(plan.venv) / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\nexit 0\n")
        python.chmod(0o700)
        fixture.runner.status = exited(0)

    fixture.runner.start = complete
    if os.environ.get("MODELFORGE_TEST_APPLY_PENDING") == "1":
        original = fixture.orch._clear

        def fail_once(job_id):
            fixture.orch._clear = original
            raise OSError("Fixture interrupted before writing launch intent")

        fixture.orch._clear = fail_once
    with patch.object(runtime_apply_api, "_is_linux", return_value=True):
        service = RuntimeApplyService(fixture.orch, TrustedRelease(fixture.source, NAME, fixture.inputs))
    return build_local_app(None, runtime_apply=service)
