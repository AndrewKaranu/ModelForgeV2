import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from local_client import TestClient
from test_unsloth_worker import WorkerTestCase
from modelforge.api import local_app
from modelforge import benchmark_api as api
from modelforge.benchmark_canary import Case, CaseEvidence
from modelforge.benchmark_canary_errors import CanaryRefused
from modelforge.benchmark_jobs import Journal, Stop


class Checkpoints(TestCase):
    def test_saved_case_reopens_only_under_same_execution(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            case = Case("arc_challenge",0,"ABC",{"id":"ABC"})
            evidence = CaseEvidence(key=case.key,input_sha256=case.input_sha256,state="scored",likelihoods=(-1.,-2.))
            journal = Journal(folder)
            checkpoint = journal.bind("a"*64,"base")
            self.assertIsNone(checkpoint(case,None))
            checkpoint(case,evidence)
            journal.db.close()
            again = Journal(folder)
            self.addCleanup(again.db.close)
            self.assertEqual(again.bind("a"*64,"base")(case,None),evidence)
            self.assertIsNone(again.bind("a"*64,"adapter")(case,None))
            with self.assertRaises(CanaryRefused):
                again.bind("b"*64,"base")
            (folder/"stop").touch()
            with self.assertRaises(Stop):
                again.bind("a"*64,"base")(case,None)


class BenchAPI(WorkerTestCase):
    def test_user_run_artifact_setup_submit_retry_and_restart(self):
        run = self.finish(self.submit())
        self.assert_succeeded(run)
        path = f"/api/runs/{run.run_id}/benchmarks"
        payload = {"scope":"diagnostic","task":"both","request_id":str(uuid4())}
        with TestClient(local_app()) as client, patch.object(api,"paths",return_value=None):
            self.assertFalse(client.get(path).json()["ready"])
            self.assertEqual(client.post(path,json=payload).status_code,409)
            self.assertEqual(client.post(path,json={**payload,"task":"custom_yaml"}).status_code,422)
        with TestClient(local_app()) as client, patch.object(api,"paths",return_value=[Path("/unused")]*4), patch.object(api,"launch") as opened:
            first=client.post(path,json=payload)
            self.assertEqual(first.status_code,202,first.text)
            folder=opened.call_args.args[0]
            self.assertTrue((folder/"adapter.zip").is_file())
            self.assertEqual(client.post(path,json=payload).status_code,202)
            self.assertEqual(client.post(path,json={**payload,"scope":"full"}).status_code,409)
            self.assertEqual(opened.call_count,1)
        with TestClient(local_app()) as client:
            job=client.get(path).json()["jobs"][0]
            self.assertEqual(job["status"],"interrupted")
            self.assertEqual(job["id"],payload["request_id"])
            self.assertEqual(client.get(path+"/"+job["id"]+"/report").status_code,404)
