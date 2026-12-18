"""Exercise the public recipe CLI using an in-memory Hub and no CUDA or credentials."""

import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from modelforge import cli, local_recipes
from modelforge.base_snapshot import HUB_ENDPOINT, find_base_snapshot
from modelforge.local_attempt_host import worker_environment
from modelforge.training_contracts import RuntimeFingerprint
from test_chat_rendering import StandInTokenizer


REPO = "fixture/test-model"
REVISION = "a" * 40
SENTINEL = "SYNTHETIC-SECRET-NOT-A-CREDENTIAL"
META = ("config.json", "tokenizer.json", "tokenizer_config.json")
WEIGHTS = "model.safetensors"


class HubRefused(RuntimeError):
    def __init__(self, status_code):
        self.response = SimpleNamespace(status_code=status_code)
        super().__init__(f"Raw provider error {SENTINEL}")


class CpuProvisioningTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runtime, self.data, self.hf = root / "runtime", root / "data", root / "hub-cache"
        (self.runtime / ".venv" / "bin").mkdir(parents=True)
        (self.runtime / ".venv" / "bin" / "python").touch()
        (self.runtime / "sft_stage.py").touch()
        (self.runtime / "uv.lock").write_text('[[package]]\nname = "unsloth"\nversion = "test"\n')
        self.snapshot_dir = self.hf / "models--fixture--test-model" / "snapshots" / REVISION
        self.config = {"model_type": "llama", "max_position_embeddings": 2048}
        self.returned_pin = REVISION
        self.reject = None
        self.calls, self.commands, self.smokes = [], [], []
        self.hub = ModuleType("huggingface_hub")
        self.hub.constants = SimpleNamespace(HF_HUB_OFFLINE=False)
        self.hub.get_token = lambda: os.environ.get("HF_TOKEN")
        self.hub.HfApi = self.make_api
        self.hub.snapshot_download = self.download
        hub_errors = ModuleType("huggingface_hub.errors")
        hub_errors.HfHubHTTPError = HubRefused
        hub_errors.GatedRepoError = type("GatedRepoError", (HubRefused,), {})
        transformers = ModuleType("transformers")
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=self.tokenizer)
        self.enterContext(patch.dict(sys.modules, {
            "huggingface_hub": self.hub, "huggingface_hub.errors": hub_errors, "transformers": transformers,
        }))
        self.enterContext(patch("modelforge.cli.subprocess.run", side_effect=self.runner))
        self.enterContext(patch("modelforge.local_recipes.signal.signal"))
        self.enterContext(patch("modelforge.local_recipes.check_host", return_value=()))
        self.enterContext(patch("modelforge.local_recipes._verification_context",
                                return_value=("fixture-machine", "fixture-gpu", "fixture-trainer")))
        self.enterContext(patch("modelforge.local_recipes._smoke", side_effect=self.smoke))

    def make_api(self, *, endpoint, token):
        self.calls.append(("api", endpoint, token))
        return SimpleNamespace(model_info=self.model_info)

    def model_info(self, repo, *, revision, token):
        self.calls.append(("info", repo, revision, token))
        return SimpleNamespace(sha=self.returned_pin, siblings=[SimpleNamespace(rfilename=WEIGHTS)])

    def tokenizer(self, folder, **kwargs):
        self.calls.append(("tokenizer", kwargs))
        result = StandInTokenizer()
        result.is_fast = True
        return result

    def download(self, repo=None, **kwargs):
        self.calls.append(("snapshot", repo or kwargs.get("repo_id"), kwargs))
        if kwargs.get("local_files_only"):
            if not self.snapshot_dir.exists():
                raise RuntimeError(f"Raw local cache error {SENTINEL}")
            return str(self.snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        for name in META:
            (self.snapshot_dir / name).write_text(json.dumps(self.config if name == "config.json" else {}))
        if WEIGHTS in kwargs["allow_patterns"]:
            if self.reject is not None:
                try:
                    raise HubRefused(self.reject)
                except HubRefused as denied:
                    raise RuntimeError(f"Raw snapshot error {SENTINEL}") from denied
            (self.snapshot_dir / WEIGHTS).write_bytes(b"synthetic weights")
        return str(self.snapshot_dir)

    def runner(self, command, *, env, **_kwargs):
        self.commands.append((command, env))
        self.assertEqual(command[3], "modelforge.local_recipes")
        out, err = StringIO(), StringIO()
        with patch.dict(os.environ, env, clear=True), redirect_stdout(out), redirect_stderr(err):
            self.hub.constants.HF_HUB_OFFLINE = env.get("HF_HUB_OFFLINE") == "1"
            status = local_recipes.main(command[4:])
        return CompletedProcess(command, status, out.getvalue(), err.getvalue())

    def smoke(self, recipe, runtime, scratch, timeout):
        self.smokes.append(recipe)
        self.assertTrue((self.snapshot_dir / WEIGHTS).exists())
        self.assertNotIn("HF_TOKEN", worker_environment())
        self.assertNotIn("HF_TOKEN_PATH", worker_environment())
        self.assertEqual(find_base_snapshot(recipe), self.snapshot_dir)
        return SimpleNamespace(runtime=RuntimeFingerprint(
            runtime_id=recipe.runtime_id, packages={"modelforge_trainer": "fixture-trainer"},
        ))

    def invoke(self, *args, token=SENTINEL, offline=False):
        out, err = StringIO(), StringIO()
        env = {
            "MODELFORGE_SFT_RUNTIME": str(self.runtime), "MODELFORGE_DATA_DIR": str(self.data),
            "HF_HUB_OFFLINE": "1" if offline else "0",
        }
        if token is not None:
            env["HF_TOKEN"] = token
        status = cli.main(["recipe", *args], environ=env, stdout=out, stderr=err)
        shown = out.getvalue() + err.getvalue()
        self.assertNotIn(SENTINEL, shown)
        return status, shown

    def read_record(self):
        (record,) = (self.data / "local-recipes").glob("*.json")
        self.assertNotIn(SENTINEL, record.read_text())
        return local_recipes.LocalRecipeRecord.model_validate_json(record.read_bytes())

    def test_fresh_setup_only_forwards_opted_in_read_token_to_pinned_hub(self):
        self.assertFalse(self.snapshot_dir.exists())
        code, shown = self.invoke("setup", REPO, "--revision", REVISION, "--use-hf-token")
        self.assertEqual(code, 0, shown)
        self.assertIn("works on this machine", shown)
        self.assertEqual(self.read_record().recipe.status, "verified")
        self.assertEqual(self.read_record().recipe.base_model.revision, REVISION)
        self.assertEqual(len(self.smokes), 1)
        self.assertEqual([call for call in self.calls if call[0] in ("api", "info")], [
            ("api", HUB_ENDPOINT, False), ("info", REPO, REVISION, SENTINEL),
        ])
        self.assertEqual([call[1] for call in self.calls if call[0] == "tokenizer"], [
            {"local_files_only": True, "trust_remote_code": False, "token": False},
        ])
        meta, full, cached = [call[2] for call in self.calls if call[0] == "snapshot"]
        for request in (meta, full):
            self.assertEqual((request["endpoint"], request["revision"], request["token"]), (HUB_ENDPOINT, REVISION, SENTINEL))
            self.assertFalse({"*.py", "*.bin", "*.pt", "*"} & set(request["allow_patterns"]))
        self.assertNotIn(WEIGHTS, meta["allow_patterns"])
        self.assertIn(WEIGHTS, full["allow_patterns"])
        self.assertTrue(cached["local_files_only"])
        self.assertIs(cached["token"], False)
        self.assertFalse(any(SENTINEL in arg for arg in self.commands[0][0]))

    def test_failed_download_leaves_untested_and_cli_explains_access(self):
        self.reject = 403
        code, shown = self.invoke("setup", REPO, "--revision", REVISION, "--use-hf-token")
        self.assertEqual(code, 1)
        self.assertIn("Hugging Face denied access", shown)
        self.assertIn("hf auth login", shown)
        self.assertIn("--use-hf-token", shown)
        self.assertNotIn("Raw provider", shown)
        self.assertNotIn("Raw snapshot", shown)
        self.assertFalse(self.smokes)
        record = self.read_record()
        self.assertEqual(record.recipe.status, "unverified")
        self.assertIsNone(record.runtime)
        code, shown = self.invoke("verify", record.recipe.recipe_id, "--use-hf-token", token=None)
        self.assertEqual(code, 1)
        self.assertIn("No Hugging Face token", shown)

    def test_wrong_explicit_revision_refuses_before_downloading(self):
        self.returned_pin = "b" * 40
        code, shown = self.invoke("add", REPO, "--revision", REVISION)
        self.assertEqual(code, 1)
        self.assertIn("different commit", shown)
        self.assertNotIn("HF_TOKEN", self.commands[0][1])
        self.assertEqual([call[0] for call in self.calls], ["api", "info"])
        self.assertFalse(self.data.exists())

    def test_model_format_refusals_keep_the_safety_gate(self):
        for config, message in (
            ({"auto_map": {"AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"}}, "custom Python code"),
            ({"quantization_config": {"quant_method": "mxfp4"}}, "has not qualified that training path"),
        ):
            with self.subTest(config=config):
                self.config.update(config)
                self.calls.clear()
                code, shown = self.invoke("add", REPO, "--revision", REVISION)
                self.assertEqual(code, 1)
                self.assertIn(message, shown)
                self.assertFalse(self.data.exists())
                self.assertNotIn("tokenizer", [call[0] for call in self.calls])
                for key in config:
                    del self.config[key]

    def test_offline_metadata_only_cache_explains_verify_and_strips_opted_in_token(self):
        self.assertEqual(self.invoke("add", REPO, "--revision", REVISION)[0], 0)
        self.assertFalse((self.snapshot_dir / WEIGHTS).exists())
        code, shown = self.invoke("verify", self.read_record().recipe.recipe_id, "--use-hf-token", offline=True)
        self.assertEqual(code, 1)
        self.assertIn("incomplete", shown)
        self.assertIn("modelforge recipe verify", shown)
        self.assertIn("cache settings", shown)
        self.assertIs(self.calls[-1][2]["token"], False)
        self.assertTrue(self.calls[-1][2]["local_files_only"])
        self.assertFalse(self.smokes)
