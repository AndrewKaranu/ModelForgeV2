"""Optional real CPU tests: run the production worker in fresh interpreters."""

import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import skipUnless

from modelforge.export_runtime import INVALID_OUTPUT, UNSUPPORTED_BASE
from modelforge.export_weights import inspect_weights
from test_unsloth_worker import WorkerTestCase

_CPU_PYTHON = os.environ.get("MODELFORGE_EXPORT_CPU_PYTHON")
_FIXTURE = str(Path(__file__).with_name("export_cpu_fixture.py").absolute())
_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"


@skipUnless(_CPU_PYTHON, "set MODELFORGE_EXPORT_CPU_PYTHON to the isolated locked CPU test runtime")
class RealCpuExportTests(WorkerTestCase):
    def test_llama_and_qwen_dense_merges_survive_fresh_reload_and_match_adapters(self):
        artifact = self.assert_succeeded(self.finish(self.submit()))
        for family in ("llama", "qwen3"):
            with self.subTest(family=family), TemporaryDirectory() as scratch:
                root = Path(scratch).resolve()
                revision = "ad" * 20
                repo = f"fixture/dense-{family}"
                config = artifact.resolved_config
                recipe = config.recipe
                config = config.model_copy(update={"recipe": recipe.model_copy(update={
                    "base_model": recipe.base_model.model_copy(update={"repo_id": repo, "revision": revision}),
                    "tokenizer_revision": revision, "chat_template_sha256": sha256(_TEMPLATE.encode()).hexdigest(),
                })})
                config = config.model_copy(update={"config_sha256": config.fingerprint()})
                raw = root / "source.json"
                raw.write_text(artifact.model_copy(update={"resolved_config": config}).model_dump_json())
                adapter, merged = root / "adapter", root / "merged"
                hub = str(root / "hub")
                env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str(root),
                       "HF_HUB_CACHE": hub, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

                def run(*arguments, code=0):
                    process = subprocess.run(
                        [_CPU_PYTHON, "-I", *map(str, arguments)], env=env, cwd=root,
                        capture_output=True, text=True, timeout=90, check=False,
                    )
                    self.assertEqual(process.returncode, code, process.stdout[-4000:] + process.stderr[-4000:])

                def stage(mode, *, code=0):
                    run("-m", "modelforge.export_runtime", mode, adapter, raw, merged, code=code)

                run(_FIXTURE, "make", root, family, repo, revision, _TEMPLATE, config.precision)
                stage("merge")
                self.assertGreater(inspect_weights(merged), 0)
                stage("verify")
                run(_FIXTURE, "compare", root, repo, revision, config.precision)
                weights = merged / "model.safetensors"
                original_weights = weights.read_bytes()
                run(_FIXTURE, "retype", weights)
                self.assertGreater(inspect_weights(merged), 0)  # Structurally valid, but stored in the wrong native dtype.
                stage("verify", code=INVALID_OUTPUT)
                weights.write_bytes(original_weights)
                run(_FIXTURE, "drift", weights)
                self.assertGreater(inspect_weights(merged), 0)  # Loadable, finite, but not the trained adapter.
                stage("verify", code=INVALID_OUTPUT)
                weights.write_bytes(original_weights)
                run(_FIXTURE, "damage", weights)
                self.assertGreater(inspect_weights(merged), 0)  # Headers alone cannot detect the missing projection.
                stage("verify", code=INVALID_OUTPUT)
                base_config = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / "config.json"
                data = json.loads(base_config.read_bytes())
                data["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
                base_config.write_text(json.dumps(data))
                stage("merge", code=UNSUPPORTED_BASE)
