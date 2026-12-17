"""Exercise the prompt API and same-input generation without a GPU."""

import io
import os
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from local_client import TestClient

from modelforge.api import create_app
from modelforge.playground_api import PromptPlayground
from modelforge.playground_contracts import PLAYGROUND_INPUT_BYTES, PlaygroundFailure, PlaygroundPrompt, PlaygroundReply
from modelforge.playground_worker import compare
from modelforge.sft_jobs import SftCoordinator
from modelforge.training_contracts import RuntimeFingerprint


def runtime():
    return RuntimeFingerprint(runtime_id="example-runtime", packages={"torch": "fixture"})


class PlaygroundRouteTests(TestCase):
    def test_only_opt_in_local_prompt_sent_to_service(self):
        service = Mock()
        service.compare.return_value = PlaygroundFailure(code="base_unavailable")
        with TestClient(create_app(prompt_playground=service)) as client:
            pos = "/api/playground/adapter-1"
            options = client.get("/api/playground/availability")
            self.assertEqual(options.json(), {"available": True})
            self.assertEqual(options.headers["cache-control"], "no-store")
            self.assertEqual(client.post(pos, json={"prompt": "Private prompt"}, headers={
                "Origin": "https://other.example",
            }).status_code, 403)
            for invalid in ({"prompt": " "}, {"prompt": "Private prompt", "unsupported": True},
                            {"prompt": "Private prompt", "max_new_tokens": 513}):
                response = client.post(pos, json=invalid)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("Private prompt", response.text)
            oversized = client.post(pos, content=b" " * (PLAYGROUND_INPUT_BYTES + 1),
                                    headers={"Content-Type": "application/json"})
            self.assertEqual(oversized.status_code, 422)
            service.compare.assert_not_called()
            response = client.post(pos, json={"prompt": "Private prompt", "max_new_tokens": 64})
            self.assertEqual((response.status_code, response.json()["code"]), (409, "base_unavailable"))
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertNotIn("Private prompt", response.text)
            service.compare.assert_called_once_with("adapter-1", PlaygroundPrompt(prompt="Private prompt", max_new_tokens=64))

    def test_not_available_without_a_matching_runtime(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/playground/availability").json(), {"available": False})
            result = client.post("/api/playground/adapter-1", json={"prompt": "Private prompt"})
            self.assertEqual((result.status_code, result.json()["code"]), (503, "unavailable"))


class PlaygroundServiceTests(TestCase):
    def test_training_defers_new_local_claims_while_prompt_comparison_holds_gate(self):
        gate = Lock()
        ledger = Mock()
        ledger.training_attempts.return_value = ()
        ledger.artifacts.root = Path("/unused-ephemeral-playground-test")
        host = Mock(worker_id="local")
        coordinator = SftCoordinator(ledger, Mock(), host, local_claim_gate=gate)
        with patch.object(coordinator, "_clean_finished"), gate:
            self.assertFalse(coordinator.tick())
        ledger.claim_training.assert_not_called()
        with patch.object(coordinator, "_clean_finished"):
            coordinator.tick()
        ledger.claim_training.assert_called_once()

    def test_service_refuses_gpu_while_training_owns_it(self):
        ledger, gate = Mock(), Lock()
        service = PromptPlayground(ledger, Path("/python"), Path("/runtime"), gate)
        prompt = PlaygroundPrompt(prompt="Hello")
        with gate:
            self.assertEqual(service.compare("r", prompt).code, "gpu_busy")
        ledger.training_attempts.return_value = ("live",)
        self.assertEqual(service.compare("r", prompt).code, "gpu_busy")
        ledger.get.assert_not_called()
        self.assertFalse(gate.locked())

    def test_worker_receives_verified_adapter_and_no_explicit_online_credentials(self):
        ledger, gate = Mock(), Lock()
        ledger.training_attempts.return_value = ()
        ledger.artifacts.root = Path("/unused-ephemeral-playground-test")
        ledger.get.return_value = SimpleNamespace(state="succeeded", kind="sft", artifact="a", attempt_id="t")
        manifest = SimpleNamespace(
            files=tuple(SimpleNamespace(path=name, artifact=name) for name in (
                "adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
            )),
            resolved_config=Mock(),
        )
        store = ledger.artifacts
        store.open.side_effect = lambda name: io.BytesIO(name.encode())
        spec = SimpleNamespace(model_dump_json=lambda: '{"prompt":"private message"}')
        service = PromptPlayground(ledger, Path("/test/python"), Path("/runtime"), gate)
        runtime_result = PlaygroundFailure(code="runtime_mismatch")
        proc = Mock(returncode=0)

        def opened(args, **kwargs):
            self.assertEqual(args[1:4], ["-P", "-m", "modelforge.playground_worker"])
            self.assertNotIn("private message", str(args))
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")
            self.assertNotIn("HF_TOKEN", kwargs["env"])
            self.assertTrue(kwargs["start_new_session"])
            self.assertEqual({file.name for file in Path(args[5]).iterdir()},
                             {"adapter_config.json", "adapter_model.safetensors"})
            proc.reply_fd = int(args[6])
            return proc

        def communicated(input, *, timeout):
            self.assertIn(b"private message", input)
            self.assertGreater(timeout, 0)
            os.write(proc.reply_fd, runtime_result.model_dump_json().encode())

        proc.communicate.side_effect = communicated
        with open(os.devnull) as guard, \
             patch("modelforge.playground_api.read_published_model", return_value=(b"", manifest)), \
             patch("modelforge.playground_api.check_export_readiness"), \
             patch("modelforge.playground_api.PlaygroundSpec", return_value=spec), \
             patch("modelforge.playground_api.gpu_lock_path", return_value=Path("/unused")), \
             patch("modelforge.playground_api.try_lock", side_effect=lambda _: os.dup(guard.fileno())), \
             patch("modelforge.playground_api.subprocess.Popen", side_effect=opened):
            result = service.compare("r", PlaygroundPrompt(prompt="private message"))
        self.assertEqual(result, runtime_result)
        self.assertFalse(gate.locked())


class PlaygroundWorkerTests(TestCase):
    def test_base_and_adapter_use_same_pinned_inputs_and_limits(self):
        recipe = SimpleNamespace(max_seq_length_limit=100)
        spec = SimpleNamespace(
            request=PlaygroundPrompt(prompt="Example", max_new_tokens=12),
            config=SimpleNamespace(recipe=recipe, precision="fp16", settings=SimpleNamespace(quantization="4bit")),
        )
        inputs = Mock()
        inputs.__getitem__ = Mock(return_value=SimpleNamespace(shape=(1, 12)))
        base = Mock(max_seq_length=100)
        tuned = Mock()
        tokenizer = Mock(return_value=inputs)
        helpers = SimpleNamespace(for_inference=Mock())
        snapshot = Path("/cache")
        checked = SimpleNamespace(issues=(), runtime=runtime(), precision="bf16")
        with patch.dict("sys.modules", {"unsloth": SimpleNamespace(FastLanguageModel=helpers), "torch": Mock()}), \
             patch("modelforge.playground_worker.check_runtime", return_value=checked), \
             patch("modelforge.playground_worker.find_base_snapshot", return_value=snapshot), \
             patch("modelforge.playground_worker.load_tokenizer", return_value=tokenizer), \
             patch("modelforge.playground_worker.load_base", return_value=base) as load_base, \
             patch("modelforge.playground_worker.load_adapter", return_value=tuned) as load_adapter, \
             patch("modelforge.playground_worker.render_chat", return_value="Rendered") as render, \
             patch("modelforge.playground_worker._generate", side_effect=(
                 PlaygroundReply(text="Base", finish="stop"), PlaygroundReply(text="Tuned", finish="length"),
             )) as generate:
            result = compare(spec, Path("/runtime"), Path("/adapter"))
        self.assertEqual((result.base.text, result.tuned.text), ("Base", "Tuned"))
        self.assertEqual(render.call_args.args[2][0].content, "Example")
        self.assertEqual(load_base.call_args.kwargs["precision"], "fp16")
        self.assertEqual(load_base.call_args.kwargs["quantization"], "4bit")
        self.assertEqual(load_base.call_args.kwargs["max_seq_length"], 24)
        load_adapter.assert_called_once_with(base, Path("/adapter"))
        calls = [invocation.args for invocation in generate.call_args_list]
        self.assertEqual([call[0] for call in calls], [base, tuned])
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertEqual(calls[0][-1], 12)
