"""Exercise the prompt API and same-input generation without a GPU."""

import asyncio
import io
import os
import signal
import subprocess
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import ANY, Mock, patch

from local_client import TestClient
from starlette.requests import Request

from modelforge.api import create_app
from modelforge.greedy_decode import DecodeError, decode_greedy
from modelforge.playground_api import PromptPlayground, _run_process, compare_prompt
from modelforge.playground_contracts import PLAYGROUND_INPUT_BYTES, PlaygroundFailure, PlaygroundPrompt, PlaygroundReply
from modelforge.playground_worker import PlaygroundRefused, compare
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
            service.compare.assert_called_once_with("adapter-1", PlaygroundPrompt(prompt="Private prompt", max_new_tokens=64), stopped=ANY)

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
        ledger.training_attempts.return_value = (SimpleNamespace(worker_id="local"),)
        self.assertEqual(service.compare("r", prompt).code, "gpu_busy")
        ledger.get.assert_not_called()
        self.assertFalse(gate.locked())
        ledger.training_attempts.return_value = (SimpleNamespace(worker_id="ssh-test"),)
        with patch.object(service, "_compare", return_value=PlaygroundFailure(code="adapter_unavailable")) as offloaded:
            self.assertEqual(service.compare("r", prompt).code, "adapter_unavailable")
        offloaded.assert_called_once()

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
        tuned = Mock(max_seq_length=100)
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
            inputs.__getitem__.return_value = SimpleNamespace(shape=(1, 89))
            with self.assertRaises(PlaygroundRefused) as too_long:
                compare(spec, Path("/runtime"), Path("/adapter"))
            self.assertEqual(too_long.exception.failure.code, "prompt_too_long")
            load_base.assert_not_called()
            inputs.__getitem__.return_value = SimpleNamespace(shape=(1, 12))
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


class PlaygroundDisconnectTests(IsolatedAsyncioTestCase):
    async def test_client_disconnect_is_forwarded_to_the_running_service(self):
        first = True
        service = Mock()

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": b'{"prompt":"Example"}', "more_body": False}
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        def compare(run_id, prompt, *, stopped):
            self.assertEqual((run_id, prompt.prompt), ("r", "Example"))
            self.assertTrue(stopped.wait(1))
            return PlaygroundFailure(code="cancelled")

        service.compare.side_effect = compare
        request = Request({
            "type": "http", "method": "POST", "headers": [(b"content-type", b"application/json")],
            "app": SimpleNamespace(state=SimpleNamespace(prompt_playground=service)),
        }, receive)
        response = await compare_prompt("r", request)
        self.assertEqual(response.status_code, 409)
        self.assertNotIn(b"Example", response.body)

    def test_only_the_owned_subprocess_group_is_stopped(self):
        stopped = Event()
        process = Mock(pid=123)
        payload = b"not part of the process arguments"

        def started(data, *, timeout):
            self.assertEqual(data, payload)
            self.assertLessEqual(timeout, .25)
            stopped.set()
            raise subprocess.TimeoutExpired("worker", timeout)

        process.communicate.side_effect = started
        with patch("modelforge.playground_api.os.killpg") as signal_group:
            self.assertEqual(_run_process(process, payload, stopped).code, "cancelled")
        signal_group.assert_called_once_with(123, signal.SIGKILL)
        process.wait.assert_called_once_with(timeout=2)
        process.communicate.assert_called_once()


class SharedGreedyTests(TestCase):
    def test_eos_at_the_limit_is_a_stop_not_a_truncation(self):
        inputs = {"input_ids": SimpleNamespace(shape=(1, 3))}
        torch = SimpleNamespace(no_grad=nullcontext)
        tokenizer = Mock(pad_token_id=0)
        tokenizer.decode.return_value = "reply"
        model = Mock(generation_config=SimpleNamespace(eos_token_id=[1, 2]))

        class Sequence:
            def __init__(self, reply):
                self.reply = reply

            def __getitem__(self, index):
                assert index == (0, slice(3, None))
                return self.reply

        for ids, finish in (([3, 2], "stop"), ([3, 4], "length"), ([1], "stop"), ([], "error")):
            model.generate.return_value = SimpleNamespace(sequences=Sequence(ids))
            with self.subTest(ids=ids):
                reply = decode_greedy(model, tokenizer, torch, inputs, 2)
                self.assertEqual((reply.finish, reply.tokens), (finish, len(ids)))
                self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 2)
                self.assertIs(model.generate.call_args.kwargs["do_sample"], False)
        model.generate.return_value = SimpleNamespace(sequences=Sequence([3, 4, 5]))
        with self.assertRaises(DecodeError):
            decode_greedy(model, tokenizer, torch, inputs, 2)
