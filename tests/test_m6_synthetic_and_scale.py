"""Milestone 6 tests: Failure-Driven Synthetic Data Factory V2, OpenRouter Adapter,
Axolotl YAML Compiler, verl HybridFlow GRPO Contracts, and FastAPI routes (#8, #14).
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from modelforge.api import build_local_app
from modelforge.axolotl_compiler import AxolotlCompileRequest, compile_axolotl_config
from modelforge.dataset_contracts import AssistantMessage, ConversationRow, SourceRow, TextMessage
from modelforge.dataset_store import DatasetStore
from modelforge.failure_synthesis import (
    FailureDiagnostic,
    FailureSynthesisRequest,
    synthesize_failure_dataset,
)
from modelforge.openrouter_adapter import OpenRouterAdapter, ProviderRouting, SpendLimitExceededError
from modelforge.runtime_registry import RuntimeRegistry
from modelforge.verl_contracts import VerlGrpoRequest, compile_verl_spec


def _row(row_id: str, user: str, assistant: str) -> ConversationRow:
    return ConversationRow(
        row_id=row_id,
        source=SourceRow(source_id="src-1", line_number=1),
        messages=(
            TextMessage(role="user", content=user),
            AssistantMessage(role="assistant", content=assistant),
        ),
    )


class TestM6SyntheticAndScale(unittest.TestCase):
    def test_openrouter_adapter_preserves_slashes_preflight_and_spend_ceiling(self) -> None:
        adapter = OpenRouterAdapter(max_spend_usd=0.0005, api_key="sk-test-fake")
        # Slash-delimited model IDs are preserved verbatim
        cap = adapter.preflight_capabilities(
            "anthropic/claude-sonnet-4",
            require_structured_outputs=True,
            require_tool_calling=True,
        )
        self.assertEqual(cap.model_id, "anthropic/claude-sonnet-4")

        # Missing slash on OpenRouter base URL is rejected
        with self.assertRaises(ValueError):
            adapter.preflight_capabilities("claude-sonnet-4")

        # Spend ceiling enforcement blocks expensive projected requests BEFORE network call
        with self.assertRaises(SpendLimitExceededError):
            adapter.complete(
                model_id="anthropic/claude-sonnet-4",
                messages=[{"role": "user", "content": "x" * 4000}],
                max_tokens=2000,
            )

        # Mocked HTTP round-trip preserves exact slash model ID + provider routing + token/USD tracking
        received: list[dict] = []

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=45.0):
            received.append(json.loads(req.data.decode("utf-8")))
            resp = {
                "choices": [{"message": {"content": '{"rows": [{"user": "hi", "assistant": "hello"}]}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }
            return _FakeResp(json.dumps(resp).encode("utf-8"))

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            local_adapter = OpenRouterAdapter(
                api_key="sk-local",
                max_spend_usd=1.0,
            )
            res = local_adapter.complete(
                model_id="anthropic/claude-sonnet-4",
                messages=[{"role": "user", "content": "Generate 1 row"}],
                max_tokens=100,
                routing=ProviderRouting(order=("Anthropic",), allow_fallbacks=False),
                response_format={"type": "json_object"},
            )
            self.assertEqual(res.model_id, "anthropic/claude-sonnet-4")
            self.assertEqual(received[0]["model"], "anthropic/claude-sonnet-4")
            self.assertEqual(received[0]["provider"]["order"], ["Anthropic"])
            self.assertGreater(local_adapter.total_spend_usd, 0.0)
            self.assertEqual(local_adapter.total_prompt_tokens, 50)

    def test_failure_synthesis_zero_leakage_quarantine_and_all_five_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DatasetStore(Path(tmp))
            parent_train = [_row("tr-1", "Existing training prompt", "train-ans")]
            protected_val = [_row("val-1", "Held out validation question?", "val-ans")]
            protected_test = [_row("te-1", "Secret held-out test prompt!", "test-ans")]

            def leaky_generator(_req: FailureSynthesisRequest, _count: int) -> list[dict]:
                return [
                    # Leaked test prompt (different casing & extra whitespace) -> MUST BE QUARANTINED
                    {"messages": [{"role": "user", "content": "  secret   HELD-OUT test prompt! "}, {"role": "assistant", "content": "leaked"}]},
                    # Leaked validation prompt -> MUST BE QUARANTINED
                    {"messages": [{"role": "user", "content": "Held out validation question?"}, {"role": "assistant", "content": "leaked-val"}]},
                    # Duplicate of parent train -> MUST BE QUARANTINED
                    {"messages": [{"role": "user", "content": "Existing training prompt"}, {"role": "assistant", "content": "dup"}]},
                    # Invalid empty assistant -> MUST BE QUARANTINED
                    {"messages": [{"role": "user", "content": "Bad row"}, {"role": "assistant", "content": "   "}]},
                    # Clean novel row 1 -> ACCEPTED
                    {"messages": [{"role": "user", "content": "Novel billing refund edge case #1"}, {"role": "assistant", "content": "billing"}]},
                    # Clean novel row 2 -> ACCEPTED
                    {"messages": [{"role": "user", "content": "Novel billing refund edge case #2"}, {"role": "assistant", "content": "billing"}]},
                ]

            req = FailureSynthesisRequest(
                recipe_mode="structured_tool_use",
                backend="local_simulator",
                target_count=6,
                failures=[
                    FailureDiagnostic(row_id="te-1", kind="json", change="regressed", expected_pattern="billing"),
                ],
            )
            report = synthesize_failure_dataset(
                req,
                datasets=store,
                parent_train_rows=parent_train,
                protected_val_rows=protected_val,
                protected_test_rows=protected_test,
                generator_override=leaky_generator,
            )

            self.assertEqual(report.generated_candidates, 6)
            self.assertEqual(report.quarantined_leakage_rows, 2)
            self.assertEqual(report.quarantined_duplicate_rows, 1)
            self.assertEqual(report.quarantined_invalid_rows, 1)
            self.assertEqual(report.accepted_synthetic_rows, 2)
            self.assertEqual(report.total_published_rows, 3)  # 1 parent + 2 accepted synth

            # Verify zero test or validation prompts exist in the published immutable Dataset v2
            ref = store.get_version_ref(report.published_dataset_id, report.published_version_id)
            self.assertIsNotNone(ref)
            manifest = store.read_manifest(ref)
            published_prompts: list[str] = []
            for shard in manifest.shards:
                with store.artifacts.open(shard.artifact) as stream:
                    for line in stream:
                        r = ConversationRow.model_validate_json(line)
                        published_prompts.append(r.messages[0].content.lower())
            self.assertEqual(len(published_prompts), 3)
            for p in published_prompts:
                self.assertNotIn("secret", p)
                self.assertNotIn("validation question", p)

            # Verify all 5 built-in recipe modes generate valid datasets offline
            for mode in ("general_chat", "document_rag", "code_specialist", "structured_tool_use", "reasoning_cot"):
                r2 = synthesize_failure_dataset(
                    FailureSynthesisRequest(recipe_mode=mode, target_count=3),
                    datasets=store,
                    protected_test_rows=protected_test,
                )
                self.assertEqual(r2.accepted_synthetic_rows, 3)
                self.assertEqual(r2.quarantined_leakage_rows, 0)

    def test_axolotl_compiler_and_verl_contracts_and_registry(self) -> None:
        # Axolotl compiler: ZeRO-2, ZeRO-3, FSDP + multimodal + deterministic SHA-256
        zero3 = compile_axolotl_config(
            AxolotlCompileRequest(
                base_model_repo_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                base_model_revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
                distributed="deepspeed_zero3",
                sample_packing=True,
                multimodal=True,
            )
        )
        zero3_again = compile_axolotl_config(
            AxolotlCompileRequest(
                base_model_repo_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                base_model_revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
                distributed="deepspeed_zero3",
                sample_packing=True,
                multimodal=True,
            )
        )
        self.assertEqual(zero3.config_sha256, zero3_again.config_sha256)
        self.assertEqual(zero3.config_dict["deepspeed"], "deepspeed_configs/zero3_bf16.json")
        self.assertTrue(zero3.config_dict["sample_packing"])
        self.assertEqual(zero3.config_dict["processor_type"], "AutoProcessor")
        self.assertIn("deepspeed_configs/zero3_bf16.json", zero3.yaml_text)

        fsdp = compile_axolotl_config(
            AxolotlCompileRequest(
                base_model_repo_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                base_model_revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
                distributed="fsdp",
                load_in_4bit=False,
            )
        )
        self.assertEqual(fsdp.config_dict["fsdp"], ["full_shard", "auto_wrap"])
        self.assertEqual(fsdp.config_dict["adapter"], "lora")

        # verl HybridFlow GRPO spec pins reward script SHA-256 & linux_bwrap_no_net
        reward_sha = "a" * 64
        verl = compile_verl_spec(
            VerlGrpoRequest(
                algorithm="grpo",
                base_model_repo_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                base_model_revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
                rollout_engine="vllm",
                group_size=8,
                kl_coef=0.02,
                reward_script_id="verifiable_json_reward",
                reward_script_sha256=reward_sha,
            )
        )
        self.assertEqual(verl.reward_script_sha256, reward_sha)
        self.assertEqual(verl.config["reward_verifier"]["sandbox"], "linux_bwrap_no_net")
        self.assertIn("actor_rollout_ref.rollout.n=8", verl.hydra_overrides)

        # RuntimeRegistry discovers all 6 engines including axolotl and verl
        reg = RuntimeRegistry(platform_tag="linux-x86_64")
        engine_ids = {s.manifest.engine_id for s in reg.catalog().engines}
        self.assertTrue({"unsloth", "hf_trl", "tabular_ml", "pytorch_sandbox", "axolotl", "verl"}.issubset(engine_ids))

    def test_synthetic_and_scale_fastapi_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = build_local_app(None, data_dir=Path(tmp))
            with TestClient(app, base_url="http://127.0.0.1:8000") as client:
                # 1. Local simulator failure synthesis creates immutable dataset and persists job
                resp = client.post(
                    "/api/synthetic/failure-batch",
                    json={
                        "recipe_mode": "code_specialist",
                        "backend": "local_simulator",
                        "model_id": "local/simulator",
                        "target_count": 4,
                        "failures": [
                            {"row_id": "c-1", "kind": "text", "change": "regressed", "failure_note": "Fix Python edge case"}
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 201, resp.text)
                job = resp.json()
                self.assertEqual(job["accepted_synthetic_rows"], 4)
                self.assertEqual(job["quarantined_leakage_rows"], 0)

                listed = client.get("/api/synthetic/jobs")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(len(listed.json()["jobs"]), 1)

                # 2. External OpenRouter backend without confirm_external_send returns 422
                denied = client.post(
                    "/api/synthetic/failure-batch",
                    json={
                        "recipe_mode": "general_chat",
                        "backend": "openrouter",
                        "model_id": "anthropic/claude-sonnet-4",
                        "confirm_external_send": False,
                        "target_count": 2,
                    },
                )
                self.assertEqual(denied.status_code, 422)

                # 3. Axolotl compile endpoint
                ax = client.post(
                    "/api/runtimes/axolotl/compile",
                    json={
                        "base_model_repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        "base_model_revision": "2e1fd397ee46e1388853d2af2c993145b0f1098a",
                        "distributed": "deepspeed_zero2",
                    },
                )
                self.assertEqual(ax.status_code, 200, ax.text)
                self.assertIn("deepspeed_configs/zero2.json", ax.json()["yaml_text"])

                # 4. verl GRPO compile endpoint
                vl = client.post(
                    "/api/runtimes/verl/compile",
                    json={
                        "base_model_repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        "base_model_revision": "2e1fd397ee46e1388853d2af2c993145b0f1098a",
                        "reward_script_id": "math_verifier",
                        "reward_script_sha256": "b" * 64,
                    },
                )
                self.assertEqual(vl.status_code, 200, vl.text)
                self.assertEqual(vl.json()["algorithm"], "grpo")


if __name__ == "__main__":
    unittest.main()
