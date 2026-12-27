"""Tests for Milestone 2 #9 & #15: Pluggable RuntimeRegistry, recommendations, and dense-merge export unblock."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modelforge.dataset_contracts import ArtifactRef
from modelforge.deployment_exports import ExportConfig
from modelforge.export_runtime import _merge_base_recipe
from modelforge.runtime_registry import RuntimeRegistry, recommend_engine
from modelforge.training_contracts import (
    BaseModelRef,
    DatasetVersionRef,
    ModelArtifactManifest,
    ModelRecipe,
    ResolvedSftConfig,
    RuntimeFingerprint,
    SftRequest,
    SftSettings,
    TrainingMetrics,
    resolve_sft_request,
)

ROOT = Path(__file__).resolve().parents[1]


class TestRuntimeRegistryAndDenseMerge(unittest.TestCase):
    def test_discovers_all_runtime_manifests_and_recipes(self) -> None:
        reg = RuntimeRegistry(ROOT / "runtimes", platform_tag="linux-x86_64")
        catalog = reg.catalog()
        engine_ids = {e.manifest.engine_id for e in catalog.engines}
        self.assertTrue({"unsloth", "hf_trl", "tabular_ml"}.issubset(engine_ids))

        hf_recipes = reg.load_recipes("hf_trl")
        self.assertIn("qwen2.5-coder-1.5b-instruct-dense-lora", hf_recipes)
        self.assertIn("llama-3.2-1b-instruct-dense-lora", hf_recipes)
        self.assertIn("gemma-3-1b-it-qlora", hf_recipes)
        self.assertIn("qwen3-4b-instruct-qlora", hf_recipes)

        # Legacy Unsloth recipe stays 100% byte-stable without optional M2 fields
        legacy_bytes = (ROOT / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json").read_bytes()
        parsed_legacy = ModelRecipe.model_validate_json(legacy_bytes)
        dumped = json.loads(parsed_legacy.model_dump_json())
        self.assertNotIn("engine_id", dumped)
        self.assertNotIn("dense_merge_base", dumped)

    def test_recommend_engine_matrix(self) -> None:
        self.assertEqual(recommend_engine(method="classical_ml", has_gpu=False).engine_id, "tabular_ml")
        self.assertEqual(recommend_engine(method="dpo", has_gpu=True).engine_id, "hf_trl")
        self.assertEqual(recommend_engine(method="sft", require_dense_export=True, has_gpu=True).engine_id, "hf_trl")
        self.assertEqual(recommend_engine(method="sft", num_gpus=2, has_gpu=True).engine_id, "hf_trl")
        self.assertEqual(recommend_engine(method="sft", has_gpu=True, installed_engines={"unsloth": True}).engine_id, "unsloth")

    def test_dense_merge_base_unblocks_export_for_prequantized_and_dense_recipes(self) -> None:
        gemma = ModelRecipe.model_validate_json(
            (ROOT / "runtimes/hf-trl/recipes/gemma-3-1b-it-qlora.json").read_text(encoding="utf-8")
        )
        self.assertIsNotNone(gemma.dense_merge_base)
        resolved_merge = _merge_base_recipe(gemma)
        self.assertEqual(resolved_merge.base_model.repo_id, "google/gemma-3-1b-it")

        # Build a minimal manifest with gemma (which has dense_merge_base) vs legacy 4-bit (without dense_merge_base)
        legacy = ModelRecipe.model_validate_json(
            (ROOT / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json").read_text(encoding="utf-8")
        )

        def _make_manifest(recipe: ModelRecipe):
            return SimpleNamespace(
                base_model=recipe.base_model,
                resolved_config=SimpleNamespace(recipe=recipe),
            )

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            cfg = ExportConfig(str(fake_py))
            with patch.object(sys, "platform", "linux"):
                # Pre-quantized WITHOUT dense_merge_base -> still safely blocked
                self.assertIsNotNone(cfg.unavailable("merged", manifest=_make_manifest(legacy)))
                # Pre-quantized WITH explicit pinned dense_merge_base -> UNBLOCKED!
                self.assertIsNone(cfg.unavailable("merged", manifest=_make_manifest(gemma)))
                # Dense bf16 LoRA recipe -> UNBLOCKED!
                qwen_dense = ModelRecipe.model_validate_json(
                    (ROOT / "runtimes/hf-trl/recipes/qwen2.5-coder-1.5b-instruct-dense-lora.json").read_text(encoding="utf-8")
                )
                self.assertIsNone(cfg.unavailable("merged", manifest=_make_manifest(qwen_dense)))


if __name__ == "__main__":
    unittest.main()
