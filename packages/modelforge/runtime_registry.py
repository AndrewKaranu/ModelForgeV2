"""Pluggable Multi-Engine Runtime Registry & Engine Recommendation (#9).

Discovers declarative `runtime.json` manifests across `runtimes/<engine_id>/` while keeping
`MODELFORGE_SFT_RUNTIME` automatically mapped to `unsloth` for 100% backward compatibility.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt

from .dataset_contracts import NonBlank, _Contract
from .training_contracts import ModelRecipe

EngineId = Literal["unsloth", "hf_trl", "tabular_ml", "pytorch_sandbox", "axolotl", "verl"]
TrainingMethod = Literal["sft", "dpo", "orpo", "kto", "simpo", "grpo", "classical_ml", "custom_script"]
ExportTarget = Literal["adapter_zip", "merged", "gguf", "ollama", "joblib"]

REPO_RUNTIMES_DIR = Path(__file__).resolve().parents[2] / "runtimes"


def current_platform_tag() -> str:
    system = sys.platform
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine
    if system == "darwin":
        return f"darwin-{arch}"
    if system.startswith("linux"):
        return f"linux-{arch}"
    return f"{system}-{arch}"


class RuntimeManifest(_Contract):
    """Declarative `runtime.json` shipped inside each `runtimes/<engine_id>/` directory."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    engine_id: EngineId
    display_name: NonBlank
    description: NonBlank
    platforms: Annotated[tuple[NonBlank, ...], Field(min_length=1)]
    requires_gpu: bool
    supported_methods: Annotated[tuple[TrainingMethod, ...], Field(min_length=1)]
    supported_export_targets: Annotated[tuple[ExportTarget, ...], Field(min_length=1)]
    stage_entrypoint: NonBlank
    eval_entrypoint: NonBlank | None = None
    recipe_dirs: tuple[NonBlank, ...] = ("recipes",)
    install_hint: NonBlank


class RuntimeEngineStatus(_Contract):
    manifest: RuntimeManifest
    installed: bool
    platform_supported: bool
    usable: bool
    recipe_count: NonNegativeInt
    recipe_ids: tuple[NonBlank, ...] = ()
    detail: NonBlank


class EngineRecommendation(_Contract):
    engine_id: EngineId
    method: TrainingMethod
    rationale: NonBlank
    fallback_engine_id: EngineId | None = None


class RuntimeCatalogResponse(_Contract):
    platform: NonBlank
    engines: tuple[RuntimeEngineStatus, ...]
    recipes: tuple[ModelRecipe, ...]


class RuntimeRegistry:
    """Discovers and manages pluggable ModelForge training & evaluation runtimes."""

    def __init__(
        self,
        runtimes_root: Path | None = None,
        *,
        legacy_sft_runtime: Path | None = None,
        platform_tag: str | None = None,
    ) -> None:
        self.runtimes_root = (runtimes_root or REPO_RUNTIMES_DIR).expanduser().resolve()
        self.legacy_sft_runtime = legacy_sft_runtime.expanduser().resolve() if legacy_sft_runtime else None
        self.platform_tag = platform_tag or current_platform_tag()
        self._manifests: dict[EngineId, tuple[Path, RuntimeManifest]] = {}
        self.refresh()

    def refresh(self) -> None:
        self._manifests.clear()
        if self.runtimes_root.is_dir():
            for child in sorted(self.runtimes_root.iterdir()):
                manifest_file = child / "runtime.json"
                if child.is_dir() and manifest_file.is_file():
                    manifest = RuntimeManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
                    self._manifests[manifest.engine_id] = (child, manifest)
        # Backward-compat: map explicit MODELFORGE_SFT_RUNTIME to `unsloth`
        if self.legacy_sft_runtime is not None and self.legacy_sft_runtime.is_dir():
            manifest_file = self.legacy_sft_runtime / "runtime.json"
            if manifest_file.is_file():
                manifest = RuntimeManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
                self._manifests[manifest.engine_id] = (self.legacy_sft_runtime, manifest)
            elif "unsloth" in self._manifests:
                _, manifest = self._manifests["unsloth"]
                self._manifests["unsloth"] = (self.legacy_sft_runtime, manifest)

    def runtime_dir(self, engine_id: EngineId) -> Path | None:
        entry = self._manifests.get(engine_id)
        return entry[0] if entry is not None else None

    def manifest(self, engine_id: EngineId) -> RuntimeManifest | None:
        entry = self._manifests.get(engine_id)
        return entry[1] if entry is not None else None

    def python_for(self, engine_id: EngineId) -> Path | None:
        folder = self.runtime_dir(engine_id)
        if folder is None:
            return None
        candidate = folder / ".venv" / "bin" / "python"
        return candidate if candidate.is_file() else None

    def stage_command(self, engine_id: EngineId) -> tuple[str, ...] | None:
        entry = self._manifests.get(engine_id)
        if entry is None:
            return None
        folder, manifest = entry
        py = self.python_for(engine_id)
        stage = folder / manifest.stage_entrypoint
        if py is None or not stage.is_file():
            return None
        return (str(py), str(py), "-P", str(stage))

    def eval_command(self, engine_id: EngineId) -> tuple[str, ...] | None:
        entry = self._manifests.get(engine_id)
        if entry is None:
            return None
        folder, manifest = entry
        if not manifest.eval_entrypoint:
            return None
        py = self.python_for(engine_id)
        stage = folder / manifest.eval_entrypoint
        if py is None or not stage.is_file():
            return None
        return (str(py), str(py), "-P", str(stage))

    def load_recipes(self, engine_id: EngineId | None = None) -> dict[str, ModelRecipe]:
        targets = (
            [(engine_id, self._manifests[engine_id])]
            if engine_id is not None and engine_id in self._manifests
            else list(self._manifests.items())
        )
        found: dict[str, ModelRecipe] = {}
        for _, (folder, manifest) in targets:
            for rel in manifest.recipe_dirs:
                rdir = folder / rel
                if not rdir.is_dir():
                    continue
                for path in sorted(rdir.glob("*.json")):
                    try:
                        recipe = ModelRecipe.model_validate_json(path.read_text(encoding="utf-8"))
                        found[recipe.recipe_id] = recipe
                    except Exception:
                        continue
        return found

    def statuses(self) -> tuple[RuntimeEngineStatus, ...]:
        items: list[RuntimeEngineStatus] = []
        for engine_id in ("unsloth", "hf_trl", "tabular_ml", "pytorch_sandbox", "axolotl", "verl"):
            entry = self._manifests.get(engine_id)  # type: ignore[arg-type]
            if entry is None:
                continue
            folder, manifest = entry
            py = folder / ".venv" / "bin" / "python"
            stage = folder / manifest.stage_entrypoint
            installed = py.is_file() and stage.is_file()
            platform_ok = self.platform_tag in manifest.platforms or "*" in manifest.platforms
            usable = installed and platform_ok
            recipes = self.load_recipes(manifest.engine_id)
            if usable:
                detail = f"Installed and ready on {self.platform_tag} ({len(recipes)} built-in recipes)."
            elif not platform_ok:
                detail = f"Requires {', '.join(manifest.platforms)} (current host: {self.platform_tag})."
            else:
                detail = f"Not installed yet. Run `{manifest.install_hint}` to enable."
            items.append(RuntimeEngineStatus(
                manifest=manifest,
                installed=installed,
                platform_supported=platform_ok,
                usable=usable,
                recipe_count=len(recipes),
                recipe_ids=tuple(sorted(recipes.keys())),
                detail=detail,
            ))
        return tuple(items)

    def catalog(self) -> RuntimeCatalogResponse:
        recipes = self.load_recipes()
        return RuntimeCatalogResponse(
            platform=self.platform_tag,
            engines=self.statuses(),
            recipes=tuple(recipes[k] for k in sorted(recipes)),
        )


def recommend_engine(
    *,
    method: TrainingMethod = "sft",
    dataset_rows: int = 0,
    has_gpu: bool = True,
    require_dense_export: bool = False,
    num_gpus: int = 1,
    installed_engines: Mapping[str, bool] | None = None,
) -> EngineRecommendation:
    """Pure deterministic engine selector returning the best runtime + 1-line rationale."""
    avail = dict(installed_engines or {})

    if method == "classical_ml" or (not has_gpu and method in ("sft", "classical_ml") and 0 < dataset_rows <= 5000):
        return EngineRecommendation(
            engine_id="tabular_ml",
            method="classical_ml",
            rationale="CPU-only Classical ML (TF-IDF + LogisticRegression / LinearSVC / GBDT) establishes a fast, strong baseline without needing a GPU.",
            fallback_engine_id="hf_trl" if has_gpu else None,
        )

    if method in ("dpo", "orpo", "kto", "simpo"):
        return EngineRecommendation(
            engine_id="hf_trl",
            method=method,
            rationale=f"HF TRL + PEFT + Accelerate natively supports {method.upper()} preference alignment and clean dense merging.",
            fallback_engine_id="axolotl" if avail.get("axolotl") else None,
        )

    if method == "grpo":
        if num_gpus > 1 and avail.get("verl"):
            return EngineRecommendation(
                engine_id="verl",
                method="grpo",
                rationale="Multi-GPU RLVR / GRPO runs fastest on verl HybridFlow.",
                fallback_engine_id="hf_trl",
            )
        return EngineRecommendation(
            engine_id="hf_trl",
            method="grpo",
            rationale="Single-GPU GRPO is supported directly in HF TRL with verifiable reward functions.",
            fallback_engine_id="verl",
        )

    if method == "custom_script":
        return EngineRecommendation(
            engine_id="pytorch_sandbox",
            method="custom_script",
            rationale="Custom training loops execute inside the PyTorch Sandbox runtime with modelforge_sdk supervision.",
            fallback_engine_id="hf_trl",
        )

    if num_gpus > 1 or require_dense_export:
        return EngineRecommendation(
            engine_id="hf_trl",
            method="sft",
            rationale=(
                "HF TRL + PEFT + Accelerate supports multi-GPU launching and dense-base LoRA for direct Merged / GGUF / Ollama export."
            ),
            fallback_engine_id="unsloth",
        )

    if avail.get("unsloth", True):
        return EngineRecommendation(
            engine_id="unsloth",
            method="sft",
            rationale="Unsloth delivers the lowest VRAM footprint and fastest single-GPU 4-bit QLoRA SFT throughput.",
            fallback_engine_id="hf_trl",
        )

    return EngineRecommendation(
        engine_id="hf_trl",
        method="sft",
        rationale="HF TRL + PEFT + Accelerate provides broad model architecture support, dense LoRA, and direct GGUF/Ollama export.",
        fallback_engine_id="tabular_ml",
    )
