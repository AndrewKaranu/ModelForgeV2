"""Private, commit-pinned recipes and the local smoke test that can promote them."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from .base_snapshot import (
    HUB_ENDPOINT, LOCAL_MODEL_FILES, BaseModelUnavailableError, _HUB_ACCESS_HELP, _hub_access_denied,
    download_local_snapshot,
)
from .chat_rendering import render_chat
from .compute_inventory import _nvidia_smi
from .dataset_contracts import ArtifactRef, ConversationRow, _Contract
from .eval_scoring import parse_qwen_tool_calls, supports_tool_calls
from .local_attempt_host import LocalAttemptHost, input_files, worker_environment
from .process_lock import try_lock
from .training_contracts import (
    DatasetVersionRef, ModelArtifactManifest, ModelRecipe, RuntimeFingerprint, SftRequest, resolve_sft_request,
)
from .worker_preflight import (
    STAGE_FILE, TRAINER_SOURCES, _runtime_id, check_host, machine_sha256, trainer_sha256, worker_sha256,
)
from .worker_protocol import (
    START_SECONDS, AttemptFailed, AttemptSpec, ModelSaved, PreflightReported, sync_directory, write_new,
)
from .run_contracts import PreflightReport


_LOCAL = "local-hf-"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_RECIPE_ID = re.compile(r"local-hf-[0-9a-f]{24}")
_DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
_TARGETS = {
    "llama": _DEFAULT_TARGETS, "mistral": _DEFAULT_TARGETS, "qwen2": _DEFAULT_TARGETS,
    "qwen3": _DEFAULT_TARGETS, "qwen3_moe": _DEFAULT_TARGETS, "gemma": _DEFAULT_TARGETS,
    "gemma2": _DEFAULT_TARGETS, "gemma3_text": _DEFAULT_TARGETS, "gpt_oss": _DEFAULT_TARGETS,
    "phi3": ("qkv_proj", "o_proj"),
    "deepseek_v3": ("q_b_proj", "kv_b_proj", "o_proj"),
}
_GPU_ID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_DRIVER = re.compile(r"[0-9]+(?:\.[0-9]+)+")
_METADATA = tuple(name for name in LOCAL_MODEL_FILES if "safetensors" not in name)


class LocalRecipeError(ValueError):
    """Safe, operator-facing refusal."""


class LocalRecipeRecord(_Contract):
    recipe: ModelRecipe
    tested_at: datetime | None = None
    machine: str | None = None
    gpu_inventory: str | None = None
    runtime: RuntimeFingerprint | None = None


def _catalog_files(runtime_dir: Path, data_dir: Path | None):
    for path in sorted((runtime_dir / "recipes").glob("*.json")):
        yield path, False
    if data_dir is not None:
        for path in sorted((data_dir / "local-recipes").glob("*.json")):
            yield path, True


def runtime_id(runtime_dir: Path) -> str:
    path = runtime_dir / "uv.lock"
    raw = path.read_bytes()
    locked = tomllib.loads(raw.decode("utf-8"))["package"]
    unsloth = next((item.get("version") for item in locked if item["name"] == "unsloth"), None)
    return _runtime_id(raw, unsloth)


def _gpu_inventory_sha256() -> str:
    """Detect an inventory, driver or visibility change without importing CUDA/torch."""
    tool = _nvidia_smi()
    if tool is None:
        raise LocalRecipeError("Could not identify the current NVIDIA GPU. Check nvidia-smi, then rerun the smoke test.")
    try:
        result = subprocess.run(
            [tool, "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
            env={"PATH": os.environ.get("PATH", ""), "LC_ALL": "C"}, stdin=subprocess.DEVNULL,
            capture_output=True, timeout=3, check=True,
        )
        if not 0 < len(result.stdout) <= 8192:
            raise ValueError
        rows = [tuple(field.strip() for field in line.split(",")) for line in result.stdout.decode("ascii").splitlines()]
        if any(len(row) != 2 or not _GPU_ID.fullmatch(row[0]) or not _DRIVER.fullmatch(row[1]) for row in rows):
            raise ValueError
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError
    except (OSError, subprocess.SubprocessError, ValueError):
        raise LocalRecipeError(
            "Could not identify the current NVIDIA GPU. Check nvidia-smi, then rerun the smoke test.",
        ) from None
    # Preserve device order. CUDA selection may be by physical index or UUID.
    visible = worker_environment().get("CUDA_VISIBLE_DEVICES")
    return sha256(json.dumps([rows, visible], separators=(",", ":")).encode()).hexdigest()


def _verification_context(runtime_dir: Path) -> tuple[str, str, str]:
    return (
        machine_sha256(), _gpu_inventory_sha256(),
        trainer_sha256((*TRAINER_SOURCES, runtime_dir / STAGE_FILE)),
    )


def _verification_matches(saved: LocalRecipeRecord, current: str, context: tuple[str, str, str] | None) -> bool:
    if context is None or saved.tested_at is None or saved.runtime is None:
        return False
    machine, gpus, trainer = context
    return (
        saved.machine == machine and saved.gpu_inventory == gpus
        and saved.recipe.runtime_id == saved.runtime.runtime_id == current
        and saved.runtime.packages.get("modelforge_trainer") == trainer
        and worker_sha256(saved.runtime, machine=machine) == saved.recipe.local_worker_sha256
    )


def load_recipe_catalog(runtime_dir: Path, data_dir: Path | None = None) -> tuple[dict[str, ModelRecipe], tuple[str, ...]]:
    """Keep valid entries available and surface per-file failures separately."""
    recipes: dict[str, ModelRecipe] = {}
    duplicates = set()
    warnings = []
    checked_context = False
    context = None
    for path, local in _catalog_files(runtime_dir, data_dir):
        try:
            if path.is_symlink() or path.stat().st_size > 1024 * 1024 or not path.is_file():
                raise ValueError("Recipe file must be one small regular file")
            raw = path.read_bytes()
            if local:
                saved = LocalRecipeRecord.model_validate_json(raw)
                recipe = saved.recipe
                if path.stem != recipe.recipe_id or not _RECIPE_ID.fullmatch(recipe.recipe_id):
                    raise ValueError("Not a valid local recipe file")
                current = runtime_id(runtime_dir)
                if recipe.status == "verified":
                    if not checked_context:
                        checked_context = True
                        try:
                            context = _verification_context(runtime_dir)
                        except (OSError, RuntimeError, ValueError):
                            pass  # An unmeasurable worker is not a currently verified one.
                    if not _verification_matches(saved, current, context):
                        warnings.append(f"Local recipe {recipe.recipe_id} needs its smoke test again.")
                        recipe = recipe.model_copy(update={
                            "runtime_id": current, "status": "unverified", "local_worker_sha256": None,
                        })
            else:
                recipe = ModelRecipe.model_validate_json(raw)
                if recipe.recipe_id.startswith(_LOCAL):
                    raise ValueError("Local recipes belong in the private catalog")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            warnings.append(f"The training recipe {path.name} can't be read.")
            continue
        if recipe.recipe_id in duplicates:
            continue
        if recipe.recipe_id in recipes:
            warnings.append(f"More than one training recipe is named {recipe.recipe_id}.")
            duplicates.add(recipe.recipe_id)
            recipes.pop(recipe.recipe_id)
            continue
        recipes[recipe.recipe_id] = recipe
    return recipes, tuple(warnings)


def _recipe_path(data_dir: Path, recipe_id: str) -> Path:
    if not _RECIPE_ID.fullmatch(recipe_id):
        raise LocalRecipeError("Choose a local recipe ID printed by the add or list command.")
    path = data_dir / "local-recipes"
    if path.is_symlink():
        raise LocalRecipeError("The local recipe folder cannot be a symbolic link.")
    return path / (recipe_id + ".json")


def _save(data_dir: Path, record: LocalRecipeRecord, *, replace: bool) -> None:
    path = _recipe_path(data_dir, record.recipe.recipe_id)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    raw = record.model_dump_json(indent=2).encode()
    if replace:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            draft = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(draft, path)
                sync_directory(path.parent)
            finally:
                draft.unlink(missing_ok=True)
    else:
        try:
            write_new(path, raw)
        except FileExistsError:
            # Re-adding the same pin never discards a completed verification.
            return


def _read(data_dir: Path, recipe_id: str) -> LocalRecipeRecord:
    path = _recipe_path(data_dir, recipe_id)
    try:
        if path.is_symlink() or path.stat().st_size > 1024 * 1024 or not path.is_file():
            raise ValueError
        record = LocalRecipeRecord.model_validate_json(path.read_bytes())
        if record.recipe.recipe_id != recipe_id:
            raise ValueError
        return record
    except (OSError, ValueError):
        raise LocalRecipeError("This local recipe file is missing or unreadable. Add the model again.") from None


def _auth(use_hf_token: bool) -> str | None:
    if not use_hf_token:
        return None
    from huggingface_hub import get_token
    if token := get_token():
        return token
    raise LocalRecipeError("No Hugging Face token was found. Sign in with hf auth login, then retry.")


def _metadata(repo: str, revision: str | None, token: str | None) -> tuple[str, Path]:
    from huggingface_hub import HfApi, snapshot_download
    try:
        info = HfApi(endpoint=HUB_ENDPOINT, token=False).model_info(repo, revision=revision, token=token or False)
        if not isinstance(info.sha, str) or not _REVISION.fullmatch(info.sha):
            raise LocalRecipeError("Hugging Face did not resolve this model to an exact commit.")
        if revision is not None and info.sha != revision:
            raise LocalRecipeError("Hugging Face returned a different commit from the requested revision.")
        files = {item.rfilename for item in info.siblings or []}
        if "model.safetensors" not in files and "model.safetensors.index.json" not in files:
            raise LocalRecipeError("Choose a model with standard safetensors weights, not pickle, GGUF, or an adapter.")
        folder = Path(snapshot_download(
            repo, revision=info.sha, endpoint=HUB_ENDPOINT, token=token or False, allow_patterns=list(_METADATA),
        )).resolve(strict=True)
        if (folder.name, folder.parent.name, folder.parent.parent.name) != (
            info.sha, "snapshots", "models--" + repo.replace("/", "--"),
        ):
            raise ValueError("Not the exact pinned snapshot")
        return info.sha, folder
    except LocalRecipeError:
        raise
    except Exception as error:
        if _hub_access_denied(error):
            raise LocalRecipeError(f"Hugging Face denied access. {_HUB_ACCESS_HELP}") from None
        raise LocalRecipeError(
            "Could not inspect this Hugging Face model. Check the repository ID, exact revision and network. "
            "If the model is gated or private, confirm account access and retry with --use-hf-token."
        ) from None


def _row(messages, tools=(), *, line=1) -> ConversationRow:
    return ConversationRow.model_validate_json(json.dumps({
        "row_id": f"recipe-probe:{line}", "source": {"source_id": "recipe-probe", "line_number": line},
        "messages": messages, "tools": tools,
    }))


def _text(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _tool_row() -> ConversationRow:
    return _row((
        _text("user", "Look up item 583."),
        {"role": "assistant", "tool_calls": [{"id": "probe7", "name": "mf_probe_lookup", "arguments": {"item": 583}}]},
    ), ({"name": "mf_probe_lookup", "parameters": {"type": "object", "properties": {"item": {"type": "integer"}}}},))


def _read_config(folder: Path) -> dict:
    try:
        path = folder / "config.json"
        if path.stat().st_size > 1024 * 1024:
            raise ValueError
        config = json.loads(path.read_bytes())
        if not isinstance(config, dict):
            raise ValueError
    except (OSError, ValueError):
        raise LocalRecipeError("The pinned model needs a readable config.json.") from None
    if config.get("auto_map") or config.get("auto_class"):
        raise LocalRecipeError(
            "The pinned config advertises custom Python code, which ModelForge won't run. Choose a published "
            "revision with native Transformers support; don't remove the safety fields from its config."
        )
    quant = config.get("quantization_config")
    if quant is not None:
        method = quant.get("quant_method") if isinstance(quant, dict) else None
        if method == "mxfp4":
            raise LocalRecipeError(
                "The pinned snapshot uses MXFP4. ModelForge has not qualified that training path. "
                "Choose a natively supported snapshot with dense or supported bitsandbytes 4-bit safetensors."
            )
        if method != "bitsandbytes" or quant.get("load_in_4bit", quant.get("_load_in_4bit")) is not True:
            raise LocalRecipeError(
                "The pinned snapshot uses an unsupported pre-quantization format. "
                "Choose dense or supported bitsandbytes 4-bit safetensors."
            )
    return config


def _draft(repo: str, revision: str, folder: Path, runtime: Path) -> ModelRecipe:
    from transformers import AutoTokenizer
    config = _read_config(folder)
    architecture = config.get("model_type")
    if not isinstance(architecture, str) or architecture not in _TARGETS:
        raise LocalRecipeError("This architecture does not yet have a safe LoRA target rule.")
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False, token=False)
        template = tokenizer.chat_template
        if not tokenizer.is_fast or not isinstance(template, str) or not template or len(template.encode()) > 131072:
            raise ValueError
    except Exception:
        raise LocalRecipeError("The model needs a supported fast tokenizer and a single chat template.") from None
    limit = config.get("max_position_embeddings")
    if type(limit) is not int or limit < 128:
        raise LocalRecipeError("The model does not report a usable context limit.")
    pin = sha256(f"{repo.lower()}@{revision}".encode()).hexdigest()[:24]
    kwargs = {key: value for key, value in {"enable_thinking": False, "date_string": "01 Jan 2025"}.items()
              if key in template}
    recipe = ModelRecipe.model_validate_json(json.dumps({
        "schema_version": 1, "recipe_id": _LOCAL + pin, "recipe_version": 1, "status": "unverified",
        "display_name": repo + " (local)", "base_model": {"repo_id": repo, "revision": revision},
        "tokenizer_revision": revision, "chat_template_sha256": sha256(template.encode()).hexdigest(),
        "chat_template_kwargs": kwargs, "supports_system_role": False, "supports_tools": False,
        "supports_packing": False, "lora_target_modules": _TARGETS[architecture],
        "allowed_quantization": ("4bit",), "max_seq_length_limit": limit, "runtime_id": runtime_id(runtime),
        "defaults": dict(max_steps=30, learning_rate=0.0002, per_device_batch_size=1, gradient_accumulation_steps=1,
                         warmup_steps=0, lora_r=8, lora_alpha=16, lora_dropout=0.0, quantization="4bit",
                         max_seq_length=min(limit, 2048), seed=3407, loss_target="assistant_only",
                         packing=False, eval_every_steps=10, save_every_steps=10, keep_checkpoints=2),
    }))
    system_probe = _row((_text("system", "Handle this fixed directive."), _text("user", "Say hello."),
                         _text("assistant", "Hello.")))
    system, tools, tool_format = False, supports_tool_calls(recipe.chat_template_sha256), None
    try:
        rendered = render_chat(tokenizer, recipe, system_probe.messages)
        system = "Handle this fixed directive." in rendered
    except ValueError:
        pass
    canned = _tool_row()
    try:
        prompt = render_chat(tokenizer, recipe, canned.messages[:-1], canned.tools, add_generation_prompt=True)
        through = render_chat(tokenizer, recipe, canned.messages, canned.tools)
        if through.startswith(prompt):
            # The known grammar is recognized from the template's actual rendered reply, not its model name.
            calls = parse_qwen_tool_calls(through[len(prompt):].strip().removesuffix("<|im_end|>"))
            if calls == [("mf_probe_lookup", {"item": 583})]:
                tools, tool_format = True, "qwen_json"
    except ValueError:
        pass
    return recipe.model_copy(update={"supports_system_role": system, "supports_tools": tools, "tool_format": tool_format})


def add_recipe(repo: str, runtime: Path, data_dir: Path, *, revision: str | None = None, use_hf_token: bool = False) -> ModelRecipe:
    if not _NAME.fullmatch(repo) or any(part.endswith(".") or ".." in part or "--" in part for part in repo.split("/")):
        raise LocalRecipeError("Enter a Hugging Face model ID in owner/model format, not a URL or local path.")
    if revision is not None and not _REVISION.fullmatch(revision):
        raise LocalRecipeError("An explicit revision must be a full, lowercase Git commit ID.")
    pinned, folder = _metadata(repo, revision, _auth(use_hf_token))
    recipe = _draft(repo, pinned, folder, runtime)
    _save(data_dir, LocalRecipeRecord(recipe=recipe), replace=False)
    saved = _read(data_dir, recipe.recipe_id).recipe
    if saved.status == "verified":
        # Re-adding the same pin leaves the immutable smoke evidence on disk, but must not
        # report an old result as current when the CLI or browser confirms the add.
        recipes, _ = load_recipe_catalog(runtime, data_dir)
        if recipe.recipe_id not in recipes:
            raise LocalRecipeError("Could not open the saved local recipe. Check the catalog and try again.")
        return recipes[recipe.recipe_id]
    return saved


def _smoke_rows(recipe: ModelRecipe) -> bytes:
    rows = (
        _row((_text("user", "What color is the sky?"), _text("assistant", "Blue."),
              _text("user", "Name a different color."), _text("assistant", "Green."))),
        _row((_text("user", "What is two plus two?"), _text("assistant", "Four.")), line=2),
        _row((_text("user", "Name a fruit."), _text("assistant", "Apple.")), line=3),
    )
    if recipe.supports_tools:
        probe = _tool_row()
        rows += (_row(tuple(msg.model_dump(mode="json") for msg in probe.messages) + (
            {"role": "tool", "tool_call_id": "probe7", "content": "In stock."},
            _text("assistant", "Item 583 is in stock."),
        ), tuple(tool.model_dump(mode="json") for tool in probe.tools), line=4),)
    return b"".join(row.model_dump_json().encode() + b"\n" for row in rows)


def _smoke(recipe: ModelRecipe, runtime: Path, scratch: Path, timeout: int) -> ModelArtifactManifest:
    raw = _smoke_rows(recipe)
    ref = ArtifactRef.from_bytes(raw)
    dataset = DatasetVersionRef(dataset_id="recipe-smoke", version_id=ref.sha256, manifest=ref)
    request = SftRequest.model_validate({
        "schema_version": 1, "method": "sft_lora", "recipe": recipe.ref, "train_dataset": dataset,
        "acknowledge_unverified_recipe": True,
        "settings": {"max_steps": 3, "save_every_steps": 3, "keep_checkpoints": 1,
                     "max_seq_length": min(recipe.defaults.max_seq_length, 256)},
    })
    config = resolve_sft_request(request, {recipe.recipe_id: recipe})
    spec = AttemptSpec(schema_version=1, run_id=uuid4().hex, attempt_id=uuid4().hex, fence=uuid4().hex,
                       config=config, train=input_files("train", (ref,)))
    python = str(runtime / ".venv" / "bin" / "python")
    host = LocalAttemptHost(scratch, (python, python, "-P", str(runtime / STAGE_FILE)))
    host.prepare(spec, lambda _: BytesIO(raw), lambda _: BytesIO())
    host.launch(spec)
    deadline, start_deadline = time.monotonic() + timeout, time.monotonic() + START_SECONDS
    seen, manifest, failure, issues = 0, None, None, ()
    try:
        while True:
            state = host.probe(spec.attempt_id)
            for message in host.read_messages(spec.attempt_id, seen):
                if (message.attempt_id, message.fence) != (spec.attempt_id, spec.fence):
                    raise LocalRecipeError("Smoke test journal identity changed.")
                seen = message.number
                if isinstance(message.body, ModelSaved):
                    with host.open_output_file(spec.attempt_id, message.body.manifest) as stream:
                        content = stream.read()
                    if ArtifactRef.from_bytes(content) != message.body.manifest.artifact:
                        raise LocalRecipeError("Smoke test model manifest checksum changed.")
                    manifest = ModelArtifactManifest.model_validate_json(content)
                    if (manifest.run_id, manifest.attempt_id) != (spec.run_id, spec.attempt_id):
                        raise LocalRecipeError("Smoke test model manifest identity changed.")
                elif isinstance(message.body, PreflightReported):
                    with host.open_output_file(spec.attempt_id, message.body.report) as stream:
                        report = PreflightReport.model_validate_json(stream.read())
                    issues = tuple(issue.message for issue in (*report.worker_issues, *report.dataset_issues))
                elif isinstance(message.body, AttemptFailed):
                    failure = message.body.error.message
            if state == "exited" and not host.is_starting(spec.attempt_id):
                if failure or manifest is None:
                    raise LocalRecipeError(" ".join((failure or "The smoke test stopped before publishing a model.", *issues[:2])))
                if manifest.metrics.global_steps != 3 or manifest.verification.passed is not True:
                    raise LocalRecipeError("The smoke test did not complete training and clean reload generation.")
                return manifest
            if state == "not_started" and not host.is_starting(spec.attempt_id):
                raise LocalRecipeError("The installed training worker did not start. Check the runtime and retry.")
            if time.monotonic() > deadline or (time.monotonic() > start_deadline and not host.has_started(spec.attempt_id)):
                raise LocalRecipeError("The smoke test timed out. The recipe was not promoted.")
            time.sleep(0.25)
    finally:
        if host.is_starting(spec.attempt_id) or host.probe(spec.attempt_id) in ("orphaned", "running"):
            host.request_stop(spec.attempt_id)
            host.kill(spec.attempt_id)
            limit = time.monotonic() + 5
            while (host.is_starting(spec.attempt_id) or host.probe(spec.attempt_id) in ("orphaned", "running")) and time.monotonic() < limit:
                time.sleep(0.1)


def verify_recipe(
    recipe_id: str, runtime: Path, data_dir: Path, *, use_hf_token: bool = False, timeout: int = 1200,
) -> ModelRecipe:
    path = _recipe_path(data_dir, recipe_id)
    # Serialize retests of the same record; only the retest that owns this lock can publish evidence.
    if not path.parent.is_dir():
        raise LocalRecipeError("This local recipe file is missing or unreadable. Add the model again.")
    lock = try_lock(path.with_suffix(".verify.lock"))
    if lock is None:
        raise LocalRecipeError("This recipe is already being retested.")
    try:
        record = _read(data_dir, recipe_id)
        candidate = record.recipe.model_copy(update={"status": "unverified", "local_worker_sha256": None})
        # Invalidate before any dependency, GPU, credential, or smoke check can fail or be interrupted.
        _save(data_dir, LocalRecipeRecord(recipe=candidate), replace=True)
        candidate = candidate.model_copy(update={"runtime_id": runtime_id(runtime)})
        if issues := check_host():
            raise LocalRecipeError(" ".join(issue.message for issue in issues))
        machine, gpus, trainer = _verification_context(runtime)
        download_local_snapshot(candidate, hf_token=_auth(use_hf_token))
        with TemporaryDirectory(prefix="recipe-smoke-", dir=data_dir) as work:
            manifest = _smoke(candidate, runtime, Path(work), timeout)
        if (runtime_id(runtime) != candidate.runtime_id or _verification_context(runtime) != (machine, gpus, trainer)
                or manifest.runtime.runtime_id != candidate.runtime_id
                or manifest.runtime.packages.get("modelforge_trainer") != trainer):
            raise LocalRecipeError("The GPU or runtime changed during the smoke test. Run it again.")
        promoted = candidate.model_copy(update={
            "status": "verified", "local_worker_sha256": worker_sha256(manifest.runtime, machine=machine),
        })
        _save(data_dir, LocalRecipeRecord(recipe=promoted, tested_at=datetime.now(UTC),
                                        machine=machine, gpu_inventory=gpus, runtime=manifest.runtime), replace=True)
        return promoted
    finally:
        os.close(lock)


def main(arguments: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="modelforge recipe")
    parser.add_argument("action", choices=("add", "verify", "setup"))
    parser.add_argument("subject")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--use-hf-token", action="store_true")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args(arguments)
    # A parent handing this subprocess a termination signal must trigger _smoke's cleanup.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    try:
        if args.action in ("add", "setup"):
            model = add_recipe(args.subject, args.runtime, args.data_dir, revision=args.revision,
                               use_hf_token=args.use_hf_token)
        if args.action != "add":
            recipe_id = model.recipe_id if args.action == "setup" else args.subject
            if args.action == "setup":
                print(f"Saved {recipe_id}; starting its smoke test.", flush=True)
            model = verify_recipe(recipe_id, args.runtime, args.data_dir, use_hf_token=args.use_hf_token,
                                  timeout=args.timeout)
    except (OSError, RuntimeError, ValueError) as error:
        # Only messages intended for the operator are shown; library traces can name credentials or cache paths.
        print(str(error) if isinstance(error, (LocalRecipeError, BaseModelUnavailableError)) else
              "The recipe operation failed. Check the pinned model, installed runtime, local cache and disk space.",
              file=sys.stderr)
        return 1
    state = "works on this machine" if model.status == "verified" else "untested"
    print(f"{model.recipe_id}: {state} ({model.base_model.repo_id}@{model.base_model.revision})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
