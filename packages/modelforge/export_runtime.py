"""CPU-only dense export and independent reload under the configured locked runtime.

Do not import Unsloth here, even for verification: its training patches can make
a PEFT-wrapped quantized checkpoint appear to load successfully.
"""

import json
import os
import sys
from pathlib import Path
from shutil import disk_usage

from .base_snapshot import BaseModelUnavailableError, find_base_snapshot
from .chat_rendering import RecipeRefusedError, template_arguments
from .export_weights import InvalidWeights, UnsupportedBase, inspect_weights
from .training_contracts import ModelArtifactManifest, ModelRecipe
from .unsloth_loading import AdapterError, load_adapter, load_tokenizer

BASE_MISSING, ADAPTER_MISMATCH, OUT_OF_MEMORY, MERGE_FAILED, UNSUPPORTED_BASE, INVALID_OUTPUT, DISK_SPACE = range(20, 27)
_GIB = 1024**3


class InsufficientRam(ValueError):
    pass


class InsufficientDisk(ValueError):
    pass


def _memory_available() -> int:
    with Path("/proc/meminfo").open() as handle:
        available = next((int(line.split()[1]) * 1024 for line in handle if line.startswith("MemAvailable:")), 0)
    cgroups = Path("/sys/fs/cgroup")
    # With cgroup v2 each ancestor can impose a lower budget than the leaf.
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            directory = cgroups / line[3:].lstrip("/")
            while directory == cgroups or cgroups in directory.parents:
                try:
                    limit = (directory / "memory.max").read_text().strip()
                    if limit != "max":
                        headroom = int(limit) - int((directory / "memory.current").read_text())
                        available = min(available, headroom)
                except FileNotFoundError:
                    pass
                if directory == cgroups:
                    break
                directory = directory.parent
            break
    return available


def check_budget(number_bytes: int, output_parent: Path, *, disk_factor: int = 0) -> None:
    # Conservative model-scaled headroom (merge temporaries, buffers and libraries).
    if _memory_available() < number_bytes * 3 + _GIB:
        raise InsufficientRam("Insufficient memory for an offline dense export.")
    if disk_factor and disk_usage(output_parent).free < number_bytes * disk_factor + _GIB:
        raise InsufficientDisk("Insufficient disk for the merged weights and staged output.")


def _strict_load(folder: Path, *, dtype):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        str(folder), dtype=dtype, device_map="cpu", local_files_only=True, trust_remote_code=False,
        token=False, use_safetensors=True, output_loading_info=True, attn_implementation="eager",
    )
    fields = {"missing_keys", "unexpected_keys", "mismatched_keys"}
    if not isinstance(info, dict) or not fields <= info.keys() or any(info.get(key) for key in fields | {
        "error_msgs", "conversion_errors",
    }):
        raise InvalidWeights("The standalone checkpoint did not load with every expected model tensor.")
    if getattr(model, "hf_quantizer", None) is not None or getattr(model, "peft_config", None):
        raise InvalidWeights("The loaded checkpoint still depends on a quantizer or adapter.")
    return model


def _export_template(template: str, recipe: ModelRecipe) -> str:
    overrides = "".join(
        f"{{% set {key} = {json.dumps(value, ensure_ascii=False)} %}}"
        for key, value in template_arguments(recipe).items()
    )
    return overrides + template


def merge(adapter: Path, manifest: ModelArtifactManifest, output: Path) -> None:
    config = manifest.resolved_config
    recipe = config.recipe
    snapshot = find_base_snapshot(recipe)
    try:
        dense_bytes = inspect_weights(snapshot, base=True)
    except (InvalidWeights, OSError) as exc:
        raise UnsupportedBase("The exact training base is not a complete supported dense checkpoint.") from exc
    check_budget(dense_bytes, output.parent, disk_factor=3)

    import torch

    dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
    model = _strict_load(snapshot, dtype=dtype)
    tokenizer = load_tokenizer(adapter, recipe)
    peft = load_adapter(model, adapter)
    standalone = peft.merge_and_unload(safe_merge=True)
    # This is plain Transformers serialization, never a PEFT/Unsloth save wrapper.
    standalone.save_pretrained(str(output), max_shard_size="2GB")

    tokenizer.chat_template = _export_template(tokenizer.chat_template, recipe)
    tokenizer.save_pretrained(str(output))


def verify(adapter: Path, output: Path, manifest: ModelArtifactManifest) -> None:
    # The controller invokes this in a new interpreter after the merge process exits.
    dense_bytes = inspect_weights(output)
    check_budget(dense_bytes, output.parent)
    import torch

    config = manifest.resolved_config
    dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
    model = _strict_load(output, dtype=dtype).eval()
    from transformers import AutoTokenizer

    original = load_tokenizer(adapter, config.recipe)
    tokenizer = AutoTokenizer.from_pretrained(str(output), local_files_only=True, trust_remote_code=False, token=False)
    if tokenizer.chat_template != _export_template(original.chat_template, config.recipe):
        raise InvalidWeights("The exported tokenizer lost the training chat template.")
    # Verify a minimal forward pass, not equivalence to training or deployment quality.
    size = model.get_input_embeddings().num_embeddings
    ids = tokenizer("Check.", add_special_tokens=False)["input_ids"][:4]
    if not ids or any(type(i) is not int or not 0 <= i < size for i in ids):
        raise InvalidWeights("The exported tokenizer cannot encode a prompt for the standalone model.")
    with torch.inference_mode():
        for parameter in model.parameters():
            # Bound the scratch used for numerical checks of large tensors.
            if not parameter.is_floating_point() or any(not torch.isfinite(chunk).all().item()
                    for chunk in parameter.detach().reshape(-1).split(4 * 1024 * 1024)):
                raise InvalidWeights("The independently reloaded model contains non-finite or non-floating-point weights.")
        logits = model(input_ids=torch.tensor([ids], device="cpu"), use_cache=False).logits
    if not logits.numel() or not torch.isfinite(logits).all().item():
        raise InvalidWeights("The independently reloaded model did not return finite logits.")


def main() -> int:
    if len(sys.argv) != 5 or sys.argv[1] not in {"merge", "verify"}:
        return MERGE_FAILED
    mode = sys.argv[1]
    adapter, manifest_file, output = map(Path, sys.argv[2:])
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        return MERGE_FAILED
    try:
        manifest = ModelArtifactManifest.model_validate_json(manifest_file.read_bytes())
        if mode == "merge":
            merge(adapter, manifest, output)
        else:
            verify(adapter, output, manifest)
    except BaseModelUnavailableError:
        return BASE_MISSING
    except (RecipeRefusedError, AdapterError):
        return ADAPTER_MISMATCH
    except UnsupportedBase:
        return UNSUPPORTED_BASE
    except (MemoryError, InsufficientRam):
        return OUT_OF_MEMORY
    except InsufficientDisk:
        return DISK_SPACE
    except InvalidWeights:
        return INVALID_OUTPUT
    except Exception as exc:
        if isinstance(exc, getattr(sys.modules.get("torch"), "OutOfMemoryError", ())):
            return OUT_OF_MEMORY
        return INVALID_OUTPUT if mode == "verify" else MERGE_FAILED
    return 0


if __name__ == "__main__":
    sys.exit(main())
