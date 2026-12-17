"""Offline merge entry point, run under the configured Unsloth runtime."""

import json
import sys
from pathlib import Path

from .base_snapshot import BaseModelUnavailableError, find_base_snapshot
from .chat_rendering import RecipeRefusedError, template_arguments
from .training_contracts import ModelArtifactManifest
from .unsloth_loading import AdapterError, load_adapter, load_base_model, load_tokenizer

BASE_MISSING, ADAPTER_MISMATCH, OUT_OF_MEMORY, MERGE_FAILED = 20, 21, 22, 23


def merge(adapter: Path, manifest: ModelArtifactManifest, output: Path) -> None:
    config = manifest.resolved_config
    recipe = config.recipe
    snapshot = find_base_snapshot(recipe)
    model = load_base_model(config, snapshot, max_seq_length=config.settings.max_seq_length)
    tokenizer = load_tokenizer(adapter, recipe)
    model = load_adapter(model, adapter)

    # Call the pinned Unsloth merge implementation on the complete PEFT wrapper,
    # not a bound method inherited from the bare model. It dequantizes the saved
    # 4-bit base and merges the trained LoRA without replacing the pinned base.
    from unsloth.save import unsloth_save_pretrained_merged

    unsloth_save_pretrained_merged(
        model, str(output), tokenizer, save_method="merged_16bit", safe_serialization=None,
        push_to_hub=False, token=False, install_missing_dependencies=False,
    )
    # Enforce the exact training tokenizer and bake in the recipe's rendering
    # defaults. Deployers that apply a different template are not parity-tested.
    overrides = "".join(
        f"{{% set {key} = {json.dumps(value, ensure_ascii=False)} %}}"
        for key, value in template_arguments(recipe).items()
    )
    tokenizer.chat_template = overrides + tokenizer.chat_template
    tokenizer.save_pretrained(str(output))


def main() -> int:
    if len(sys.argv) != 4:
        return MERGE_FAILED
    adapter, manifest_file, output = map(Path, sys.argv[1:])
    try:
        merge(adapter, ModelArtifactManifest.model_validate_json(manifest_file.read_bytes()), output)
    except BaseModelUnavailableError:
        return BASE_MISSING
    except (RecipeRefusedError, AdapterError):
        return ADAPTER_MISMATCH
    except Exception as exc:
        if isinstance(exc, getattr(sys.modules.get("torch"), "OutOfMemoryError", ())):
            return OUT_OF_MEMORY
        return MERGE_FAILED
    return 0


if __name__ == "__main__":
    sys.exit(main())
