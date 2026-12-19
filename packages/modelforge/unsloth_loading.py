"""Load the pinned tokenizer, base model, and adapters.

Training, verification, and evaluation use the same functions, so they can't load different
models or render different prompts. Nothing here imports an ML library until it's called.
If a process needs a model, it must import Unsloth first, before transformers and peft. Loading
a tokenizer imports transformers.
"""

import json
import os
from pathlib import Path
from typing import Any

from .base_snapshot import BaseModelUnavailableError
from .chat_rendering import check_chat_template
from .training_contracts import BaseModelRef, ModelRecipe, Precision, Quantization, ResolvedSftConfig


ADAPTER_CONFIG = "adapter_config.json"


class AdapterError(Exception):
    """An adapter's files can't be loaded completely. Messages never include library errors."""


def load_tokenizer(folder: Path, recipe: ModelRecipe) -> Any:
    """Load a tokenizer from a folder and check its chat template.

    Don't use the tokenizer that Unsloth returns with a model. Unsloth can change its chat
    template, padding token, and padding side, so it might not match the one preflight used.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False, token=False, padding_side="right",
    )
    check_chat_template(tokenizer, recipe)
    return tokenizer


def load_base_model(config: ResolvedSftConfig, folder: Path, *, max_seq_length: int) -> Any:
    """Load the pinned base with the settings resolved for an SFT run."""
    return load_base(config.recipe, folder, quantization=config.settings.quantization,
                     precision=config.precision, max_seq_length=max_seq_length)


def load_base(
    recipe: ModelRecipe, folder: Path, *, quantization: Quantization, precision: Precision | None, max_seq_length: int,
) -> Any:
    """Load the base model from its pinned folder, and from nowhere else.

    Training must pass its own limit. To generate, pass enough for the whole prompt and reply,
    even if that's more than the training limit. Unsloth cuts a longer prompt and only logs a
    warning. Never pass more than the base model supports, because Unsloth can then change how
    it handles positions.

    `folder` must come from `find_base_snapshot`. Unsloth can replace a repository name with
    another one and then ignore its revision. If the folder has an adapter config, it loads
    the base model named there without a revision. It reports each model it chooses before
    loading it, so any other choice stops the load.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        # Hugging Face reads this when it's imported, so it must be set before the process starts.
        raise RuntimeError("Set HF_HUB_OFFLINE=1 before starting a process that loads a model")

    # Unsloth must patch transformers and peft before anything else imports them.
    from unsloth import FastLanguageModel
    import torch

    chosen: list[str] = []
    name = f"{recipe.base_model.repo_id} at {recipe.base_model.revision[:12]}"

    def check(model_name: str) -> None:
        chosen.append(model_name)
        if model_name != str(folder):
            raise BaseModelUnavailableError(f"Unsloth tried to load a different model instead of {name}.")

    model, _ = FastLanguageModel.from_pretrained(
        model_name=str(folder),
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
        load_in_4bit=quantization == "4bit",
        use_exact_model_name=True,
        local_files_only=True,
        trust_remote_code=False,
        # Never use a saved Hugging Face token.
        token=False,
        on_model_resolved=check,
        **({"use_safetensors": True} if recipe.recipe_id.startswith("local-hf-") else {}),
    )
    if not chosen:
        raise BaseModelUnavailableError(f"Unsloth didn't confirm that it loaded {name}.")
    return model


def _is_out_of_memory(error: BaseException) -> bool:
    import torch

    return isinstance(error, torch.OutOfMemoryError)


def load_adapter(model: Any, folder: Path) -> Any:
    """Add a saved adapter to a base model for inference. Every tensor must match."""
    from peft import PeftModel

    try:
        # By default, PEFT only warns about missing and unexpected tensors.
        return PeftModel.from_pretrained(
            model, str(folder), is_trainable=False, strict_adapter_check="error", local_files_only=True, token=False,
        )
    except Exception as error:
        if _is_out_of_memory(error):
            raise
        raise AdapterError("The adapter's files don't match the base model.") from error


def load_adapter_weights(model: Any, folder: Path) -> None:
    """Load a checkpoint's adapter into a model that's ready to train. Every tensor must match.

    Trainer loads the adapter again when it resumes, but only warns if tensors don't match.
    """
    try:
        model.load_adapter(str(folder), "default", is_trainable=True, strict_adapter_check="error")
    except Exception as error:
        if _is_out_of_memory(error):
            raise
        raise AdapterError("The checkpoint's adapter doesn't match the model.") from error


def pin_adapter_base(folder: Path, base: BaseModelRef) -> None:
    """Record the pinned base model in a saved adapter's config, instead of a path on this machine.

    Never load the base model from an adapter folder alone. Libraries can ignore this revision.
    """
    path = folder / ADAPTER_CONFIG
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(base_model_name_or_path=base.repo_id, revision=base.revision)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
