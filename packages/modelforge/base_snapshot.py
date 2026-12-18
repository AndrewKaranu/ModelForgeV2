"""Find a recipe's base model at its pinned revision.

Load the returned folder, not the repository name or an adapter folder. A folder can't
resolve to another revision, but a name can follow a branch, or be changed by a library.
"""

import json
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from .chat_rendering import RecipeRefusedError, template_arguments
from .training_contracts import ModelRecipe, RunError


# Weights, tokenizer, and config files only. This leaves out pickled weights and Python code.
_FILES = ("*.json", "*.safetensors", "*.jinja", "*.model", "*.txt")
HUB_ENDPOINT = "https://huggingface.co"
LOCAL_MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "tokenizer.model",
    "vocab.json", "merges.txt", "model.safetensors", "model.safetensors.index.json", "model-*-of-*.safetensors",
)
_WEIGHTS = "model.safetensors"
_WEIGHTS_INDEX = "model.safetensors.index.json"
_HUB_ACCESS_HELP = (
    "Check the repository ID and your access. For a gated or private model, accept its terms if required, "
    "sign in with hf auth login using an account with read access, then retry with --use-hf-token."
)


class BaseModelUnavailableError(RuntimeError):
    """The pinned base model can't be used. Messages never include local paths."""

    def __init__(self, message: str):
        super().__init__(message)
        self.error = RunError(code="base_model_unavailable", message=message, retryable=True)


def _hub_access_denied(error: BaseException) -> bool:
    """Classify a Hub refusal without reading or displaying its message, URL, or headers."""
    try:
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    except ImportError:
        return False
    # A snapshot cache miss may wrap the original provider refusal.
    for _ in range(4):
        if isinstance(error, GatedRepoError) or (
            isinstance(error, HfHubHTTPError) and getattr(error.response, "status_code", None) in (401, 403)
        ):
            return True
        if error.__cause__ is None:
            break
        error = error.__cause__
    return False


def _hub_snapshot(**arguments) -> str:
    from huggingface_hub import constants, snapshot_download

    if constants.HF_HUB_OFFLINE:
        arguments["local_files_only"] = True
        arguments["token"] = False
    return snapshot_download(**arguments)


def _is_complete(folder: Path, *, strict: bool = False) -> bool:
    """Check the files needed for loading.

    Building masks needs token positions, so the tokenizer must be a fast one, which is
    stored in tokenizer.json. A tokenizer config can exist without it.

    Offline, Hugging Face can return a partial download if it has no saved file list to check.
    """
    names = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    try:
        if (folder / _WEIGHTS_INDEX).is_file():
            shards = set(json.loads((folder / _WEIGHTS_INDEX).read_text(encoding="utf-8"))["weight_map"].values())
            if not shards or any(
                PurePosixPath(shard).name != shard or (strict and not shard.endswith(".safetensors"))
                for shard in shards
            ):
                return False
            names.extend(shards)
        else:
            names.append(_WEIGHTS)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return all((folder / name).is_file() for name in names) and (
        not strict or not (folder / "adapter_config.json").is_file()
    )


def _snapshot(
    recipe: ModelRecipe, download: Callable[..., str], *, local_files_only: bool, hf_token: str | None = None,
) -> Path:
    template_arguments(recipe)  # Refuse an unusable recipe before downloading anything.
    base = recipe.base_model
    if recipe.tokenizer_revision != base.revision:
        raise RecipeRefusedError("Recipes with different model and tokenizer revisions aren't supported yet.")
    local = recipe.recipe_id.startswith("local-hf-")
    name = f"{base.repo_id} at {base.revision[:12]}"
    try:
        arguments = {"endpoint": HUB_ENDPOINT} if local and not local_files_only else {}
        found = download(
            repo_id=base.repo_id, revision=base.revision, allow_patterns=list(LOCAL_MODEL_FILES if local else _FILES),
            local_files_only=local_files_only, token=hf_token if local and not local_files_only and hf_token else False,
            **arguments,
        )
        # Follow links, so a link to another revision's folder is refused.
        folder = Path(found).resolve(strict=True)
    except Exception as error:
        if local and not local_files_only and _hub_access_denied(error):
            raise BaseModelUnavailableError(f"Hugging Face denied access to {name}. {_HUB_ACCESS_HELP}") from None
        if local and local_files_only:
            action = "Run modelforge recipe verify with the worker's Hugging Face cache settings"
        else:
            action = "Run preflight again" if local_files_only else "Check the worker's network connection and disk space"
        raise BaseModelUnavailableError(f"Couldn't get {name}. {action}, then retry.") from None

    repository = "models--" + base.repo_id.replace("/", "--")
    if (folder.name, folder.parent.name, folder.parent.parent.name) != (base.revision, "snapshots", repository):
        raise BaseModelUnavailableError(f"The files found aren't {name}. Check the Hugging Face cache, then retry.")
    if not _is_complete(folder, strict=local):
        action = ("Check disk space and run modelforge recipe verify with the worker's Hugging Face cache settings"
                  if local else "Run preflight again")
        raise BaseModelUnavailableError(f"The download of {name} is incomplete. {action}, then retry.")
    return folder


def download_base_snapshot(recipe: ModelRecipe, *, download: Callable[..., str] = _hub_snapshot) -> Path:
    """Download the pinned base model if needed, and return its folder. Only preflight uses the network."""
    return _snapshot(recipe, download, local_files_only=False)


def download_local_snapshot(recipe: ModelRecipe, *, hf_token: str | None = None) -> Path:
    """Explicit local-recipe provisioning; no credentials outside this Hub download."""
    if not recipe.recipe_id.startswith("local-hf-"):
        raise ValueError("Only local recipes use this provisioning path")
    return _snapshot(recipe, _hub_snapshot, local_files_only=False, hf_token=hf_token)


def find_base_snapshot(recipe: ModelRecipe, *, download: Callable[..., str] = _hub_snapshot) -> Path:
    """Return the pinned base model's folder without using the network, or fail."""
    return _snapshot(recipe, download, local_files_only=True)
