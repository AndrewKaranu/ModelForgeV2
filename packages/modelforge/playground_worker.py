"""Offline local generation for one exploratory prompt, without jobs or scoring."""

import os
import signal
import sys
from pathlib import Path
from typing import Any

from .base_snapshot import BaseModelUnavailableError, find_base_snapshot
from .chat_rendering import RecipeRefusedError, RenderError, prompt_sha256, render_chat
from .dataset_contracts import TextMessage
from .greedy_decode import decode_greedy
from .playground_contracts import (
    PLAYGROUND_SPEC_BYTES, PLAYGROUND_TIMEOUT, PlaygroundFailure, PlaygroundReply, PlaygroundResult, PlaygroundSpec,
)
from .unsloth_loading import load_adapter, load_base, load_tokenizer
from .worker_preflight import check_runtime


class PlaygroundRefused(Exception):
    def __init__(self, code: str):
        self.failure = PlaygroundFailure(code=code)


def _generate(model: Any, tokenizer: Any, torch: Any, inputs: Any, limit: int) -> PlaygroundReply:
    reply = decode_greedy(model, tokenizer, torch, inputs, limit)
    if reply.finish == "error" or not reply.text.strip():
        raise PlaygroundRefused("no_reply")
    return PlaygroundReply(text=reply.text, finish=reply.finish)


def compare(spec: PlaygroundSpec, runtime_dir: Path, adapter_dir: Path) -> PlaygroundResult:
    # Import Unsloth first so it can patch Transformers and PEFT.
    from unsloth import FastLanguageModel
    import torch

    config, request = spec.config, spec.request
    recipe = config.recipe
    if config.precision is None:
        raise PlaygroundRefused("runtime_mismatch")
    checked = check_runtime(torch, recipe, runtime_dir)
    if checked.issues or checked.runtime is None or (config.precision == "bf16" and checked.precision != "bf16"):
        raise PlaygroundRefused("runtime_mismatch")

    snapshot = find_base_snapshot(recipe)
    tokenizer = load_tokenizer(snapshot, recipe)
    prompt = render_chat(tokenizer, recipe, (TextMessage(role="user", content=request.prompt),), add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    limit = request.max_new_tokens
    count = inputs["input_ids"].shape[1]
    if not count:
        raise PlaygroundRefused("prompt_not_renderable")
    if count + limit > recipe.max_seq_length_limit:
        raise PlaygroundRefused("prompt_too_long")
    inputs = inputs.to("cuda")

    model = load_base(recipe, snapshot, quantization=config.settings.quantization, precision=config.precision,
                      max_seq_length=count + limit)
    FastLanguageModel.for_inference(model)
    if getattr(model, "max_seq_length", 0) < count + limit:
        raise PlaygroundRefused("runtime_mismatch")
    base = _generate(model, tokenizer, torch, inputs, limit)
    tuned_model = load_adapter(model, adapter_dir)
    FastLanguageModel.for_inference(tuned_model)
    if getattr(tuned_model, "max_seq_length", 0) < count + limit:
        raise PlaygroundRefused("runtime_mismatch")
    tuned = _generate(tuned_model, tokenizer, torch, inputs, limit)
    return PlaygroundResult(prompt_sha256=prompt_sha256(prompt), runtime=checked.runtime, base=base, tuned=tuned)


def main(arguments: list[str]) -> int:
    if len(arguments) != 3 or os.environ.get("HF_HUB_OFFLINE") != "1":
        return 2
    runtime, adapter, reply_fd = arguments
    # Bound work even if the controller disappears. The inherited GPU lock is released on exit.
    signal.alarm(PLAYGROUND_TIMEOUT)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    try:
        # This comes from the controller, not a browser-selected file or executable.
        spec = PlaygroundSpec.model_validate_json(sys.stdin.buffer.read(PLAYGROUND_SPEC_BYTES + 1))
        answer = compare(spec, Path(runtime), Path(adapter))
    except PlaygroundRefused as error:
        answer = error.failure
    except BaseModelUnavailableError:
        answer = PlaygroundFailure(code="base_unavailable")
    except RecipeRefusedError:
        answer = PlaygroundFailure(code="recipe_unavailable")
    except RenderError:
        answer = PlaygroundFailure(code="prompt_not_renderable")
    except Exception:
        # Library errors may contain file paths or prompt text. Don't reflect or log them.
        answer = PlaygroundFailure(code="generation_failed")
    with os.fdopen(int(reply_fd), "wb") as reply:
        reply.write(answer.model_dump_json().encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
