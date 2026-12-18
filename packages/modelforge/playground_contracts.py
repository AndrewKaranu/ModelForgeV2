"""Bounded exploratory prompts and outputs, separate from scored evaluation artifacts."""

from typing import Annotated, Literal

from pydantic import Field

from .dataset_contracts import NonBlank, Sha256Digest, _Contract
from .training_contracts import ResolvedSftConfig, RuntimeFingerprint


PLAYGROUND_TIMEOUT = 180
PLAYGROUND_INPUT_BYTES = 64 * 1024
PLAYGROUND_SPEC_BYTES = 512 * 1024
PLAYGROUND_REPLY_BYTES = 512 * 1024


class PlaygroundPrompt(_Contract):
    prompt: Annotated[NonBlank, Field(max_length=8000)]
    max_new_tokens: Annotated[int, Field(ge=1, le=512)] = 128


class PlaygroundSpec(_Contract):
    request: PlaygroundPrompt
    config: ResolvedSftConfig


class PlaygroundReply(_Contract):
    text: Annotated[str, Field(max_length=32768)]
    finish: Literal["stop", "length"]


class PlaygroundResult(_Contract):
    prompt_sha256: Sha256Digest
    runtime: RuntimeFingerprint
    base: PlaygroundReply
    tuned: PlaygroundReply


class PlaygroundFailure(_Contract):
    code: Literal[
        "unavailable", "gpu_busy", "adapter_unavailable", "invalid_prompt",
        "runtime_mismatch", "base_unavailable", "prompt_too_long", "no_reply", "generation_failed", "timed_out",
        "recipe_unavailable", "prompt_not_renderable", "configuration_too_large", "cancelled",
    ]
