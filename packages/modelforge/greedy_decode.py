"""Shared single-prompt generation and stop accounting for local inference."""

from dataclasses import dataclass
from typing import Any, Literal


class DecodeError(ValueError):
    """Generation did not respect its advertised token budget."""


@dataclass(frozen=True)
class GreedyReply:
    text: str
    tokens: int
    finish: Literal["stop", "length", "error"]


def decode_greedy(model: Any, tokenizer: Any, torch: Any, inputs: Any, limit: int) -> GreedyReply:
    prompt_tokens = inputs["input_ids"].shape[1]
    with torch.no_grad():
        answer = model.generate(
            **inputs, max_new_tokens=limit, do_sample=False, num_beams=1,
            temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True,
        )
    tokens = answer.sequences[0, prompt_tokens:]
    if not len(tokens):
        return GreedyReply("", 0, "error")
    if len(tokens) > limit:
        raise DecodeError("Generation exceeded the pinned token limit.")
    eos = model.generation_config.eos_token_id
    stop_ids = (eos,) if isinstance(eos, int) else eos or ()
    finish = "length" if len(tokens) == limit and int(tokens[-1]) not in stop_ids else "stop"
    text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return GreedyReply(text, len(tokens), finish)
