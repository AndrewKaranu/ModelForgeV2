# MF-003b Qwen3-1.7B 4-bit candidate

Status — Review by parent

Issue #28. Branch `recipe-qwen3-validation`, based on `6edaf782ab36b4a505db6297be4b084ed009584b`. Changes are in the working tree.

## Outcome

The [Qwen3 candidate metadata](../../runtimes/unsloth/recipe_candidates/qwen3-1.7b-4bit.json) records the available pins and the non-thinking setting. The runtime loads JSON from `runtimes/unsloth/recipes`. The separate candidate file omits required `ModelRecipe` fields, including the template digest, and cannot be loaded as a recipe. The existing Llama recipe continues to load through the same catalog path.

## Upstream evidence

- The base repository is `unsloth/Qwen3-1.7B-unsloth-bnb-4bit`. Hugging Face lists commit `a972f4304f86a0a705d35b378d7a7675d58063a7` and the tokenizer assets at that revision. [Commit](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/commit/a972f4304f86a0a705d35b378d7a7675d58063a7) · [File tree](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/tree/a972f4304f86a0a705d35b378d7a7675d58063a7)
- The model config reports `Qwen3ForCausalLM`, a context limit of 40,960 positions, and bitsandbytes 4-bit NF4 with double quantization and bfloat16 compute. The tokenizer config reports `Qwen2Tokenizer`, `<|im_end|>` as EOS and `<|vision_pad|>` as padding. These describe upstream metadata. Choosing a training limit, precision, LoRA targets and defaults requires runtime evidence. [Model config](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/blob/a972f4304f86a0a705d35b378d7a7675d58063a7/config.json) · [Tokenizer config](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/blob/a972f4304f86a0a705d35b378d7a7675d58063a7/tokenizer_config.json)
- The model card documents `enable_thinking=False`. The revision contains a standalone Jinja file and an inline template in the tokenizer config. The parent fetched both exact revision assets. The standalone template SHA-256 is `96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d`; the decoded embedded template SHA-256 is `5da44855ab7e0641774d5ed0ff0b4f89671d01df7d316e54d06557a962211cb4`. They differ even after trimming outer whitespace. Which one the locked tokenizer actually loads still needs verification. [Model card](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/blob/a972f4304f86a0a705d35b378d7a7675d58063a7/README.md#enable_thinkingfalse) · [Standalone template](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/blob/a972f4304f86a0a705d35b378d7a7675d58063a7/chat_template.jinja)

## Acceptance evidence

The three [offline tests](../../tests/test_qwen3_recipe.py) passed. They check the candidate metadata against `ModelRecipe`, verify that the runtime catalog still loads Llama with the candidate present, and use a mock tokenizer to check that ModelForge passes the actual boolean `False`, a system message, the tool definition, object arguments and the original tool-result string. The 93 existing tests in the training-contract, chat-rendering and Unsloth runtime modules also passed.

An additional local Jinja probe used the template text from both revision-specific file views with synthetic rows and character token offsets. Both displayed templates produced the same results for these cases.

| Case | Observed result |
| --- | --- |
| Generation prompt with `enable_thinking=False` | Appended an empty thinking block to the assistant prompt. Omitting the setting removed that suffix in the probe. |
| System message, user message, one assistant reply | Preserved system text and passed the shared preflight prefix and masking checks with character offsets. |
| Two user/assistant turns | Preflight returned `prefix_unstable` for the first assistant reply. The empty thinking block present when that reply was final disappeared when the later turn was included. |
| One tool call and result, followed by an assistant reply | Rendered the tool definition, the call with object arguments and the result string. Preflight returned `prefix_unstable` for the first assistant turn. |

A subsequent CPU-only run on WSL with locked Transformers 5.17.0 and revision-pinned tokenizer assets loaded the standalone template (`96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d`). The single-turn generation prefix matched; the first completed turn was not a prefix of the two-turn render. The fast tokenizer returned 32 token IDs and 32 offsets for that two-turn sample. No model weights were loaded. Tool round-trip behavior with that actual tokenizer, SFT, VRAM, checkpoint resume, adapter reload and numerical behavior still require evidence.

```sh
uv run --locked --offline python -B -m unittest discover -s tests -p test_qwen3_recipe.py -v
uv run --locked --offline python -B -m unittest discover -s tests -v
```

The full CPU suite ran 846 tests with 789 passing and five skipped. The other 52 errored on loopback socket binds denied by the sandbox. The approval request to retry a representative CLI test with loopback access failed.

## Implementation handoff

Before catalog promotion, reproduce the tool round-trip with the locked tokenizer and confirm the supervision boundaries with real token offsets. Resolve the reproduced multi-turn prefix instability before collecting GPU training, checkpoint and reload evidence. The opt-in CPU [prefix diagnostic](mf-003b-qwen3-prefix-diagnostic.md) turns that resolution into a reported verdict. The real offline WSL run used eight revision-verified tokenizer files and selected the standalone template. With `enable_thinking=False`, the single-turn generation prompt was not a prefix of the completed turn, and the shared encoder refused the appended-turn case because rendering changed earlier text. Keep the candidate unselectable until both failures are resolved with real token-offset evidence.

For Gemma 3, reuse the metadata checks and synthetic prefix cases with Gemma's own pinned model and tokenizer. Establish its accepted roles, tool behavior and special-token boundaries before choosing capability flags and collecting its own GPU evidence.
