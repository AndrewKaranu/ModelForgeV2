# MF-003b Gemma 3 1B 4-bit candidate

## Locked-tokenizer check on Linux

A CPU-only WSL run with Transformers 5.17.0 loaded the pinned tokenizer assets without model weights. The loaded template SHA-256 was `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`. The leading system text survived, both the generation and completed-turn prefixes matched in the two-turn sample, and the tokenizer returned 32 IDs and 32 offsets, with one BOS and distinct pad/EOS IDs (0/106). This is not GPU, training, or adapter-reload evidence.

Status — Ready for parent review

The working-tree diff is on `recipe-gemma3-validation`, based on `6edaf782ab36b4a505db6297be4b084ed009584b`. [Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

## Outcome

The candidate metadata pins the model, tokenizer and embedded template. The candidate lives in `recipe_candidates` and has status `unverified`. `load_training_setup` reads the `recipes` directory. The candidate leaves runtime ID, training defaults, sequence-length limit, packing and LoRA targets for runtime validation. [Candidate metadata](../../runtimes/unsloth/recipe_candidates/gemma-3-1b-it-4bit.json)

## Pinned upstream metadata

- The model and tokenizer use `unsloth/gemma-3-1b-it-unsloth-bnb-4bit` at `bfae90ad90f41a9be81bd68255d733bb80c97159`. The model config reports `gemma3_text`, `Gemma3ForCausalLM`, 32,768 positions and bitsandbytes 4-bit NF4 with double quantization and bfloat16 compute. [Model config](https://huggingface.co/unsloth/gemma-3-1b-it-unsloth-bnb-4bit/blob/bfae90ad90f41a9be81bd68255d733bb80c97159/config.json)
- The tokenizer config reports `GemmaTokenizer`, `<pad>` at ID 0, `<bos>` at ID 2 and `<end_of_turn>` as EOS at ID 106. `<start_of_turn>` is a special token at ID 105. The Jinja fixture contains the exact decoded `chat_template` in UTF-8, with SHA-256 `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`. The candidate specifies an empty template-argument object. [Tokenizer config](https://huggingface.co/unsloth/gemma-3-1b-it-unsloth-bnb-4bit/blob/bfae90ad90f41a9be81bd68255d733bb80c97159/tokenizer_config.json) · [Jinja fixture](../../tests/fixtures/gemma-3-1b-it-chat-template.jinja)

## Offline acceptance evidence

The focused tests check the pins, template digest and catalog exclusion. Mock checks cover the messages and arguments that ModelForge forwards and the rejection of tool definitions and calls before preflight rendering. An offline metadata check compared the extracted fixture byte-for-byte with the supplied `tokenizer_config.json` and matched the declared special tokens to the model and tokenizer config IDs. [Focused tests](../../tests/test_gemma3_recipe.py)

Five tests execute the pinned template with Jinja 3.1.6 on synthetic messages, through a text-only adapter to ModelForge's shared renderer.

| Case | Observed result |
| --- | --- |
| Plain text and a leading system instruction | The template uses `user` and `model` turn markers. A leading system instruction becomes the first user turn's text prefix, followed by two newlines. |
| Two user/assistant turns | The generation prompt is a stable prefix of each completed assistant turn, and each completed turn is a stable prefix of the full rendered text. |
| Invalid user/assistant order | An assistant first or consecutive user or assistant messages produce `template_error`. The alternation guard distinguishes user from other roles. It rejects a later system message in a user slot and can render one in a non-user slot as a separate `system` turn. |
| Tool definitions and calls | The template omits the definitions and calls. Preflight rejects tool-bearing rows because `supports_tools` is `false`. |

```sh
uv run --locked --offline python -B -m unittest discover -s tests -p test_gemma3_recipe.py -v
uv run --locked --offline --with jinja2==3.1.6 python -B -m unittest discover -s tests -p test_gemma3_recipe.py -v
```

The first command passed all four metadata, catalog and mock checks and skipped the Jinja class. The second passed all nine checks using cached Jinja. A combined run passed 139 tests across Gemma, training contracts, chat rendering, the Unsloth worker stand-ins and worker preflight. The existing API catalog and submission refusal tests also passed.

Extending the combined run to the SFT job and checkpoint modules yielded 253 passes out of 260 tests. The seven controller tests errored during setup when the sandbox denied their loopback socket binds.

## Implementation handoff

Parent review and publication are pending. The locked Transformers tokenizer, token IDs and offsets during rendering, assistant-only loss masks, and GPU training, precision, VRAM, checkpoint resume and adapter reload remain unverified. Before promoting the candidate, load the exact tokenizer revision through the locked runtime, reproduce these cases with real token offsets, and use GPU evidence to choose the runtime settings.
