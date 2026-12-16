# MF-003b complete test-only Gemma 3 recipe for an isolated browser build

Status: Review. [Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

Base commit: `258d53ffbe15ab356cbac50957b12cd2d1a21498` on `main`.
Branch: `gemma-next`.

## Outcome

`tests/fixtures/gemma3-isolated-browser/recipes/gemma-3-1b-it-4bit.json` is a complete
`ModelRecipe` fixture for an isolated test runtime. It is test-only data: it is not under
`runtimes/unsloth/recipes`, does not change the default catalog, and is not loaded by
`runtimes/unsloth`. An isolated runtime that copies only this file into its own `recipes/`
directory loads it through the same `load_training_setup` path the controller uses.

The recipe keeps the incomplete candidate's model, tokenizer, template and quantization pins,
and completes the fields the runtime trial previously supplied only in scratch space. It keeps
`status: unverified`, so the browser's explicit acknowledgement gate and the server's
`unverified_recipe_not_acknowledged` refusal still apply.

## Settings tied to recorded evidence

| Recipe field(s) | Value | Evidence |
| --- | --- | --- |
| Base model, tokenizer revision | `unsloth/gemma-3-1b-it-unsloth-bnb-4bit` at `bfae90ad90f41a9be81bd68255d733bb80c97159` | Candidate pins and [GPU trial](mf-003b-gemma3-gpu-trial.md) |
| Chat template hash | `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4` | Tokenizer preflight and template fixture |
| `chat_template_kwargs` | `{}` | Candidate and locked-tokenizer preflight; no template override was used |
| `supports_tools` | `false` | Tool rows are unsupported; preflight rejects them before rendering |
| `supports_packing` | `false` | Unsupported; trial used unpacked assistant-only rows |
| `lora_target_modules` | all seven projections | WSL run attached all seven in each of 26 layers |
| `allowed_quantization` / default quantization | `["4bit"]` / `"4bit"` | WSL trial used the pinned 4-bit repository |
| `max_seq_length_limit` | `1024` | Long-context WSL evidence at `max_seq_length=1024`, batch 1, accumulation 1, 3 steps |
| `runtime_id` | `mf-unsloth-2026.11.12-lock-c09710a61d0d` | `gemma3_trial.runtime_id` of the locked runtime |
| Default `max_steps`, batch, accumulation, sequence length | `12`, `1`, `4`, `256` | Main WSL smoke run: batch 1, accumulation 4, limit 256, 12 optimizer steps |
| Other defaults (`learning_rate` 0.0002, `warmup_steps` 3, LoRA 16/16/0, `seed` 3407, `loss_target: assistant_only`, `eval_every_steps` 10, `save_every_steps` 10, `keep_checkpoints` 3) | defaults carried over from the scratch trial harness | [GPU trial](mf-003b-gemma3-gpu-trial.md) |

The checks in `tests/test_gemma3_test_recipe.py` read the recorded GPU notes, compare the
documented smoke/context settings with the recipe, and rebuild the expanded benchmark's fixed
base protocol under `4bit` + `bf16`. Its fingerprint matches the recorded WSL result
`92fecb67b547e68e8b98f00e7e057346d66ef8dd897c9a39c14bae4053d4642c`. They also verify the pins,
catalog exclusion, isolated-runtime loading, and the request/preflight gates below. No tokenizer
binary, model weights, GPU, SSH host, or network is used.

## Narrow role policy

`supports_system_role` is `false` and `supports_tools` is `false`. The shared preflight refuses
system messages (`system_role_unsupported`) and tool definitions/calls (`tools_unsupported`)
before rendering. This is deliberately narrower than the template and earlier candidate metadata:
Gemma 3 has no native system role, and the template's special handling only folds a leading
system message into the first user turn. A later system message can be accepted by the template's
alternation check in a non-user slot and rendered as its own `system` turn. A boolean cannot
express "leading system folded only" or reject later system turns while allowing the leading
case. The conservative `false` value makes the browser and controller reject every system row,
including the leading-system rows the GPU smoke and benchmark rendered. Supporting that narrower
leading-only policy needs a shared recipe-contract change with its owner.

## 4-bit BF16 scope — fields and browser gates that cannot be represented

The recipe enforces only 4-bit quantization through `allowed_quantization` and defaults; the
browser hides the quantization choice when only one value is allowed, and the server refuses
other values. The BF16 part of the scope cannot safely be represented today:

- `ModelRecipe` has no precision or allowed-precision field and forbids extra fields. Adding
  `precision` or `allowed_precision` fails validation.
- Precision is resolved from worker hardware (`finalize_precision` records source `hardware`);
  the shared contract accepts both `bf16` and `fp16`. Only the opt-in `gemma3_trial.py` scratch
  harness refuses non-BF16 preflight.
- The browser start form and evaluation form expose no precision control or gate, so a run of
  this recipe can use `fp16` on hardware without supported BF16. The test-only recipe must not be
  described as enforcing BF16.

Other gate limits:

- `max_seq_length_limit: 1024` is representable and proven for the 3-step batch-1/accumulation-1
  long-context path, but the browser allows any combination within the limit, including
  1024 tokens with the default 1 x 4 batch and 12 steps. The recipe cannot restrict the limit to
  one proven combination. Defaults therefore stay on the fully exercised 256-token smoke run.
- `supports_packing: false` and the single allowed quantization are represented in the browser
  and server; `eval_every_steps` is hidden by the browser and marked not applicable by the server
  when there is no validation dataset.
- `status: unverified` is represented: the browser requires its confirmation checkbox and the
  server returns `unverified_recipe_not_acknowledged` without it.

## Verification

```sh
uv run --locked --offline python -B -m unittest discover -s tests -p 'test_gemma3_test_recipe.py' -v
uv run --locked --offline python -B -m unittest discover -s tests -p 'test_gemma3_recipe.py' -v
```

### Recorded isolated WSL browser rehearsal

The matching benchmark fingerprint above describes the protocol, not dataset compatibility.
The isolated browser recipe rejects system messages and cannot run that benchmark unchanged.

Run `a211184f49c64396b8225cec665cab68` submitted through Chromium against a loopback WSL
controller with only the test recipe installed. It trained on 48 synthetic user/assistant rows
and reached `succeeded` with `clean_reload_generate` verification. Chromium downloaded the
85,627,247-byte adapter ZIP and compared its bytes with a separate export response.

The ZIP SHA-256 was `44b46f4cf73fedbb43e67243dfc9de60faf3bac6113e87b0aaf1e08fab4470b0`.
A fresh localhost export on WSL matched that digest. In a separate process with network model
loading disabled, `python -m check_export` reloaded that archive on the pinned base. Its prompt
and output digests matched the controller verification. This verifies the test recipe's browser
train/export/reload path; it does not enforce BF16 or expand the supported roles or settings.
The default catalog was not changed.
