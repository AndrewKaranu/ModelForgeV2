# MF-003b Qwen3 real-tokenizer prefix diagnostic

Status — Implemented, real run blocked on a trusted per-file pin set for recipe issue #28. [Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

## Outcome

An opt-in CPU diagnostic in `tests/test_qwen3_recipe.py` (`Qwen3TokenizerPrefixDiagnosticTests`) loads the archived Qwen3 tokenizer offline, reports which pinned template the locked tokenizer selected, and reports whether earlier assistant supervision survives an appended turn in the supported thinking mode. Its preconditions now require a separately supplied JSON pin set for every tokenizer file before Transformers is imported. The diagnostic refuses extra, missing, symlinked and non-regular entries, never fetches, never derives expected digests from the input directory, and stages the verified bytes in a private directory before loading. The recipe stays `unverified` in `recipe_candidates`, and the candidate file, renderer, catalog, and lockfiles are unchanged. [Focused tests](../../tests/test_qwen3_recipe.py) · [Candidate evidence](mf-003b-qwen3-candidate.md)

## Scope and inputs

Set `MODELFORGE_QWEN3_TOKENIZER_DIR` to a local copy of the tokenizer assets at revision `a972f4304f86a0a705d35b378d7a7675d58063a7` of `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (at least `chat_template.jinja`, `tokenizer_config.json`, and the vocabulary files). Set `MODELFORGE_QWEN3_TOKENIZER_PINS` to a separately supplied JSON object outside that directory, mapping every filename in it to its lowercase raw SHA-256:

```json
{"chat_template.jinja": "<sha256>", "tokenizer_config.json": "<sha256>", "tokenizer.json": "<sha256>"}
```

The example is abbreviated; the real pin set must list every file in the directory, including the vocabulary and config files. The directory must contain exactly the pinned filenames: a missing pin entry, an extra file, a symlinked file or directory, or any non-regular entry is refused before staging. The pin file itself must be a regular file, must not be a symlink, and must not be inside the tokenizer directory. The diagnostic never computes expected hashes from the tokenizer directory and never fetches them; the pin set must come from a trusted channel. It stages the exact bytes that matched and loads the tokenizer from that private copy. A run with the directory but no pin set fails before importing Transformers, because no complete trusted per-file pin set is archived in the repository.

The diagnostic requires Transformers `5.17.0` from the Unsloth lock and a fast tokenizer. It sets Hugging Face offline and telemetry settings and hides CUDA devices before loading, and ModelForge's `load_tokenizer` uses `local_files_only=True`, `trust_remote_code=False`, and `token=False`. Only tokenizer APIs are used; no model weights are loaded. The default run skips the class before importing Transformers.

The two template digests recorded in the candidate evidence remain the template-identification pins. The diagnostic verifies the standalone file's raw SHA-256 and the decoded embedded template's SHA-256, refuses a directory whose template sources are missing or altered, and identifies the template the locked tokenizer actually selected by digest. It then proves that ModelForge's `check_chat_template` accepts the selected pin and refuses the other one, and that the loaded end and pad tokens match the pinned metadata (`<|im_end|>`, `<|vision_pad|>`).

| Pinned source | SHA-256 |
| --- | --- |
| `chat_template.jinja` (raw bytes) | `96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d` |
| `tokenizer_config.json` `chat_template` (decoded) | `5da44855ab7e0641774d5ed0ff0b4f89671d01df7d316e54d06557a962211cb4` |

The supported thinking mode is the recipe's only template argument, `enable_thinking=False`, taken from the candidate metadata. [Runtime lock](../../runtimes/unsloth/uv.lock) · [Tokenizer loader](../../packages/modelforge/unsloth_loading.py)

## Acceptance checks

| Case | What the tests check |
| --- | --- |
| Template pins | The two pins are distinct, so identification can't be ambiguous. Offline tests exercise the staging against fabricated pins: a matching directory is accepted, and a missing or altered `chat_template.jinja`, an unreadable `tokenizer_config.json`, a missing or non-string `chat_template`, or an altered embedded template each fail with the offending filename. |
| Pin set | A non-empty JSON object of bare filenames to lowercase SHA-256 digests is required. Empty or malformed JSON, a non-object, a repeated filename, an uppercase, short or non-string digest, and a parent, absolute, nested or empty filename are refused. The pin set must be a regular file outside the tokenizer directory; a symlink, a directory, or a file inside the directory is refused. |
| Exact files | The directory must contain exactly the pinned filenames. An extra file, a missing pinned file, a symlinked file, a symlinked tokenizer directory, or a non-regular entry is refused before staging, and a failed verification leaves nothing staged. Verified bytes are copied to an empty private directory, and a non-empty destination is refused. |
| No inference or fetch | An empty pin set is refused instead of being learned from the directory. The offline flags are set before Transformers is imported, the loader uses `local_files_only=True` and `token=False`, and only the staged copy is loaded. |
| Identification | The loaded template digest must match exactly one pin; an unknown digest is refused, and each pin identifies its own source. |
| Refusals | Without both variables the class skips before importing Transformers. With the directory set but no pin set, setup fails with the pin requirement. With the directory set but empty, setup fails. Without Transformers `5.17.0` installed, setup fails with the version requirement before loading. |
| Single turn | `encode_row` succeeds on one user and assistant turn, with the same IDs as direct tokenization of the full render, one label per token, one character offset per token, one supervised run that contains the reply text and the `<|im_end|>` ID, and prefix stability for the generation prompt and completed turn. |
| Appended turn | `encode_row` on two user and assistant turns either supervises both replies under the same checks, or reports precisely that earlier assistant supervision does not survive an appended turn in the supported mode, as a skip whose message names the failing message and the `prefix_unstable` reason. |

The prior WSL probe saw `prefix_unstable` on the first reply with the empty thinking block appearing only while that reply was final, so the appended-turn verdict is expected to be a skip that records the instability rather than a pass.

## Real-tokenizer result — rendering is not prefix stable

The real CPU run used Transformers `5.17.0` on WSL with Hugging Face offline mode enabled and CUDA hidden. The eight staged files matched the exact revision's published Git blob IDs or LFS SHA-256 before conversion to the [per-file SHA-256 pin set](evidence/qwen3-tokenizer-pins.json). Tokenizer files and model weights are not checked in.

The locked loader selected the standalone `chat_template.jinja`. After correcting an off-by-one in the diagnostic's assistant index, the single-turn case passed. The WSL run had 27 passes and one diagnostic skip that recorded the appended-turn refusal. With `enable_thinking=False`, both the generation prompt and the completed final reply contain an empty `<think>` block; the same reply loses that block when a later turn is appended, so the shared encoder refuses the row at message 2. Keep Qwen3 unselectable until a fix preserves correct supervision with real token offsets, including the tool-call case.

## Run commands

```sh
uv run --locked --offline python -B -m unittest discover -s tests -p test_qwen3_recipe.py -v
MODELFORGE_QWEN3_TOKENIZER_DIR=/absolute/path/to/pinned-tokenizer \
MODELFORGE_QWEN3_TOKENIZER_PINS=/absolute/path/to/trusted-pins.json \
  runtimes/unsloth/.venv/bin/python -B -m unittest discover -s tests -p test_qwen3_recipe.py -v
```
