# MF-003b Gemma 3 real-tokenizer preflight

Status — Implemented, pending the locked WSL run for recipe issue #28. [Issue #28](https://github.com/AndrewKaranu/ModelForgeV2/issues/28)

## Outcome

The opt-in CPU tests in `tests/test_gemma3_recipe.py` exercise ModelForge's `encode_row` with the archived Gemma 3 tokenizer. The recipe remains `unverified` in `recipe_candidates`. [Focused tests](../../tests/test_gemma3_recipe.py) · [Candidate evidence](mf-003b-gemma3-candidate.md)

## Scope and inputs

Set `MODELFORGE_GEMMA3_TOKENIZER_DIR` to a local copy of the three files from tokenizer revision `bfae90ad90f41a9be81bd68255d733bb80c97159`. The test verifies the raw SHA-256 of each file and stages those same bytes in a private temporary directory. Only these filenames reach the loader. [Candidate metadata](../../runtimes/unsloth/recipe_candidates/gemma-3-1b-it-4bit.json)

| Archived file | SHA-256 |
| --- | --- |
| `config.json` | `91ad9db2500cf0bce892e8683170942999155dba2c460acb48eccbf05b2799e6` |
| `tokenizer_config.json` | `a622f3103725cffe1f19deed01e8675cea4443bc3eff27680f9484e5dc4acf7b` |
| `tokenizer.json` | `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795` |

The test requires Transformers `5.17.0` from the Unsloth lock and a fast tokenizer. It sets Hugging Face offline and telemetry settings and hides CUDA devices before loading. ModelForge's `load_tokenizer` uses `local_files_only=True`, `trust_remote_code=False`, and `token=False`. It checks the loaded template SHA-256 against the candidate pin `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`. The test only uses tokenizer APIs. [Runtime lock](../../runtimes/unsloth/uv.lock) · [Tokenizer loader](../../packages/modelforge/unsloth_loading.py) · [Template fixture](../../tests/fixtures/gemma-3-1b-it-chat-template.jinja)

## Acceptance checks

| Case | What the tests check |
| --- | --- |
| One turn | The fixed render includes the user and model headers and trims `  Hi  ` to `Hi`. The generation prompt ends at the model header and prefixes the completed turn. |
| Two turns with a system instruction | The first user turn starts with `Answer briefly.` and two newlines. The second generation prompt retains the first completed assistant turn. Both generation and completed-turn renders match the expected prefixes. |
| Token offsets and supervision | Direct tokenization of the fixed text produces the same IDs as `encode_row` and one in-bounds character span per token. The actual supervised IDs decode to each reply plus `<end_of_turn>\n`. All other labels are `IGNORED_LABEL`, including the system text and both user turns. Repeat encoding produces the same IDs and labels. |
| Special tokens | Each row has one leading masked BOS (2), no PAD (0), one masked start marker (105) per turn, and one end marker (106) per turn. Only the assistant end markers receive labels. |
| Tools | A tool definition alone and a tool call with a result each fail `prepare_split` with `tools_unsupported` and zero encoded rows. A mock verifies that neither case reaches the tokenizer. |
| Opt-in and refusal | The default run skips the real-tokenizer class before importing Transformers or touching the archive. With the variable set, a missing or altered asset, missing or wrong Transformers version, or template digest mismatch fails setup. |

## Implementation handoff

The working-tree diff is based on `63f762b635b8f29f32782d2fdaa0330af93190a3` on `recipe-gemma3-preflight`. It changes the focused test file and this task note.

On macOS, the Python 3.12 controller environment passed 134 tests across Gemma, shared rendering, training contracts, Unsloth worker stand-ins and worker preflight, with the Jinja and real-tokenizer classes skipped. With cached Jinja 3.1.6, 75 tests across Gemma, shared rendering and training contracts passed with the real-tokenizer class skipped. A local CPU check verified the three archived pins, staged-file allowlist, default skip, and missing and altered asset refusals. It used a mock for the wrong-version and template refusals and an offset stand-in to exercise both new mask assertions. An actual opt-in invocation correctly failed setup because Transformers 5.17.0 was absent.

Run from the repository root with the already-installed locked WSL runtime and the archived files. The locked tokenizer's IDs, offsets, and masks remain to be verified by this run.

```sh
uv run --locked --offline python -B -m unittest discover -s tests -p test_gemma3_recipe.py -v
MODELFORGE_GEMMA3_TOKENIZER_DIR=/absolute/path/to/pinned-tokenizer \
  runtimes/unsloth/.venv/bin/python -B -m unittest discover -s tests -p test_gemma3_recipe.py -v
```
