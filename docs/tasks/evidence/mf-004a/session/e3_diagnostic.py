"""MF-004a's E3 diagnostic: the session's adapter on MF-006b G11's 12 validation rows.

    HF_HUB_OFFLINE=1 RUNTIME_PYTHON -P e3_diagnostic.py SESSION MANIFEST_SHA256 MANIFEST_SIZE > e3.json

Run it with the training runtime's Python and the session's environment, while no controller or worker is
running. It takes the session's GPU lock. The product refuses to evaluate an adapter on its own validation
data, so this runs outside it, as Andrew decided on 2026-12-01.

It generates each reply three ways, then prints one JSON object with counts and SHA-256 hashes only:

- `g11`: exactly as G11 did. The adapter is loaded, then turned off for the base reply. 64 new tokens.
  Each hash is compared with MF-006b's saved held-out.json.
- `product_base`: the base model loaded on its own, before any adapter is attached, with the product's
  limits: 256 new tokens and the recipe's sequence limit.
- `product_adapter`: the same model after the saved adapter is attached, with the same limits.

Product replies are scored with the product's own scorer. No prompt, reply or row text is printed.
"""

import json
import shutil
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from modelforge.artifact_store import ArtifactStore
from modelforge.base_snapshot import find_base_snapshot
from modelforge.chat_rendering import prompt_sha256, render_chat
from modelforge.dataset_contracts import ArtifactRef, ConversationRow
from modelforge.eval_scoring import case_from_row, score_case
from modelforge.process_lock import gpu_lock_path, try_lock
from modelforge.training_contracts import ModelArtifactManifest
from modelforge.unsloth_loading import load_adapter, load_base, load_tokenizer

G11_TOKENS, PRODUCT_TOKENS = 64, 256


def main(session: Path, manifest_ref: ArtifactRef, source: Path) -> None:
    if (lock := try_lock(gpu_lock_path())) is None:
        sys.exit("Another job is using the GPU")
    import torch
    from unsloth import FastLanguageModel  # Import this before transformers and peft.

    store = ArtifactStore(session / "data")
    with tempfile.TemporaryDirectory(prefix="e3-", dir=session) as folder:
        target = Path(folder)
        # The adapter training run's artifact reference, from the run API.
        with store.open(manifest_ref) as stream:
            raw = stream.read()
        if ArtifactRef.from_bytes(raw) != manifest_ref:
            sys.exit("The model manifest's checksum doesn't match")
        manifest = ModelArtifactManifest.model_validate_json(raw)
        for file in manifest.files:
            with store.open(file.artifact) as stream, (target / file.path).open("xb") as copy:
                shutil.copyfileobj(stream, copy)
            if ArtifactRef.from_bytes((target / file.path).read_bytes()) != file.artifact:
                sys.exit("A copied adapter file doesn't match the manifest")

        config, recipe = manifest.resolved_config, manifest.resolved_config.recipe
        tokenizer = load_tokenizer(target, recipe)
        lines = (source / "runtimes/unsloth/fixtures/spike-validation.rows.jsonl").read_bytes().splitlines()
        rows = [row for row in map(ConversationRow.model_validate_json, lines)
                if row.messages[-1].role == "assistant" and not row.tools]
        cases = [case_from_row(row) for row in rows]
        prompts = []
        for row in rows:
            # As G11 did: the reply to the last user message.
            last = max(index for index, message in enumerate(row.messages) if message.role == "user")
            prompts.append(render_chat(tokenizer, recipe, row.messages[:last + 1], row.tools, add_generation_prompt=True))
        encoded = [tokenizer(prompt, add_special_tokens=False, return_tensors="pt") for prompt in prompts]

        def generate(model, inputs, tokens):
            inputs = inputs.to("cuda")
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=tokens, do_sample=False, temperature=None, top_p=None,
                                        pad_token_id=tokenizer.pad_token_id)
            return output[0, inputs["input_ids"].shape[1]:]

        snapshot = find_base_snapshot(recipe)
        model = load_base(recipe, snapshot, quantization=config.settings.quantization, precision=config.precision,
                          max_seq_length=recipe.max_seq_length_limit)
        FastLanguageModel.for_inference(model)
        found = {"rows": len(rows), "g11": [], "product_base": [], "product_adapter": []}

        def product(name, case, prompt, inputs):
            tokens = generate(model, inputs, PRODUCT_TOKENS)
            text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            eos = model.generation_config.eos_token_id
            stop = (eos,) if isinstance(eos, int) else eos or ()
            finish = "length" if len(tokens) == PRODUCT_TOKENS and int(tokens[-1]) not in stop else "stop"
            result = score_case(case, text, chat_template_sha256=recipe.chat_template_sha256,
                                prompt_sha256=prompt_sha256(prompt), prompt_tokens=int(inputs["input_ids"].shape[1]),
                                output_tokens=len(tokens), finish=finish)
            # G11 hashed stripped text, so compare with that too.
            found[name].append({"row_id": case.row_id, "correct": result.correct, "finish": finish,
                                "output_sha256": sha256(text.encode()).hexdigest(),
                                "stripped_sha256": sha256(text.strip().encode()).hexdigest()})

        for case, prompt, inputs in zip(cases, prompts, encoded, strict=True):
            product("product_base", case, prompt, inputs)
        model = load_adapter(model, target)
        FastLanguageModel.for_inference(model)
        for case, prompt, inputs in zip(cases, prompts, encoded, strict=True):
            product("product_adapter", case, prompt, inputs)
            # G11's own method and decoding, on the same loaded weights.
            g11 = {}
            for name, disabled in (("with_adapter", False), ("without_adapter", True)):
                if disabled:
                    with model.disable_adapter():
                        tokens = generate(model, inputs, G11_TOKENS)
                else:
                    tokens = generate(model, inputs, G11_TOKENS)
                text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                g11[f"{name}_sha256"] = sha256(text.encode()).hexdigest()
            found["g11"].append({"row_id": case.row_id, **g11})

    saved = {row["row_id"]: row for row in json.loads((source / "docs/tasks/evidence/mf-006b/held-out.json").read_text())}
    found["summary"] = {
        "product_base_correct": sum(row["correct"] is True for row in found["product_base"]),
        "product_adapter_correct": sum(row["correct"] is True for row in found["product_adapter"]),
        "g11_rows_identical_with_adapter": sum(saved[row["row_id"]]["with_adapter_sha256"] == row["with_adapter_sha256"] for row in found["g11"]),
        "g11_rows_identical_without_adapter": sum(saved[row["row_id"]]["without_adapter_sha256"] == row["without_adapter_sha256"] for row in found["g11"]),
        "g11_matches_with_adapter_then": sum(row["with_adapter_matches"] for row in saved.values()),
        "g11_matches_without_adapter_then": sum(row["without_adapter_matches"] for row in saved.values()),
        "product_base_equals_g11_without_adapter": sum(
            base["stripped_sha256"] == g11["without_adapter_sha256"] for base, g11 in zip(found["product_base"], found["g11"])),
        "product_adapter_equals_g11_with_adapter": sum(
            tuned["stripped_sha256"] == g11["with_adapter_sha256"] for tuned, g11 in zip(found["product_adapter"], found["g11"])),
    }
    del lock
    print(json.dumps(found, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), ArtifactRef(sha256=sys.argv[2], size_bytes=int(sys.argv[3])), Path(sys.argv[1]) / "src")
