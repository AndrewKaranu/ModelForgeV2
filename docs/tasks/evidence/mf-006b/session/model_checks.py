"""MF-006b's checks that use the real tokenizer and model directly (G2, part of G10, and G11).

    HF_HUB_OFFLINE=1 PYTHON -P model_checks.py {g2,g10_models,g11}

Run this with the training runtime's Python, while no controller is running. The checks that load
a model take the same GPU lock as training. For g10_models, HF_HOME must be the decoy cache.
"""

import importlib.util
import json
import os
import shutil
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session import EVIDENCE, FIXTURES, MF003A, RUNS, RUNTIME, SESSION, Check, load, save  # noqa: E402

from modelforge.artifact_store import ArtifactStore  # noqa: E402
from modelforge.base_snapshot import BaseModelUnavailableError, find_base_snapshot  # noqa: E402
from modelforge.chat_rendering import (  # noqa: E402
    RecipeRefusedError,
    prompt_sha256,
    render_chat,
    template_arguments,
)
from modelforge.dataset_contracts import ArtifactRef, ConversationRow  # noqa: E402
from modelforge.process_lock import gpu_lock_path, try_lock  # noqa: E402
from modelforge.sft_preflight import prepare_split  # noqa: E402
from modelforge.training_contracts import ModelArtifactManifest, ModelRecipe, ResolvedSftConfig  # noqa: E402
from modelforge.unsloth_loading import AdapterError, load_adapter, load_base_model, load_tokenizer  # noqa: E402

NEW_TOKENS = 64
RECIPE = ModelRecipe.model_validate_json((RUNTIME / "recipes/llama-3.2-1b-instruct-qlora.json").read_bytes())


def module(name):
    spec = importlib.util.spec_from_file_location(name, RUNTIME / f"{name}.py")
    found = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def rows(split):
    lines = (FIXTURES / f"spike-{split}.rows.jsonl").read_bytes().splitlines()
    return [ConversationRow.model_validate_json(line) for line in lines]


def take_gpu():
    """Keep the returned lock until this process exits."""
    if (lock := try_lock(gpu_lock_path())) is None:
        sys.exit("Another job is using the GPU")
    return lock


def published(label):
    """Copy a published model out of the artifact store, checking every file's size and checksum."""
    manifest = ModelArtifactManifest.model_validate_json((RUNS / label / "model.json").read_bytes())
    store, target = ArtifactStore(SESSION / "data"), SESSION / "tools" / f"model-{label}-{os.getpid()}"
    target.mkdir(parents=True)
    for file in manifest.files:
        with store.open(file.artifact) as source, (target / file.path).open("xb") as copy:
            shutil.copyfileobj(source, copy)
    return manifest, target


def g2(check):
    spike, stage = module("mf003a_spike"), module("sft_stage")
    tokenizer = load_tokenizer(find_base_snapshot(RECIPE), RECIPE)
    recorded, lengths = load(MF003A / "inspect.json"), {}
    for split, count in (("train", 96), ("validation", 16)):
        found = rows(split)
        prepared = prepare_split(tokenizer, RECIPE, 2048, split, found)
        check.expect(f"{split}: every row is accepted", (len(prepared.rows), prepared.issues), (count, ()))
        different = []
        for row, ours in zip(found, prepared.rows, strict=True):
            theirs = spike.encode_row(tokenizer, row, 100_000, template_arguments(RECIPE))
            if (render_chat(tokenizer, RECIPE, row.messages, row.tools), list(ours.input_ids), list(ours.labels)) != (
                    theirs["text"], theirs["input_ids"], theirs["labels"]):
                different.append(row.row_id)
        check.expect(f"{split}: text, tokens, and labels match the spike", different, [])
        lengths[split] = [len(row.input_ids) for row in prepared.rows]
        measured = {"tokens": sum(lengths[split]), "max_row_tokens": max(lengths[split]),
                    "supervised_tokens": sum(row.supervised_tokens for row in prepared.rows)}
        check.expect(f"{split}: token counts match MF-003a", measured, {name: recorded[split][name] for name in measured})
    check.expect("the 129-token run's rows have 71 and 88 tokens", lengths["train"][:2], [71, 88])

    call = lambda number: {"id": f"c{number}", "name": "lookup", "arguments": {"id": number}}
    result = lambda number: {"role": "tool", "tool_call_id": f"c{number}", "content": '{"found": true}'}
    tool = {"name": "lookup", "description": "Look up", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}
    user, answer = {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Done"}
    for label, messages, reason in (
        ("text with a call", [user, {"role": "assistant", "content": "Looking", "tool_calls": [call(1)]}, result(1), answer],
         "content_not_rendered"),
        ("several calls", [user, {"role": "assistant", "tool_calls": [call(1), call(2)]}, result(1), result(2), answer],
         "template_error"),
    ):
        row = ConversationRow.model_validate_json(json.dumps({
            "row_id": "unsupported", "source": {"source_id": "check", "line_number": 1},
            "messages": messages, "tools": [tool]}))
        issues = prepare_split(tokenizer, RECIPE, 2048, "train", [row]).issues
        check.expect(f"{label}: refused by row ID", [(i.code, i.row.row_id, i.row.reason) for i in issues],
                     [("dataset_incompatible", "unsupported", reason)])
    old = ResolvedSftConfig.model_validate_json((MF003A / "resolved-config.json").read_bytes())
    try:
        template_arguments(old.recipe)
        refused = False
    except RecipeRefusedError:
        refused = True
    check.expect("version 1 is refused", refused)

    record, text = stage.trained_prompt(tokenizer, RECIPE), stage.served_prompt(tokenizer, RECIPE)
    check.expect("the tool-result prompt has 223 tokens", len(record["input_ids"]), 223)
    check.expect("the tool result is still a JSON-encoded string",
                 json.dumps('{"status": "in transit", "city": "Oslo"}') in text)
    # This example is fixed, and has no user data.
    save(EVIDENCE / "prompt.json", {**record, "text": text})

    from transformers import DataCollatorForSeq2Seq

    longest = max(prepare_split(tokenizer, RECIPE, 251, "train", rows("train")).rows, key=lambda row: len(row.input_ids))
    item = {"input_ids": list(longest.input_ids), "labels": list(longest.labels),
            "attention_mask": [1] * len(longest.input_ids)}
    widths = [DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=multiple)(
        [dict(item)])["input_ids"].shape[1] for multiple in (None, 8)]
    check.expect("the longest batch is 251 tokens, and the old padding would make it 256", widths, [251, 256])


def g10_models(check):
    lock = take_gpu()
    import torch
    from unsloth import FastLanguageModel  # noqa: F401  Import this before transformers and peft.
    from huggingface_hub import snapshot_download
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    base = RECIPE.base_model
    check.expect("main resolves to the decoy",
                 Path(snapshot_download(base.repo_id, local_files_only=True)).name, "dec0" * 10)
    snapshot = find_base_snapshot(RECIPE)
    check.expect("the lookup returns the pinned revision", snapshot.name, base.revision)
    missing = RECIPE.model_copy(update={
        "base_model": base.model_copy(update={"revision": "ab" * 20}), "tokenizer_revision": "ab" * 20})
    try:
        refused = find_base_snapshot(missing).name
    except BaseModelUnavailableError as problem:
        refused = problem.error.code
    check.expect("a revision that isn't in the offline cache is refused", refused, "base_model_unavailable")

    manifest, folder = published("g3")
    config = manifest.resolved_config
    limit = config.settings.max_seq_length
    saved = load_file(folder / "adapter_model.safetensors")
    model = load_adapter(load_base_model(config, snapshot, max_seq_length=limit), folder)
    live = get_peft_model_state_dict(model)
    check.expect("every adapter tensor is loaded", sorted(live), sorted(saved))
    check.expect("every adapter tensor matches its file",
                 [name for name in saved if not torch.equal(saved[name].float().cpu(), live[name].float().cpu())], [])
    check.details["adapter tensors"] = len(saved)
    del model, live
    torch.cuda.empty_cache()
    first = sorted(saved)[0]
    for label in ("missing", "extra"):
        changed = dict(saved)
        if label == "missing":
            del changed[first]
        else:
            changed[first.replace("layers.0.", "layers.99.")] = saved[first].clone()
        broken = folder.with_name(f"{folder.name}-{label}")
        shutil.copytree(folder, broken)
        save_file(changed, broken / "adapter_model.safetensors", metadata={"format": "pt"})
        check.expect(f"the {label} tensor changes the tensor names", set(changed) != set(saved))
        base_model = load_base_model(config, snapshot, max_seq_length=limit)
        try:
            load_adapter(base_model, broken)
            refused = False
        except AdapterError:
            refused = True
        check.expect(f"an adapter with a tensor that's {label} is refused", refused)
        del base_model
        torch.cuda.empty_cache()
    del lock


def matches(text, expected):
    """The spike's comparison: parse both sides when the output looks like JSON."""
    try:
        read = lambda value: json.loads(value) if value.startswith("{") else value
        return read(text) == read(expected)
    except json.JSONDecodeError:
        return False


def g11(check):
    """Generate from the published adapter, then from the same model with the adapter turned off."""
    lock = take_gpu()
    import torch
    from unsloth import FastLanguageModel  # Import this before transformers and peft.

    manifest, folder = published("g3")
    run, attempts = load(RUNS / "g3/run.json"), load(RUNS / "g3/attempts.json")
    config, recipe = manifest.resolved_config, manifest.resolved_config.recipe
    check.expect("the model is linked to its run and attempt",
                 (manifest.run_id, manifest.attempt_id), (run["run_id"], attempts[-1]["attempt_id"]))
    check.expect("the model is linked to the run's datasets", (
        config.train_dataset.model_dump(), config.validation_dataset.model_dump(),
    ), (run["request"]["sft"]["train_dataset"], run["request"]["sft"]["validation_dataset"]))
    check.expect("every copied file matches the manifest", {
        path.name: ArtifactRef.from_bytes(path.read_bytes()).sha256 for path in folder.iterdir()
    }, {file.path: file.artifact.sha256 for file in manifest.files})
    saved = json.loads((folder / "adapter_config.json").read_text())
    check.expect("the adapter records the pinned base model", (saved["base_model_name_or_path"], saved["revision"]),
                 (recipe.base_model.repo_id, recipe.base_model.revision))

    tokenizer = load_tokenizer(folder, recipe)
    held_out = [row for row in rows("validation") if row.messages[-1].role == "assistant" and not row.tools]
    prompts = []
    for row in held_out:
        # As in the spike, generate the reply to the last user message.
        last = max(index for index, message in enumerate(row.messages) if message.role == "user")
        prompts.append(render_chat(tokenizer, recipe, row.messages[:last + 1], row.tools, add_generation_prompt=True))
    encoded = [tokenizer(prompt, add_special_tokens=False, return_tensors="pt") for prompt in prompts]
    needed = max(item["input_ids"].shape[1] for item in encoded) + NEW_TOKENS
    model = load_base_model(config, find_base_snapshot(recipe), max_seq_length=max(config.settings.max_seq_length, needed))
    model = load_adapter(model, folder)
    FastLanguageModel.for_inference(model)
    check.expect("the model has room for every prompt and reply", model.max_seq_length >= needed)

    def generate(inputs):
        inputs = inputs.to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                                    pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results = []
    for row, prompt, inputs in zip(held_out, prompts, encoded, strict=True):
        expected, tuned = row.messages[-1].content, generate(inputs)
        with model.disable_adapter():
            without = generate(inputs)
        # Only hashes are saved, so the evidence has no row text or generated text.
        results.append({
            "row_id": row.row_id, "prompt_sha256": prompt_sha256(prompt),
            "with_adapter_matches": matches(tuned, expected), "without_adapter_matches": matches(without, expected),
            "with_adapter_sha256": sha256(tuned.encode()).hexdigest(),
            "without_adapter_sha256": sha256(without.encode()).hexdigest(),
        })
    save(EVIDENCE / "held-out.json", results)
    check.expect("all 12 held-out rows were generated", len(results), 12)
    check.expect("the adapter changes the output",
                 any(r["with_adapter_sha256"] != r["without_adapter_sha256"] for r in results))
    # These comparisons don't decide whether the check passes. Any difference must be explained.
    # They describe this fixture, not general model quality.
    before = load(MF003A / "reload.json")
    check.details["exact matches, now and in MF-003a"] = {
        "with the adapter": [sum(r["with_adapter_matches"] for r in results), before["tuned_exact_match"]],
        "without the adapter": [sum(r["without_adapter_matches"] for r in results), before["base_exact_match"]],
        "rows": [len(results), before["rows"]],
    }
    # MF-003a saved the output text of only its first four rows.
    found = {result["row_id"]: result for result in results}
    check.details["rows with exactly MF-003a's output, with and without the adapter"] = {
        old["row_id"]: [found[old["row_id"]][f"{name}_sha256"] == sha256(old[text].encode()).hexdigest()
                        for name, text in (("with_adapter", "tuned"), ("without_adapter", "base"))]
        for old in before["examples"]
    }
    del lock


if __name__ == "__main__":
    checks = {"g2": g2, "g10_models": g10_models, "g11": g11}
    if len(sys.argv) != 2 or sys.argv[1] not in checks or os.environ.get("HF_HUB_OFFLINE") != "1":
        sys.exit("Usage: HF_HUB_OFFLINE=1 PYTHON -P model_checks.py {g2,g10_models,g11}")
    current = Check(sys.argv[1])
    try:
        checks[sys.argv[1]](current)
    except Exception as problem:
        current.finish(f"{type(problem).__name__}: see the private log")
        raise
    sys.exit(not current.finish())
