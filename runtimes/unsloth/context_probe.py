"""CPU-only long-context probe for the Gemma 3 trial (#28).

This loads the pinned tokenizer from the scratch cache, builds deterministic synthetic rows near
the recipe's sequence ceiling, and writes the rows plus a measurement report. It never loads a
model, touches CUDA, or starts training. The trial harness runs it in the locked runtime's Python
with the GPU hidden.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma3_trial as trial  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True,
                        help="staged pinned model folder with the tokenizer files")
    parser.add_argument("--recipe", type=Path, required=True,
                        help="trial recipe JSON written by the harness")
    parser.add_argument("--shard", type=Path, required=True, help="new JSONL file for the generated rows")
    parser.add_argument("--report", type=Path, required=True, help="new JSON file for the token measurements")
    parser.add_argument("--max-seq-length", type=int, default=trial.CONTEXT_MAX_SEQ_LENGTH)
    parser.add_argument("--min-tokens", type=int, default=trial.CONTEXT_MIN_TOKENS)
    parser.add_argument("--rows", type=int, default=trial.CONTEXT_TRAIN_ROWS)
    parser.add_argument("--seed", type=int, default=trial.CONTEXT_SEED)
    args = parser.parse_args(argv)

    try:
        recipe = trial.ModelRecipe.model_validate_json(args.recipe.read_bytes())
    except (OSError, ValueError):
        print("context_probe: the trial recipe is missing or invalid.", file=sys.stderr)
        return 2
    try:
        from modelforge.unsloth_loading import load_tokenizer
        tokenizer = load_tokenizer(args.snapshot, recipe)
    except Exception:
        print("context_probe: the pinned tokenizer couldn't be loaded offline.", file=sys.stderr)
        return 2
    try:
        rows, report = trial.build_context_rows(
            tokenizer, recipe, max_seq_length=args.max_seq_length, min_tokens=args.min_tokens,
            row_count=args.rows, seed=args.seed,
        )
    except trial.TrialError as error:
        print(str(error), file=sys.stderr)
        return 1

    shard = ("\n".join(row.model_dump_json() for row in rows) + "\n").encode("utf-8")
    try:
        pins = {name: trial.sha256_file(args.snapshot / name) for name in trial.TOKENIZER_DIGESTS}
    except OSError:
        print("context_probe: a pinned tokenizer file is missing from the snapshot.", file=sys.stderr)
        return 2
    pins_match = all(pins[name] == expected for name, expected in trial.TOKENIZER_DIGESTS.items())
    report["dataset_sha256"] = trial.ArtifactRef.from_bytes(shard).sha256
    report["dataset_bytes"] = len(shard)
    report["tokenizer"] = {
        "repo_id": recipe.base_model.repo_id,
        "revision": recipe.tokenizer_revision,
        "chat_template_sha256": recipe.chat_template_sha256,
        "files": pins,
        "pins_match": pins_match,
    }
    if not pins_match:
        print("context_probe: the staged tokenizer files don't match their pins.", file=sys.stderr)
        return 1
    try:
        args.shard.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        trial.write_new(args.shard, shard)
        trial.write_json_new(args.report, report)
    except trial.TrialError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps({
        "passed": report["passed"],
        "row_count": report["row_count"],
        "min_input_tokens": report["min_input_tokens"],
        "max_input_tokens": report["max_input_tokens"],
        "min_supervised_tokens": report["min_supervised_tokens"],
        "max_supervised_tokens": report["max_supervised_tokens"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
