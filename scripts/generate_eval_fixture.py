"""Build the held-out MF-004a suite without rewriting the MF-003a fixtures."""

import argparse
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from modelforge.artifact_store import ArtifactStore
from modelforge.dataset_contracts import DatasetManifest
from modelforge.dataset_jsonl import ParsedDataset, validate_jsonl
from runtimes.unsloth.mf003a_spike import FIXTURES, build_split, make_messages

SEED = 404
CREATED_AT = "2026-12-01T00:00:00+00:00"
SOURCE_ID = "test-source"
SOURCE_FILE = "spike-test.messages.jsonl"


def build_fixture() -> dict[str, bytes]:
    used: set[int] = set()
    build_split("train", 3407, 96, used)
    build_split("validation", 7, 16, used)
    rng = random.Random(SEED)
    records = []
    kinds = ["single", "system", "multi"] * 4 + ["call", "tool"] * 10
    for kind in kinds:
        messages, tools = make_messages(rng, "tool" if kind == "call" else kind, used)
        if kind == "call":
            messages = messages[:2]
        records.append({"messages": messages, **({"tools": tools} if tools else {})})
    source = ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode()
    with TemporaryDirectory() as folder:
        store = ArtifactStore(Path(folder))
        source_ref = store.put(io.BytesIO(source))
        parsed = validate_jsonl(store, source_ref, SOURCE_ID, SOURCE_FILE, "messages_jsonl")
        if not isinstance(parsed, ParsedDataset) or parsed.shard is None or parsed.validation.rejected_rows:
            raise RuntimeError("The generated suite must contain only valid conversation rows")
        with store.open(parsed.shard.artifact) as file:
            shard = file.read()
    manifest = DatasetManifest.model_validate_json(json.dumps({
        "schema_version": 1,
        "dataset_id": "ds_mf004a_test",
        "version_id": "dsv_mf004a_test_1",
        "version_number": 1,
        "name": "MF-004a held-out order support",
        "created_at": CREATED_AT,
        "sources": [parsed.source.model_dump(mode="json")],
        "shards": [parsed.shard.model_dump(mode="json")],
        "validation": parsed.validation.model_dump(mode="json"),
    }))
    return {
        SOURCE_FILE: source,
        "spike-test.rows.jsonl": shard,
        "spike-test.manifest.json": (manifest.model_dump_json(indent=2) + "\n").encode(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify that the checked-in files match the generator.")
    args = parser.parse_args()
    for name, content in build_fixture().items():
        path = FIXTURES / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"{name} does not match the generator")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
