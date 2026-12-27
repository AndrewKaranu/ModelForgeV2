"""Isolated NeMo Data Designer worker forcing NEMO_TELEMETRY_ENABLED=false before import (#8)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Mandatory privacy invariant: disable NeMo telemetry BEFORE importing data_designer!
os.environ["NEMO_TELEMETRY_ENABLED"] = "false"
os.environ["DO_NOT_TRACK"] = "1"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: runner.py <spec.json> <output.jsonl>", file=sys.stderr)
        return 2
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    out_path = Path(args[1])

    # Enforce SECURE template mode invariant
    if spec.get("template_mode", "SECURE") != "SECURE":
        print("Refusing non-SECURE template mode in Data Designer runtime.", file=sys.stderr)
        return 3

    import data_designer  # noqa: F401 - verifies isolated runtime import after telemetry disabled

    rows = spec.get("seed_rows") or []
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
