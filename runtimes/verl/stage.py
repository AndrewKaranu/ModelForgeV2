"""verl HybridFlow GRPO stage entrypoint (#14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from modelforge.verl_contracts import VerlGrpoRequest, compile_verl_spec


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: stage.py <verl_request.json> <out_spec.json>", file=sys.stderr)
        return 2
    req = VerlGrpoRequest.model_validate_json(Path(args[0]).read_bytes())
    compiled = compile_verl_spec(req)
    Path(args[1]).write_text(compiled.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
