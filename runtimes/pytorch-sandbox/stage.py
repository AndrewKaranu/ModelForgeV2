"""Entrypoint wrapper for executing a user/agent script inside the PyTorch Sandbox."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: stage.py <script.py>", file=sys.stderr)
        return 2
    script = Path(args[0]).resolve()
    if not script.is_file():
        print(f"Script not found: {script}", file=sys.stderr)
        return 2
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
