"""Export the import router's OpenAPI schema without a running dataset service."""

import json
from pathlib import Path

from fastapi import FastAPI

from modelforge.dataset_import_api import dataset_import_router


def main() -> None:
    app = FastAPI(title="ModelForge Dataset Import API", version="1.0.0")
    app.include_router(dataset_import_router)
    path = Path(__file__).resolve().parents[1] / "contracts" / "dataset-import.openapi.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
