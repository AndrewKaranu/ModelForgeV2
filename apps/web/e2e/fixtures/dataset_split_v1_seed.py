"""Seed a committed splitter-v1 receipt in a disposable browser fixture's data folder."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from sys import argv
from unittest.mock import patch

from modelforge.dataset_contracts import ConversationRow
from modelforge.dataset_import_api import PublishSplitRequest, SplitSettings
from modelforge.dataset_store import DatasetStore
from modelforge.local_dataset_import import LocalDatasetImportService
from modelforge.training_contracts import _canonical_sha256


def main() -> None:
    root, dataset_id, version_id, key, seed = argv[1:]
    service = LocalDatasetImportService(DatasetStore(Path(root)))
    ref = service._version_ref(dataset_id, version_id)
    settings = SplitSettings(seed=int(seed), balance_test_kinds=True)
    manifest, plan = service._plan_split(ref, settings)
    assert not plan.preview.failures and plan.preview.held_out_eligible_rows == plan.preview.total_rows
    # This fixture has no linked or duplicate rows. V1 and V2 therefore assign
    # the same roles but sign different splitter versions in the plan digest.
    with closing(service._shard_lines(manifest)) as lines:
        digest = _canonical_sha256({
            "splitter_version": 1, "parent": ref.model_dump(mode="json"),
            **settings.model_dump(),
            "rows": [[ConversationRow.model_validate_json(line).row_id, role]
                     for line, role in zip(lines, plan.roles, strict=True)],
        })
    assert digest != plan.preview.plan_sha256
    v1_plan = replace(plan, preview=plan.preview.model_copy(update={"plan_sha256": digest}))
    request = PublishSplitRequest(**settings.model_dump(), plan_sha256=digest)
    with (patch("modelforge.local_dataset_import.SPLITTER_VERSION", 1),
          patch.object(service, "_plan_split", return_value=(manifest, v1_plan))):
        saved = service._publish_split(dataset_id, version_id, request, key)
    print(saved.model_dump_json())


if __name__ == "__main__":
    main()
