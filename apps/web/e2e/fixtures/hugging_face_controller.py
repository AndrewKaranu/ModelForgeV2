"""A real controller with deterministic Hugging Face HTTP responses for browser tests."""

import json
from urllib.parse import parse_qs, urlsplit

from modelforge import hugging_face_datasets
from modelforge.api import local_app


REVISION = "c" * 40
ID = "fixture/dolly"


def fixture_response(url, _hosts, _limit, _deadline):
    request = urlsplit(url)
    if request.path.startswith("/api/datasets/"):
        payload = {
            "id": ID, "sha": REVISION, "private": False, "gated": False,
            "siblings": [{"rfilename": "fixture/dolly.jsonl"},
                         *({"rfilename": f"fixture/extra-{index:03}.jsonl"} for index in range(199)),
                         {"rfilename": "fixture/z-original.jsonl"}],
        }
    elif request.path == "/rows":
        selection = parse_qs(request.query)
        assert selection["dataset"] == [ID]
        assert selection["config"] == ["fixture-config"]
        assert selection["split"] == ["test"]
        offset = int(selection["offset"][0])
        assert selection["length"] == ["2"]
        payload = {"partial": offset == 25, "rows": [
            {
                "row_idx": offset, "row": {"instruction": "Question", "context": "Context", "response": "Answer"},
                "truncated_cells": [],
            },
            {"row_idx": offset + 1, "row": {"instruction": "Missing answer", "response": ""}, "truncated_cells": []},
        ]}
    elif request.path == f"/datasets/{ID}/resolve/{REVISION}/fixture/z-original.jsonl":
        return b'{"instruction":"File question","response":"File answer"}\n', None
    else:
        raise AssertionError("Unexpected fixture request")
    return json.dumps(payload).encode(), REVISION


def app():
    def copy_fixture(url, hosts, limit, deadline, target):
        payload, revision = fixture_response(url, hosts, limit, deadline)
        assert len(payload) <= limit
        target.write(payload)
        return revision

    hugging_face_datasets._copy = copy_fixture
    return local_app()
