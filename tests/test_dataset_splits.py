import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from local_client import TestClient
from pydantic import ValidationError

from modelforge.api import create_app, local_app
from modelforge.dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from modelforge.dataset_import_api import DatasetImportService, PublishSplitRequest, SplitPublication, SplitSettings
from modelforge.dataset_splits import SPLITTER_VERSION, plan_split
from modelforge.training_contracts import DatasetVersionRef, _canonical_sha256
from modelforge.turn_identity import supervised_turn_identities


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "contracts/fixtures/dataset-import.json").read_bytes())
DATASETS = "/api/datasets"
NOW = datetime(2026, 12, 7, 9, tzinfo=UTC)
PARENT = DatasetVersionRef(
    dataset_id="synthetic", version_id="synthetic-v1", manifest=ArtifactRef(sha256="a" * 64, size_bytes=10),
)
TOOL = {"type": "function", "function": {
    "name": "lookup_order", "description": "Find a synthetic order.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
}}


def source_line(index, kind, *, topic=None):
    """One synthetic Messages JSONL conversation. Equal topics produce identical conversations."""
    topic = index if topic is None else topic
    user = {"role": "user", "content": f"Synthetic question {topic}?"}
    call = {"id": f"call_{topic}", "type": "function", "function": {
        "name": "lookup_order", "arguments": json.dumps({"order_id": f"SYN-{topic}"}),
    }}
    if kind == "text":
        return {"messages": [user, {"role": "assistant", "content": f"Synthetic answer {topic}."}]}
    if kind == "json":
        return {"messages": [user, {"role": "assistant", "content": json.dumps({"order": f"SYN-{topic}"})}]}
    if kind == "tool_call":
        return {"tools": [TOOL], "messages": [user, {"role": "assistant", "content": None, "tool_calls": [call]}]}
    # A final tool result has no assistant turn to score.
    return {"tools": [TOOL], "messages": [
        user, {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "{\"status\": \"shipped\"}"},
    ]}


def canonical_row(index, kind, *, topic=None):
    data = source_line(index, kind, topic=topic)
    messages = []
    for message in data["messages"]:
        if message.get("tool_calls"):
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": c["id"], "name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
                for c in message["tool_calls"]
            ]}
        messages.append(message)
    tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
              "parameters": t["function"]["parameters"]} for t in data.get("tools", ())]
    return ConversationRow.model_validate_json(json.dumps({
        "row_id": f"row-{index}", "source": {"source_id": "source-1", "line_number": index + 1},
        "messages": messages, "tools": tools,
    }))


def mixed_kinds(count, unscored=0):
    kinds = ("text", "json", "tool_call")
    return [kinds[index % 3] for index in range(count - unscored)] + ["unscored"] * unscored


def kinds_by_topic(topics):
    """Rows with the same topic are then exact copies."""
    return [("text", "json", "tool_call")[topic % 3] for topic in topics]


def rows_of(kinds, topics=None):
    return [canonical_row(i, kind, topic=None if topics is None else topics[i]) for i, kind in enumerate(kinds)]


def settings(seed=7, balance=False):
    return SplitSettings(seed=seed, balance_test_kinds=balance)


def counts(plan):
    return {split.role: split.rows for split in plan.preview.splits}


class SplitPlanTests(TestCase):
    def test_seeded_plan_is_reproducible_80_10_10_and_independent_of_row_order(self):
        rows = rows_of(mixed_kinds(100, unscored=10))
        plan = plan_split(PARENT, rows, settings())
        self.assertEqual(counts(plan), {"train": 80, "validation": 10, "test": 10})
        self.assertEqual([split.target_rows for split in plan.preview.splits], [80, 10, 10])
        self.assertEqual(plan.preview.failures, ())
        self.assertIsNotNone(plan.preview.plan_sha256)
        self.assertEqual(plan_split(PARENT, rows, settings()), plan)

        by_id = dict(zip((row.row_id for row in rows), plan.roles))
        reordered = plan_split(PARENT, rows[::-1], settings())
        self.assertEqual(dict(zip((row.row_id for row in rows[::-1]), reordered.roles)), by_id)

        other = plan_split(PARENT, rows, settings(seed=8))
        self.assertNotEqual(other.roles, plan.roles)
        self.assertNotEqual(other.preview.plan_sha256, plan.preview.plan_sha256)
        moved = plan_split(PARENT.model_copy(update={"version_id": "synthetic-v2"}), rows, settings())
        self.assertNotEqual(moved.preview.plan_sha256, plan.preview.plan_sha256)

    def test_repeated_conversations_stay_in_train_so_held_out_rows_are_distinct(self):
        # Five conversations appear four times each, with different row IDs and source lines.
        topics = [index % 5 if index < 20 else index for index in range(100)]
        rows = rows_of(kinds_by_topic(topics), topics)
        for seed in range(40):
            with self.subTest(seed=seed):
                plan = plan_split(PARENT, rows, settings(seed=seed, balance=seed % 2 == 1))
                self.assertEqual((plan.preview.duplicates.groups, plan.preview.duplicates.rows), (5, 20))
                self.assertEqual(plan.preview.failures, ())
                self.assertEqual(len(plan.roles), len(rows))
                self.assertEqual(counts(plan), {"train": 80, "validation": 10, "test": 10})
                self.assertEqual({role for topic, role in zip(topics, plan.roles) if topic < 5}, {"train"})
                for held_out in ("validation", "test"):
                    held = [topic for topic, role in zip(topics, plan.roles) if role == held_out]
                    self.assertEqual(len(held), len(set(held)))
                by_id = dict(zip((row.row_id for row in rows), plan.roles))
                reordered = plan_split(PARENT, rows[::-1], settings(seed=seed, balance=seed % 2 == 1))
                self.assertEqual(dict(zip((row.row_id for row in rows[::-1]), reordered.roles)), by_id)
    def test_held_out_splits_need_ten_distinct_conversations_not_ten_copies(self):
        # 18 conversations appear once; the other 82 rows are 41 conversations that each appear twice.
        topics = list(range(18)) + [100 + index // 2 for index in range(82)]
        # Balancing fills test first, so only validation falls short.
        for balance, short in ((False, ["validation", "test"]), (True, ["validation"])):
            with self.subTest(balance=balance):
                plan = plan_split(PARENT, rows_of(kinds_by_topic(topics), topics), settings(balance=balance))
                preview = plan.preview
                self.assertIsNone(preview.plan_sha256)
                self.assertEqual(preview.held_out_eligible_rows, 18)
                self.assertEqual([(f.code, f.role) for f in preview.failures],
                                 [("too_few_scoreable_rows", role) for role in short])
                self.assertEqual(sum(counts(plan).values()), 100)
                for failure in preview.failures:
                    self.assertIn("distinct conversations", failure.message)
                    self.assertIn("18 of 100 rows", failure.message)
                    self.assertIn("Repeated conversations stay in train", failure.message)

        enough = list(range(20)) + [100 + index // 2 for index in range(80)]
        plan = plan_split(PARENT, rows_of(kinds_by_topic(enough), enough), settings())
        self.assertEqual(plan.preview.failures, ())
        self.assertEqual(counts(plan), {"train": 80, "validation": 10, "test": 10})
        self.assertEqual({role for topic, role in zip(enough, plan.roles) if topic >= 100}, {"train"})

    def test_shared_prefix_groups_never_cross_splits_including_non_scoreable_fragments(self):
        short = canonical_row(101, "tool_call", topic="linked")
        longer = canonical_row(102, "unscored", topic="linked")
        answered = longer.model_copy(update={"row_id": "answered", "messages": (
            *longer.messages, canonical_row(104, "text", topic="confirmed").messages[-1],
        )})
        extra = canonical_row(105, "text", topic="extra")
        extended = answered.model_copy(update={"row_id": "extended", "messages": (*answered.messages, *extra.messages)})
        independent = rows_of(mixed_kinds(100))
        related = [short, longer, answered, extended]
        rows = [short, *independent[:45], longer, answered, *independent[45:], extended]
        related_ids = {row.row_id for row in related}
        self.assertTrue(set(supervised_turn_identities(short)) & set(supervised_turn_identities(extended)))
        for seed in range(20):
            opts = settings(seed=seed, balance=seed % 2 == 0)
            plan = plan_split(PARENT, rows, opts)
            self.assertFalse(plan.preview.failures)
            self.assertEqual((plan.preview.shared_turns.groups, plan.preview.shared_turns.rows), (1, 4))
            # A linked cohort also contains an unscoreable fragment; subtracting both
            # totals would double count its removal. Eligible count is the actual pool.
            self.assertEqual((plan.preview.scoreable_rows, plan.preview.held_out_eligible_rows), (103, 100))
            self.assertEqual((plan.preview.duplicates.groups, plan.preview.duplicates.rows), (0, 0))
            role_by_id = {row.row_id: role for row, role in zip(rows, plan.roles, strict=True)}
            self.assertEqual({role_by_id[row] for row in related_ids}, {"train"})
            reversed_plan = plan_split(PARENT, rows[::-1], opts)
            self.assertEqual(role_by_id, {
                row.row_id: role for row, role in zip(rows[::-1], reversed_plan.roles, strict=True)
            })
            split_by_turn = {}
            for row, role in zip(rows, plan.roles, strict=True):
                for ident in supervised_turn_identities(row):
                    self.assertEqual(split_by_turn.setdefault(ident, role), role)

    def test_only_scoreable_rows_are_held_out(self):
        rows = rows_of(mixed_kinds(120, unscored=70))
        plan = plan_split(PARENT, rows, settings())
        self.assertEqual(plan.preview.not_scoreable_rows, 70)
        self.assertEqual(plan.preview.scoreable_rows, 50)
        self.assertEqual(plan.preview.held_out_eligible_rows, 50)
        for row, role in zip(rows, plan.roles):
            if role != "train":
                self.assertEqual(len(row.messages), 2, row.row_id)
        train = next(split for split in plan.preview.splits if split.role == "train")
        self.assertEqual({k.kind: k.rows for k in train.kinds}["not_scoreable"], 70)

    def test_unsplittable_versions_explain_why_and_have_no_plan(self):
        cases = (
            ("too_few_rows", rows_of(mixed_kinds(60)), False, [None]),
            ("too_few_scoreable_rows", rows_of(mixed_kinds(100, unscored=85)), False, ["validation", "test"]),
            ("already_split", rows_of(mixed_kinds(100)), True, [None]),
        )
        for code, rows, derived, roles in cases:
            with self.subTest(code=code):
                preview = plan_split(PARENT, rows, settings(), derived=derived).preview
                self.assertIsNone(preview.plan_sha256)
                self.assertEqual([(f.code, f.role) for f in preview.failures], [(code, role) for role in roles])
                self.assertTrue(all(f.message.strip() for f in preview.failures))
        preview = plan_split(PARENT, rows_of(mixed_kinds(60)), settings()).preview
        self.assertIn("95", preview.failures[0].message)

    def test_balancing_spreads_test_kinds_without_leaking_into_validation(self):
        kinds = ["text"] * 76 + ["json"] * 12 + ["tool_call"] * 12
        rows = rows_of(kinds)
        balanced = plan_split(PARENT, rows, settings(balance=True))
        self.assertEqual(counts(balanced), {"train": 80, "validation": 10, "test": 10})
        test_kinds = Counter(kind for kind, role in zip(kinds, balanced.roles) if role == "test")
        self.assertLessEqual(max(test_kinds.values()) - min(test_kinds.values()), 1, test_kinds)
        self.assertEqual(set(test_kinds), {"text", "json", "tool_call"})
        test = next(split for split in balanced.preview.splits if split.role == "test")
        self.assertEqual({k.kind: k.rows for k in test.kinds if k.rows}, dict(test_kinds))
        unbalanced = plan_split(PARENT, rows, settings(balance=False))
        self.assertNotEqual(unbalanced.preview.plan_sha256, balanced.preview.plan_sha256)


class ManifestCompatibilityTests(TestCase):
    def test_existing_manifest_bytes_and_hash_are_unchanged(self):
        manifest = DatasetManifest.model_validate_json(json.dumps(FIXTURE["publishedVersion"]))
        payload = manifest.model_dump_json().encode("utf-8")
        self.assertEqual(ArtifactRef.from_bytes(payload).model_dump(), FIXTURE["publishedVersionRef"]["manifest"])
        self.assertNotIn(b"derivation", payload)
        self.assertEqual(json.loads(payload), FIXTURE["publishedVersion"])

    def test_schema_1_manifests_reserialize_to_their_golden_bytes(self):
        # The golden lines were written by the schema-1-only contract, before splits existed.
        golden = (ROOT / "contracts/fixtures/dataset-manifest-v1.golden.jsonl").read_bytes().splitlines()
        self.assertEqual(len(golden), 2)
        self.assertIn(b'"rejection_report":null}', golden[1])
        for payload in golden:
            with self.subTest(version=json.loads(payload)["version_id"]):
                self.assertEqual(DatasetManifest.model_validate_json(payload).model_dump_json().encode("utf-8"), payload)
        self.assertEqual(ArtifactRef.from_bytes(golden[0]).model_dump(), FIXTURE["publishedVersionRef"]["manifest"])
        # Older Pydantic stores unknown Field arguments as schema extras and would serialize "derivation": null.
        self.assertIsNotNone(DatasetManifest.model_fields["derivation"].exclude_if)

    def test_derivation_is_required_exactly_for_schema_version_2(self):
        data = FIXTURE["publishedVersion"]
        with self.assertRaises(ValidationError):
            DatasetManifest.model_validate({**data, "schema_version": 2})
        with self.assertRaises(ValidationError):
            DatasetManifest.model_validate({**data, "derivation": {"kind": "split"}})


class SplitApiContractTests(TestCase):
    def test_publish_requires_a_key_and_forwards_the_previewed_plan(self):
        service = AsyncMock(spec=DatasetImportService)
        client = self.enterContext(TestClient(create_app(dataset_imports=service)))
        route = f"{DATASETS}/returns/versions/returns-v1/splits"
        body = {"seed": 3, "balance_test_kinds": True, "plan_sha256": "b" * 64}
        response = client.post(route, json=body)
        self.assertEqual((response.status_code, response.json()["code"]), (422, "invalid_request"))
        service.publish_split.assert_not_awaited()
        for bad in ({**body, "seed": -1}, {**body, "seed": "3"}, {**body, "plan_sha256": "x"}):
            response = client.post(route, json=bad, headers={"Idempotency-Key": "k"})
            self.assertEqual(response.status_code, 422, bad)
        ref = FIXTURE["publishedVersionRef"]
        service.publish_split.return_value = SplitPublication.model_validate_json(json.dumps(
            {"plan_sha256": body["plan_sha256"], "train": ref, "validation": ref, "test": ref},
        ))
        response = client.post(route, json=body, headers={"Idempotency-Key": "k"})
        self.assertEqual(response.status_code, 201, response.text)
        service.publish_split.assert_awaited_once_with("returns", "returns-v1", PublishSplitRequest(**body), "k")

        paths = client.get("/openapi.json").json()["paths"]
        template = "/api/datasets/{dataset_id}/versions/{version_id}/splits"
        self.assertEqual(paths[template]["post"]["operationId"], "publishDatasetSplits")
        self.assertEqual(paths[f"{template}/preview"]["post"]["operationId"], "previewDatasetSplits")
        self.assertEqual(paths[f"{template}/saved/{{plan_sha256}}"]["get"]["operationId"], "recoverDatasetSplits")

    def test_recovery_requires_exact_digest_and_key_and_dispatches_only_to_lookup(self):
        service = AsyncMock(spec=DatasetImportService)
        client = self.enterContext(TestClient(create_app(dataset_imports=service)))
        route = f"{DATASETS}/returns/versions/returns-v1/splits/saved"
        headers = {"Idempotency-Key": "old-attempt"}
        digest = "b" * 64
        ref = FIXTURE["publishedVersionRef"]
        body = {"plan_sha256": digest, "train": ref, "validation": ref, "test": ref}
        service.recover_split.return_value = SplitPublication.model_validate_json(json.dumps(body))
        self.assertEqual(client.get(f"{route}/{digest}").status_code, 422)
        self.assertEqual(client.get(f"{route}/not-a-digest", headers=headers).status_code, 422)
        service.recover_split.assert_not_awaited()
        recovered = client.get(f"{route}/{digest}", headers=headers)
        self.assertEqual((recovered.status_code, recovered.json()), (200, body))
        self.assertEqual(recovered.headers["Cache-Control"], "no-store")
        service.recover_split.assert_awaited_once_with("returns", "returns-v1", digest, "old-attempt")
        service.publish_split.assert_not_awaited()
        service.preview_split.assert_not_awaited()


class SplitPublicationTests(TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": self.directory, "MODELFORGE_WEB_DIST": ""}))
        app = local_app()
        app.state.dataset_imports.clock = lambda: NOW
        self.service = app.state.dataset_imports
        self.store = self.service.store
        self.clients = self.enterContext(ExitStack())
        self.client = self.clients.enter_context(TestClient(app))

    def import_version(self, lines):
        payload = "".join(json.dumps(line) + "\n" for line in lines).encode("utf-8")
        started = self.client.post(f"{DATASETS}/imports", files={"file": ("synthetic.jsonl", payload)}).json()
        route = f"{DATASETS}/imports/{started['import_id']}"
        deadline = time.monotonic() + 5
        while self.client.get(route).json()["state"] == "validating":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        response = self.client.post(f"{route}/publish", json={"name": "Synthetic"}, headers={"Idempotency-Key": route})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def version_route(self, manifest):
        return f"{DATASETS}/{manifest['dataset_id']}/versions/{manifest['version_id']}"

    def preview(self, manifest, seed=7, balance=False):
        response = self.client.post(
            f"{self.version_route(manifest)}/splits/preview", json={"seed": seed, "balance_test_kinds": balance},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def publish(self, manifest, preview, key="split-1", **changes):
        body = {"seed": preview["seed"], "balance_test_kinds": preview["balance_test_kinds"],
                "plan_sha256": preview["plan_sha256"], **changes}
        return self.client.post(f"{self.version_route(manifest)}/splits", json=body, headers={"Idempotency-Key": key})

    def stored_manifest(self, ids):
        ref = self.store.get_version_ref(ids["dataset_id"], ids["version_id"])
        with self.store.artifacts.open(ref) as stream:
            return ref, stream.read()

    def version_rows(self, ids):
        rows, offset = [], 0
        while offset is not None:
            page = self.client.get(f"{self.version_route(ids)}/rows", params={"offset": offset, "limit": 100}).json()
            rows += page["rows"]
            offset = page["next_offset"]
        return rows

    def version_count(self):
        with self.store.connection() as db:
            return db.execute("SELECT count(*) FROM dataset_versions").fetchone()[0]

    def test_publish_matches_preview_and_pins_the_unchanged_parent(self):
        kinds = mixed_kinds(110, unscored=12)
        parent = self.import_version([source_line(i, kind) for i, kind in enumerate(kinds)])
        parent_ref, parent_bytes = self.stored_manifest(parent)
        preview = self.preview(parent, balance=True)
        self.assertEqual(preview["parent"], {**{k: parent[k] for k in ("dataset_id", "version_id")},
                                             "manifest": parent_ref.model_dump()})
        self.assertEqual(self.preview(parent, balance=True), preview)

        response = self.publish(parent, preview)
        self.assertEqual(response.status_code, 201, response.text)
        published = response.json()
        self.assertEqual(published["plan_sha256"], preview["plan_sha256"])

        self.assertEqual(self.stored_manifest(parent), (parent_ref, parent_bytes))
        self.assertEqual(self.client.get(f"{self.version_route(parent)}/ref").json()["manifest"], parent_ref.model_dump())
        self.assertEqual(self.client.get(self.version_route(parent)).json(), parent)

        parent_rows = self.version_rows(parent)
        expected = plan_split(
            DatasetVersionRef.model_validate_json(json.dumps(preview["parent"])),
            [ConversationRow.model_validate_json(json.dumps(row)) for row in parent_rows],
            SplitSettings(seed=7, balance_test_kinds=True),
        )
        members = [{"role": role, **{k: published[role][k] for k in ("dataset_id", "version_id")}}
                   for role in ("train", "validation", "test")]
        for split in preview["splits"]:
            role = split["role"]
            with self.subTest(role=role):
                ref = published[role]
                stored_ref, payload = self.stored_manifest(ref)
                self.assertEqual(ref["manifest"], stored_ref.model_dump())
                manifest = json.loads(payload)
                self.assertEqual(manifest["schema_version"], 2)
                self.assertEqual((manifest["version_number"], manifest["parent_version_id"]), (1, None))
                self.assertEqual(manifest["sources"], parent["sources"])
                self.assertEqual(manifest["validation"], {"total_rows": split["rows"], "accepted_rows": split["rows"], "rejected_rows": 0})
                self.assertEqual(manifest["derivation"], {
                    "kind": "split", "splitter_version": SPLITTER_VERSION, "parent": preview["parent"], "role": role,
                    "seed": 7, "balance_test_kinds": True, "plan_sha256": preview["plan_sha256"], "members": members,
                })
                rows = self.version_rows(ref)
                want = [row for row, r in zip(parent_rows, expected.roles) if r == role]
                self.assertEqual(rows, want)
        self.assertEqual(len(self.client.get(DATASETS).json()["datasets"]), 4)
        split_version = self.client.get(self.version_route(published["test"])).json()
        self.assertEqual(self.client.post(f"{self.version_route(split_version)}/splits/preview",
                                          json={"seed": 7}).json()["failures"][0]["code"], "already_split")

    def test_legacy_v1_saved_splits_open_and_replay_without_replanning(self):
        parent = self.import_version([source_line(i, "text") for i in range(100)])
        ref = self.service._version_ref(parent["dataset_id"], parent["version_id"])
        manifest, plan = self.service._plan_split(ref, settings())
        # With no shared turns, both planners choose the same rows. Recreate a v1 plan
        # fingerprint and publish the original derivation metadata, not a v2 record.
        v1_digest = _canonical_sha256({
            "splitter_version": 1, "parent": ref.model_dump(mode="json"),
            "seed": 7, "balance_test_kinds": False,
            "rows": [[row["row_id"], role] for row, role in zip(self.version_rows(parent), plan.roles, strict=True)],
        })
        self.assertNotEqual(v1_digest, plan.preview.plan_sha256)
        legacy = {"seed": 7, "balance_test_kinds": False, "plan_sha256": v1_digest}
        with (patch("modelforge.local_dataset_import.SPLITTER_VERSION", 1),
              patch.object(self.service, "_plan_split", return_value=(
                  manifest, replace(plan, preview=plan.preview.model_copy(update={"plan_sha256": v1_digest})),
              ))):
            saved = self.publish(parent, legacy, key="old-v1")
        self.assertEqual(saved.status_code, 201, saved.text)
        self.clients.close()
        with TestClient(local_app()) as restarted:
            for role in ("train", "validation", "test"):
                version = restarted.get(self.version_route(saved.json()[role]))
                self.assertEqual(version.status_code, 200, version.text)
                self.assertEqual(version.json()["derivation"]["splitter_version"], 1)
            route = f"{self.version_route(parent)}/splits"
            lookup = f"{route}/saved/{v1_digest}"
            header = {"Idempotency-Key": "old-v1"}
            read_service = restarted.app.state.dataset_imports
            with (patch.object(read_service, "_plan_split", side_effect=AssertionError("read only")),
                  patch.object(read_service.store, "publish_all", side_effect=AssertionError("read only"))):
                recovered = restarted.get(lookup, headers=header)
                self.assertEqual((recovered.status_code, recovered.json()), (200, saved.json()))
                mismatch = restarted.get(f"{route}/saved/{plan.preview.plan_sha256}", headers=header)
                self.assertEqual((mismatch.status_code, mismatch.json()["code"]), (409, "idempotency_conflict"))
                missing = restarted.get(lookup, headers={"Idempotency-Key": "unsaved-v1"})
                self.assertEqual((missing.status_code, missing.json()["code"]), (404, "split_publication_not_found"))
                self.assertEqual(missing.headers["Cache-Control"], "no-store")
            replay = restarted.post(route, json=legacy, headers=header)
            self.assertEqual((replay.status_code, replay.json()), (201, saved.json()))
            stale = restarted.post(route, json=legacy, headers={"Idempotency-Key": "unsaved-v1"})
            self.assertEqual((stale.status_code, stale.json()["code"]), (409, "split_plan_changed"))
        self.assertEqual(self.version_count(), 4)

    def test_publish_is_idempotent_and_refuses_changed_or_unsplittable_inputs(self):
        parent = self.import_version([source_line(i, kind) for i, kind in enumerate(mixed_kinds(100))])
        preview = self.preview(parent)
        first = self.publish(parent, preview)
        self.assertEqual(first.status_code, 201, first.text)
        replay = self.publish(parent, preview)
        self.assertEqual((replay.status_code, replay.json()), (201, first.json()))
        self.assertEqual(self.version_count(), 4)

        other = self.preview(parent, seed=8)
        conflict = self.publish(parent, other)
        self.assertEqual((conflict.status_code, conflict.json()["code"]), (409, "idempotency_conflict"))
        stale = self.publish(parent, preview, key="split-2", seed=8)
        self.assertEqual((stale.status_code, stale.json()["code"]), (409, "split_plan_changed"))
        missing = self.client.post(f"{DATASETS}/nope/versions/nope/splits/preview", json={"seed": 1})
        self.assertEqual((missing.status_code, missing.json()["code"]), (404, "dataset_version_not_found"))
        self.assertEqual(self.version_count(), 4)

        small = self.import_version([source_line(i, "text") for i in range(200, 250)])
        refused = self.publish(small, {**self.preview(small), "plan_sha256": "c" * 64}, key="split-3")
        self.assertEqual((refused.status_code, refused.json()["code"]), (422, "split_not_possible"))
        self.assertEqual(self.version_count(), 5)

    def test_a_failed_third_version_publishes_nothing_and_the_same_key_retries(self):
        parent = self.import_version([source_line(i, kind) for i, kind in enumerate(mixed_kinds(100))])
        preview = self.preview(parent)
        with self.store.connection() as db, db:
            db.execute("""
                CREATE TRIGGER fail_third_split BEFORE INSERT ON dataset_versions
                WHEN (SELECT count(*) FROM dataset_versions) = 3
                BEGIN SELECT RAISE(FAIL, 'private storage diagnostic'); END
            """)
        failed = self.publish(parent, preview)
        self.assertEqual((failed.status_code, failed.json()["code"]), (503, "save_failed"))
        self.assertNotIn("private storage diagnostic", failed.text)
        self.assertEqual(self.version_count(), 1)
        self.assertEqual(len(self.client.get(DATASETS).json()["datasets"]), 1)

        with self.store.connection() as db, db:
            db.execute("DROP TRIGGER fail_third_split")
        retried = self.publish(parent, preview)
        self.assertEqual(retried.status_code, 201, retried.text)
        self.assertEqual(self.version_count(), 4)

    def test_concurrent_publishes_with_one_key_commit_once(self):
        parent = self.import_version([source_line(i, kind) for i, kind in enumerate(mixed_kinds(100))])
        preview = self.preview(parent)
        existing = self.store.publish_all
        barrier = threading.Barrier(2)

        def contend(manifests):
            barrier.wait(timeout=5)
            return existing(manifests)

        with patch.object(self.store, "publish_all", side_effect=contend), ThreadPoolExecutor(2) as executor:
            first, second = [f.result(timeout=10) for f in [executor.submit(self.publish, parent, preview) for _ in range(2)]]
        self.assertEqual((first.status_code, second.status_code), (201, 201), (first.text, second.text))
        self.assertEqual(first.json(), second.json())
        self.assertEqual(self.version_count(), 4)
