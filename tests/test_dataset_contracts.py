import json
from pathlib import Path
from unittest import TestCase

from pydantic import ValidationError

from modelforge.dataset_contracts import (
    ArtifactRef,
    ConversationRow,
    DatasetManifest,
    DatasetShard,
    DatasetSource,
    RejectedRow,
    ToolCall,
    ValidationSummary,
)


FIXTURES = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "fixtures"


def conversation_input(row, source_id, line_number):
    """Express a fixture row in the canonical shape, without an import service."""
    messages = []
    for original_message in row["messages"]:
        message = original_message.copy()
        if "tool_calls" in message:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": json.loads(call["function"]["arguments"]),
                }
                for call in message["tool_calls"]
            ]
        messages.append(message)
    return {
        "row_id": f"{source_id}-{line_number}",
        "source": {"source_id": source_id, "line_number": line_number},
        "messages": messages,
        "tools": [tool["function"] for tool in row.get("tools", [])],
    }


class ConversationContractTests(TestCase):
    def setUp(self):
        self.chat_lines = (FIXTURES / "mf-001b-mixed-conversations.jsonl").read_text().splitlines()

    def test_messages_and_tools_round_trip_with_source_lines(self):
        rows = []
        for line_number, raw_text in enumerate(self.chat_lines[:2], start=1):
            payload = conversation_input(json.loads(raw_text), "chat-file", line_number)
            row = ConversationRow.model_validate_json(json.dumps(payload))
            restored = ConversationRow.model_validate_json(row.model_dump_json())
            self.assertEqual(restored, row)
            self.assertEqual(restored.row_id, f"chat-file-{line_number}")
            self.assertEqual(restored.source.source_id, "chat-file")
            self.assertEqual(restored.source.line_number, line_number)
            rows.append(restored)

        self.assertEqual([m.role for m in rows[0].messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(rows[0].messages[2].content, "Can I return it in store?")
        tool_row = rows[1]
        self.assertEqual([m.role for m in tool_row.messages], ["user", "assistant", "tool", "assistant"])
        call = tool_row.messages[1].tool_calls[0]
        result = tool_row.messages[2]
        self.assertEqual(call.id, "call_order_1")
        self.assertEqual(call.name, tool_row.tools[0].name)
        self.assertEqual(call.arguments, {"order_id": "MF-1001"})
        self.assertEqual(tool_row.tools[0].parameters["required"], ["order_id"])
        self.assertEqual(result.tool_call_id, call.id)
        self.assertEqual(json.loads(result.content), {"status": "shipped"})

    def test_bad_rows_round_trip_as_rejections_with_original_source_text(self):
        codes = ("missing_assistant_response", "unmatched_tool_result", "invalid_json")
        for line_number, expected_code in enumerate(codes, start=3):
            with self.subTest(line=line_number):
                raw_text = self.chat_lines[line_number - 1]
                if line_number == 5:
                    with self.assertRaises(json.JSONDecodeError):
                        json.loads(raw_text)
                    issue = {"code": "invalid_json", "message": "Record is not valid JSON"}
                else:
                    payload = conversation_input(json.loads(raw_text), "chat-file", line_number)
                    with self.assertRaises(ValidationError) as raised:
                        ConversationRow.model_validate_json(json.dumps(payload))
                    error = raised.exception.errors()[0]
                    issue = {"code": error["type"], "message": error["msg"], "field_path": error["loc"]}
                self.assertEqual(issue["code"], expected_code)
                rejected = RejectedRow.model_validate_json(json.dumps({
                    "source": {"source_id": "chat-file", "line_number": line_number},
                    "issues": [issue],
                    "raw_text": raw_text,
                }))
                restored = RejectedRow.model_validate_json(rejected.model_dump_json())
                self.assertEqual(restored, rejected)
                self.assertEqual(restored.source.line_number, line_number)
                self.assertEqual(restored.raw_text, raw_text)

    def test_tool_result_cannot_precede_or_resolve_the_same_call_twice(self):
        payload = conversation_input(json.loads(self.chat_lines[1]), "chat-file", 2)
        user, assistant, result, final_reply = payload["messages"]
        for messages, result_index in (
            ([user, result, assistant, final_reply], 1),
            ([user, assistant, result, result, final_reply], 3),
        ):
            with self.subTest(messages=messages), self.assertRaises(ValidationError) as raised:
                ConversationRow.model_validate_json(json.dumps({**payload, "messages": messages}))
            issue = raised.exception.errors()[0]
            self.assertEqual(issue["type"], "unmatched_tool_result")
            self.assertEqual(issue["loc"], ("messages", result_index, "tool_call_id"))

    def test_tool_arguments_reject_nonfinite_values_before_serialization(self):
        with self.assertRaises(ValidationError):
            ToolCall.model_validate_json('{"id":"call","name":"lookup","arguments":{"items":[NaN]}}')
        with self.assertRaises(ValidationError):
            ToolCall(id="call", name="lookup", arguments={"value": float("inf")})


class DatasetManifestTests(TestCase):
    def setUp(self):
        source_path = FIXTURES / "mf-001b-legacy-alpaca.jsonl"
        self.original = source_path.read_bytes()
        self.source = DatasetSource(
            source_id="legacy-file",
            filename=source_path.name,
            format="alpaca_jsonl",
            artifact=ArtifactRef.from_bytes(self.original),
        )
        rows = []
        for line_number, line in enumerate(self.original.decode().splitlines()[:2], start=1):
            original_row = json.loads(line)
            context = original_row.get("input")
            user = original_row["instruction"] + (f"\n\n{context}" if context else "")
            row = ConversationRow.model_validate_json(json.dumps({
                "row_id": f"legacy-{line_number}",
                "source": {"source_id": self.source.source_id, "line_number": line_number},
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": original_row["output"]},
                ],
            }))
            rows.append(row)

        self.rows = tuple(rows)
        self.shard = ("\n".join(row.model_dump_json() for row in rows) + "\n").encode()
        line = self.original.decode().splitlines()[2]
        rejection = RejectedRow.model_validate_json(json.dumps({
            "source": {"source_id": self.source.source_id, "line_number": 3},
            "issues": [{"code": "missing_assistant_response", "message": "Expected an answer", "field_path": ["output"]}],
            "raw_text": line,
        }))
        self.report = (rejection.model_dump_json() + "\n").encode()
        self.manifest_data = {
            "schema_version": 1,
            "dataset_id": "returns",
            "version_id": "returns-v1",
            "version_number": 1,
            "name": "Returns",
            "created_at": "2026-11-28T15:00:00Z",
            "sources": [self.source.model_dump(mode="json")],
            "shards": [DatasetShard(artifact=ArtifactRef.from_bytes(self.shard), row_count=2).model_dump(mode="json")],
            "validation": {"total_rows": 3, "accepted_rows": 2, "rejected_rows": 1},
            "rejection_report": ArtifactRef.from_bytes(self.report).model_dump(mode="json"),
        }

    def test_manifest_round_trip_keeps_checksums_and_original_alpaca_fields(self):
        manifest = DatasetManifest.model_validate_json(json.dumps(self.manifest_data))
        restored = DatasetManifest.model_validate_json(manifest.model_dump_json())
        self.assertEqual(restored, manifest)
        self.assertEqual(restored.validation, ValidationSummary(total_rows=3, accepted_rows=2, rejected_rows=1))
        self.assertEqual(restored.sources[0], self.source)
        self.assertEqual(restored.shards[0].artifact, ArtifactRef.from_bytes(self.shard))
        self.assertEqual(restored.rejection_report, ArtifactRef.from_bytes(self.report))
        self.assertNotEqual(restored.sources[0].artifact, ArtifactRef.from_bytes(self.original[:-1]))
        for row, shard_line in zip(self.rows, self.shard.splitlines(), strict=True):
            restored_row = ConversationRow.model_validate_json(shard_line)
            self.assertEqual(restored_row, row)
            line = self.original.splitlines()[restored_row.source.line_number - 1]
            original_row = json.loads(line)
            self.assertEqual(restored_row.source.source_id, restored.sources[0].source_id)
            self.assertEqual(restored_row.messages[1].content, original_row["output"])
            self.assertTrue(restored_row.messages[0].content.startswith(original_row["instruction"]))

    def test_manifest_rejects_inconsistent_versions_and_counts(self):
        for updates in (
            {"schema_version": 2},
            {"schema_version": True},
            {"schema_version": 1.0},
            {"version_number": 2},
            {"version_number": 2, "parent_version_id": "returns-v1"},
            {"shards": [{**self.manifest_data["shards"][0], "row_count": 3}]},
            {"validation": {"total_rows": 4, "accepted_rows": 2, "rejected_rows": 1}},
            {"rejection_report": None},
            {"rejection_report": {"sha256": "invalid", "size_bytes": len(self.report)}},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                DatasetManifest.model_validate_json(json.dumps({**self.manifest_data, **updates}))

    def test_manifest_and_nested_references_are_frozen(self):
        manifest = DatasetManifest.model_validate_json(json.dumps(self.manifest_data))
        with self.assertRaises(ValidationError):
            manifest.name = "Edited"
        with self.assertRaises(ValidationError):
            manifest.sources[0].artifact.size_bytes = 0
        self.assertIsInstance(manifest.sources, tuple)
        self.assertIsInstance(manifest.shards, tuple)
