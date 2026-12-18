"""Validate original JSONL and mapped uploads through the same canonical conversation contract."""

import io
import json
from collections.abc import Iterator
from tempfile import TemporaryFile
from typing import Any, TextIO

from pydantic import ValidationError

from .artifact_store import ArtifactStore
from .dataset_contracts import (
    ArtifactRef,
    ColumnMapping,
    ConversationRow,
    DatasetFormat,
    DatasetShard,
    DatasetSource,
    RemoteSourceProvenance,
    RejectedRow,
    SourceRow,
    ValidationIssue,
    ValidationSummary,
    _Contract,
)
from .dataset_import_api import ImportFailure, ImportFormat
from .dataset_intake import BadRecord, SourceError, map_record, records


class ParsedDataset(_Contract):
    source: DatasetSource
    validation: ValidationSummary
    shard: DatasetShard | None
    rejection_report: ArtifactRef | None


class InvalidRow(ValueError):
    def __init__(self, message: str, *path: str | int, code: str = "invalid_row"):
        super().__init__(message)
        self.issue = ValidationIssue(code=code, message=message, field_path=path)


_INVALID_JSON = object()


def _reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def _records(stream: TextIO) -> Iterator[tuple[int, str, Any]]:
    for line_number, line in enumerate(stream, start=1):
        text = line.rstrip("\r\n")
        if not text.strip():
            continue
        try:
            row = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            row = _INVALID_JSON
        yield line_number, text, row


def _detect(stream: TextIO, hint: ImportFormat) -> DatasetFormat | ImportFailure:
    distinct: set[DatasetFormat] = set()
    has_records = ambiguous = False
    for _, _, row in _records(stream):
        has_records = True
        if not isinstance(row, dict):
            continue
        if "messages" in row:
            if "instruction" in row and "output" in row:
                ambiguous = True
            else:
                distinct.add("messages_jsonl")
        elif "instruction" in row or "output" in row:
            distinct.add("alpaca_jsonl")
    if not has_records:
        return ImportFailure(code="empty_file", message="This file has no JSONL records. Choose a file with rows.")
    if len(distinct) > 1:
        return ImportFailure(code="mixed_format", message="Put Messages and Alpaca records in separate files and import them individually.")
    if hint != "auto":
        if distinct and hint not in distinct:
            return ImportFailure(code="unsupported_format", message="The file does not match the selected format. Try Auto-detect.")
        return hint
    if ambiguous:
        return ImportFailure(code="ambiguous_format", message="Select Messages JSONL or Alpaca JSONL and upload again.")
    if distinct:
        return distinct.pop()
    return ImportFailure(code="unsupported_format", message="Choose a Messages or Alpaca JSONL file, or select its format explicitly.")


def _function(record: dict, path: tuple[str | int, ...]) -> tuple[dict, tuple[str | int, ...]]:
    if record.get("type", "function") != "function":
        raise InvalidRow("Only function tools are supported.", *path, "type")
    if "function" not in record:
        return record, path
    path = (*path, "function")
    function = record["function"]
    if not isinstance(function, dict):
        raise InvalidRow("A tool function must be a JSON object.", *path)
    return function, path


def _tool_call(call: Any, message_index: int, call_index: int) -> Any:
    if not isinstance(call, dict):
        return call
    function, path = _function(call, ("messages", message_index, "tool_calls", call_index))
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise InvalidRow("Tool arguments must be a JSON object.", *path, "arguments") from None
    if not isinstance(arguments, dict):
        raise InvalidRow("Tool arguments must be a JSON object.", *path, "arguments")
    return {"id": call.get("id"), "name": function.get("name"), "arguments": arguments}


def _message(message: Any, index: int) -> Any:
    if not isinstance(message, dict):
        return message
    role = message.get("role")
    normalized = {"role": role, "content": message.get("content")}
    if role == "assistant" and "tool_calls" in message:
        calls = message["tool_calls"]
        normalized["tool_calls"] = (
            [_tool_call(call, index, i) for i, call in enumerate(calls)] if isinstance(calls, list) else calls
        )
    if role == "tool":
        normalized["tool_call_id"] = message.get("tool_call_id")
    return normalized


def _tool(tool: Any, index: int) -> Any:
    if not isinstance(tool, dict):
        return tool
    function, _ = _function(tool, ("tools", index))
    return {field: function[field] for field in ("name", "description", "parameters") if field in function}


def _messages(row: dict) -> dict:
    messages, tools = row.get("messages"), row.get("tools", [])
    return {
        "messages": [_message(message, i) for i, message in enumerate(messages)] if isinstance(messages, list) else messages,
        "tools": [_tool(tool, i) for i, tool in enumerate(tools)] if isinstance(tools, list) else tools,
    }


def _alpaca(row: dict) -> dict:
    instruction, context, output = row.get("instruction"), row.get("input", ""), row.get("output")
    if not isinstance(instruction, str) or not instruction.strip():
        raise InvalidRow("This row needs a non-empty instruction.", "instruction", code="missing_user_message")
    if not isinstance(context, str):
        raise InvalidRow("Optional input must be text.", "input")
    if not isinstance(output, str) or not output.strip():
        raise InvalidRow("This row needs a non-empty output.", "output", code="missing_assistant_response")
    user = f"{instruction}\n\n{context}" if context.strip() else instruction
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": output}]}


def _issue(error: dict, raw: Any, format: DatasetFormat) -> ValidationIssue:
    code, path = error["type"], error["loc"]
    if len(path) > 2 and path[0] == "messages" and path[2] in ("assistant", "user", "system", "tool"):
        path = (*path[:2], *path[3:])
    if format == "messages_jsonl":
        match path:
            case ("messages", int() as i, "tool_calls", int() as j, ("name" | "arguments") as field, *tail):
                if "function" in raw["messages"][i]["tool_calls"][j]:
                    path = (*path[:4], "function", field, *tail)
            case ("tools", int() as i, field, *tail):
                if "function" in raw["tools"][i]:
                    path = (*path[:2], "function", field, *tail)
    if code == "missing_user_message":
        message = "This row needs a user message."
    elif code == "missing_assistant_response":
        message = "This row needs an assistant response."
    elif code == "duplicate_tool_call_id":
        message = f'Tool call ID {error["ctx"]["id"]} is repeated.'
    elif code == "unmatched_tool_result":
        message = f'Tool result {error["ctx"]["id"]} has no matching call.'
    else:
        code, message = "invalid_row", "This value does not fit the conversation format."
    return ValidationIssue(code=code, message=message, field_path=path)


def _convert(row: Any, source: SourceRow, format: DatasetFormat) -> ConversationRow:
    if row is _INVALID_JSON:
        raise InvalidRow("This line is not valid JSON.", code="invalid_json")
    if not isinstance(row, dict):
        raise InvalidRow("A JSONL row must be a JSON object.")
    fields = _messages(row) if format == "messages_jsonl" else _alpaca(row)
    try:
        normalized = json.dumps({
            "row_id": f"{source.source_id}:{source.line_number}",
            "source": source.model_dump(),
            **fields,
        }, allow_nan=False)
    except (ValueError, RecursionError):
        raise InvalidRow("This row contains an unsupported JSON value.") from None
    return ConversationRow.model_validate_json(normalized)


def validate_jsonl(
    store: ArtifactStore, ref: ArtifactRef, source_id: str, filename: str, hint: ImportFormat | ColumnMapping,
    provenance: RemoteSourceProvenance | None = None,
) -> ParsedDataset | ImportFailure:
    try:
        mapping = hint if isinstance(hint, ColumnMapping) else None
        with io.TextIOWrapper(store.open(ref), encoding="utf-8-sig", newline="" if mapping else None) as original:
            format = "messages_jsonl" if isinstance(hint, ColumnMapping) else _detect(original, hint)
            if isinstance(format, ImportFailure):
                return format
            original.seek(0)
            with TemporaryFile("w+b", dir=store.staging) as accepted, TemporaryFile("w+b", dir=store.staging) as rejected:
                valid = invalid = 0
                source_rows = records(original, mapping.container) if mapping else _records(original)
                for line, raw, row in source_rows:
                    source = SourceRow(source_id=source_id, line_number=line)
                    try:
                        if mapping:
                            row = map_record(row, mapping)
                        converted = _convert(row, source, format)
                    except BadRecord as error:
                        issues = (ValidationIssue(code="invalid_row", message=str(error)),)
                    except InvalidRow as error:
                        issues = (error.issue,)
                    except ValidationError as error:
                        issues = tuple(
                            _issue(detail, row, format) for detail in error.errors(include_input=False, include_url=False)
                        )
                    else:
                        accepted.write(converted.model_dump_json().encode("utf-8") + b"\n")
                        valid += 1
                        continue
                    record = RejectedRow(source=source, issues=issues, raw_text=raw)
                    rejected.write(record.model_dump_json().encode("utf-8") + b"\n")
                    invalid += 1

                if not valid and not invalid:
                    return ImportFailure(code="empty_file", message="No data rows found. Choose a file with records.")
                accepted.seek(0)
                rejected.seek(0)
                return ParsedDataset(
                    source=DatasetSource(source_id=source_id, filename=filename, format="mapped" if mapping else format,
                                         artifact=ref, mapping=mapping, provenance=provenance),
                    validation=ValidationSummary(total_rows=valid + invalid, accepted_rows=valid, rejected_rows=invalid),
                    shard=DatasetShard(artifact=store.put(accepted), row_count=valid) if valid else None,
                    rejection_report=store.put(rejected) if invalid else None,
                )
    except SourceError as error:
        return ImportFailure(code="unsupported_format", message=str(error))
    except UnicodeDecodeError:
        return ImportFailure(code="file_unreadable", message="This file is not UTF-8. Save it as UTF-8 and try again.")
