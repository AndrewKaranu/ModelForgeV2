"""Local, non-executing readers for column-mapped conversational data."""

import csv
import io
import json
from collections.abc import Iterator
from itertools import islice
from typing import Any, BinaryIO, TextIO

from .dataset_contracts import ColumnMapping, SourceContainer
from .dataset_import_api import DatasetImportError, SourceInspection


class SourceError(ValueError):
    """A structural problem that prevents identifying row boundaries safely."""


class BadRecord(ValueError):
    """One row can be rejected without affecting the rest of the file."""


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _reject_number(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def _decode(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_number, object_pairs_hook=_unique)


def _headers(names: list[str]) -> None:
    if not names or any(not key.strip() or len(key) > 256 or not key.isprintable() for key in names):
        raise SourceError("Use non-empty, printable column names up to 256 characters.")
    if len(names) > 128 or len(set(names)) != len(names):
        raise SourceError("Use at most 128 columns with distinct names.")


def _table(stream: TextIO, container: SourceContainer) -> Iterator[tuple[int, str, Any]]:
    # Keep original physical lines, including newlines inside quoted cells.
    lines: list[str] = []

    def capture():
        for line in stream:
            lines.append(line)
            yield line

    rows = csv.reader(capture(), delimiter="," if container == "csv" else "\t", strict=True)
    try:
        header = next((row for row in rows if row), [])
        _headers(header)
        while True:
            start = rows.line_num + 1
            lines.clear()
            values = next(rows, None)
            if values is None:
                return
            if values:
                yield start, "".join(lines).rstrip("\r\n"), (
                    dict(zip(header, values)) if len(values) == len(header)
                    else BadRecord(f"Expected {len(header)} columns, found {len(values)}.")
                )
    except csv.Error:
        raise SourceError(f"Check quotes and field lengths around line {rows.line_num}.") from None


def records(stream: TextIO, container: SourceContainer) -> Iterator[tuple[int, str, Any]]:
    if container in ("csv", "tsv"):
        yield from _table(stream, container)
    elif container == "json_array":
        # Unlike JSONL, an array needs a complete parse. Bound it independently.
        text = stream.read(8 * 1024 * 1024 + 1)
        if len(text.encode("utf-8")) > 8 * 1024 * 1024:
            raise SourceError("JSON arrays are limited to 8 MiB. Use JSONL for larger datasets.")
        try:
            rows = _decode(text)
        except (ValueError, RecursionError):
            raise SourceError("Provide a valid JSON array without duplicate keys or non-finite numbers.") from None
        if not isinstance(rows, list):
            raise SourceError("Expected a JSON array of objects.")
        for index, row in enumerate(rows, 1):
            yield index, json.dumps(row, ensure_ascii=True), row
    else:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = _decode(line)
                except (ValueError, RecursionError):
                    row = BadRecord("This row needs valid JSON with unique keys and finite numbers.")
                yield number, line.rstrip("\r\n"), row


def inspect_source(file: BinaryIO, limit: int) -> SourceInspection:
    if file.seek(0, 2) > limit:
        raise DatasetImportError("payload_too_large", f"Choose a file no larger than {limit} bytes.")
    file.seek(0)
    stream = io.TextIOWrapper(file, encoding="utf-8-sig", newline="")
    try:
        first = next((line for line in stream if line.strip()), "").lstrip()
        if not first:
            raise SourceError("The file is empty. Choose a file with rows.")
        if first.startswith("["):
            container: SourceContainer = "json_array"
        elif first.startswith("{"):
            container = "jsonl"
        elif "\t" in first:
            container = "tsv"
        elif "," in first:
            container = "csv"
        else:
            # JSONL may start with a malformed record. Preserve it for row review.
            container = "jsonl"
        stream.seek(0)
        columns: dict[str, None] = {}
        for _, _, row in islice(records(stream, container), 100):
            if isinstance(row, dict):
                columns.update(dict.fromkeys(row))
                _headers(list(columns))
        if not columns:
            raise SourceError("No columns found. Use JSON objects or a CSV/TSV with headers and matching rows.")
        return SourceInspection(container=container, columns=tuple(columns))
    except UnicodeDecodeError:
        raise DatasetImportError("invalid_request", "Save the file as UTF-8 before importing.") from None
    except SourceError as error:
        raise DatasetImportError("invalid_request", str(error)) from None
    finally:
        stream.detach()


def _text(row: dict, key: str | None) -> str:
    if key is None or row.get(key) is None:
        return ""
    if not isinstance(row[key], str):
        raise BadRecord(f"Column {key} needs text.")
    return row[key]


def map_record(row: Any, plan: ColumnMapping) -> dict:
    """Return the existing Messages shape; canonical role and tool validation still applies."""
    if isinstance(row, BadRecord):
        raise row
    if not isinstance(row, dict):
        raise BadRecord("Each row must be an object.")
    if plan.messages:
        chats = row.get(plan.messages)
        tools = row.get("tools", [])
        try:
            if isinstance(chats, str):
                chats = _decode(chats)
            if isinstance(tools, str):
                tools = _decode(tools)
        except (ValueError, RecursionError):
            raise BadRecord("Messages and tools must be valid JSON arrays.") from None
        if not isinstance(chats, list):
            raise BadRecord(f"Column {plan.messages} needs a list of messages.")
        messages = []
        for item in chats:
            if isinstance(item, dict) and "from" in item and "role" not in item:
                role = item["from"]
                if not isinstance(role, str):
                    raise BadRecord("Each conversation turn needs a text role.")
                item = {**item, "role": {"human": "user", "gpt": "assistant"}.get(role, role),
                        "content": item.get("value")}
            messages.append(item)
        return {"messages": messages, "tools": tools}
    prompt, response = _text(row, plan.prompt), _text(row, plan.response)
    context, system = _text(row, plan.context), _text(row, plan.system)
    if not prompt.strip():
        raise BadRecord(f"Column {plan.prompt} needs a non-empty user prompt.")
    if not response.strip():
        raise BadRecord(f"Column {plan.response} needs a non-empty assistant response.")
    messages = [{"role": "system", "content": system}] if system.strip() else []
    messages.append({"role": "user", "content": prompt + ("\n\n" + context if context.strip() else "")})
    messages.append({"role": "assistant", "content": response})
    return {"messages": messages}
