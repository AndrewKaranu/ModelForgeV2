"""Local, non-executing readers for column-mapped conversational data."""

import csv
import io
import json
import math
import re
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


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        _reject_number(value)
    return parsed


def _decode(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_number, parse_float=_finite_float, object_pairs_hook=_unique)


_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*")
_ARRAY_LIMIT = 8 * 1024 * 1024


def _headers(names: list[str], *, table: bool = False) -> None:
    def printable(name: str) -> bool:
        return all(character.isprintable() or (table and character in "\r\n") for character in name)

    if not names or any(not key.strip() or len(key) > 256 or not printable(key) for key in names):
        raise SourceError("Use non-empty, printable column names up to 256 characters.")
    if len(names) > 128 or len(set(names)) != len(names):
        raise SourceError("Use at most 128 columns with distinct names.")


def _delimiter(container: SourceContainer) -> str:
    return "," if container == "csv" else "\t"


def _table_header(rows: Iterator[list[str]]) -> list[str]:
    return next((row for row in rows if row), [])


def _table_container(stream: TextIO, first: str, filename: str | None) -> SourceContainer:
    # Inspect a complete logical header, not the first physical line: separators inside a
    # quoted multiline name must not decide the delimiter. A filename breaks real ambiguity
    # or identifies a single-column table, which has no separator to detect.
    suffix = (filename or "").lower()
    hint: SourceContainer | None = "csv" if suffix.endswith(".csv") else "tsv" if suffix.endswith(".tsv") else None
    detected = []
    for container in ("csv", "tsv"):
        stream.seek(0)
        try:
            picked = _table_header(csv.reader(stream, delimiter=_delimiter(container), strict=True))
        except csv.Error:
            continue
        if len(picked) > 1:
            detected.append(container)
    if len(detected) == 1:
        return detected[0]
    if hint:
        return hint
    if len(detected) > 1:
        raise SourceError("The table separator is ambiguous. Save the file with a .csv or .tsv extension.")
    if "\t" in first:
        return "tsv"
    if "," in first:
        return "csv"
    # JSONL may start with a malformed record. Preserve it for row review.
    return "jsonl"


def _table(stream: TextIO, container: SourceContainer) -> Iterator[tuple[int, str, Any]]:
    # Keep original physical lines, including newlines inside quoted cells.
    lines: list[str] = []

    def capture():
        for line in stream:
            lines.append(line)
            yield line

    rows = csv.reader(capture(), delimiter=_delimiter(container), strict=True)
    try:
        header = _table_header(rows)
        _headers(header, table=True)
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


def _array(stream: TextIO) -> Iterator[tuple[int, str, Any]]:
    text = stream.read(_ARRAY_LIMIT + 1)
    if len(text.encode("utf-8")) > _ARRAY_LIMIT:
        raise SourceError("JSON arrays are limited to 8 MiB. Use JSONL for larger datasets.")
    error = "Provide a valid JSON array without duplicate keys or non-finite numbers."

    def skip(offset: int) -> int:
        return _JSON_WHITESPACE.match(text, offset).end()

    opening = skip(0)
    if text[opening:opening + 1] != "[":
        raise SourceError("Expected a JSON array of objects.")
    start = skip(opening + 1)
    if text[start:start + 1] == "]" and skip(start + 1) == len(text):
        return
    decoder = json.JSONDecoder(parse_constant=_reject_number, parse_float=_finite_float, object_pairs_hook=_unique)
    index = 1
    while start < len(text):
        try:
            row, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            raise SourceError(error) from None
        following = skip(end)
        delimiter = text[following:following + 1]
        if delimiter == "]" and skip(following + 1) == len(text):
            yield index, text[start:end], row
            return
        if delimiter != ",":
            break
        yield index, text[start:end], row
        start = skip(following + 1)
        index += 1
    raise SourceError(error)


def records(stream: TextIO, container: SourceContainer) -> Iterator[tuple[int, str, Any]]:
    if container in ("csv", "tsv"):
        yield from _table(stream, container)
    elif container == "json_array":
        yield from _array(stream)
    else:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = _decode(line)
                except (ValueError, RecursionError):
                    row = BadRecord("This row needs valid JSON with unique keys and finite numbers.")
                yield number, line.rstrip("\r\n"), row


def inspect_source(file: BinaryIO, limit: int, filename: str | None = None) -> SourceInspection:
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
        else:
            container = _table_container(stream, first, filename)
        stream.seek(0)
        if container in ("csv", "tsv"):
            header_reader = csv.reader(stream, delimiter=_delimiter(container), strict=True)
            try:
                header = _table_header(header_reader)
            except csv.Error:
                raise SourceError(f"Check quotes and field lengths around line {header_reader.line_num}.") from None
            _headers(header, table=True)
            stream.seek(0)
            with_rows = records(stream, container)
            try:
                if next(with_rows, None) is None:
                    raise SourceError("The file has column headers but no data rows. Add at least one row before importing.")
            finally:
                with_rows.close()
            return SourceInspection(container=container, columns=tuple(header))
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
        tools = row.get("tools")
        if tools is None or (isinstance(tools, str) and not tools.strip()):
            tools = []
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
