"""Read public, data-only Hugging Face sources without SDK credentials or code loading."""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import http.client
import json
import re
from math import isfinite
from contextlib import contextmanager
from threading import BoundedSemaphore
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import TypeAdapter, ValidationError

from .dataset_contracts import RemoteSourceProvenance
from .dataset_import_api import (
    DatasetImportError,
    HubDatasetId,
    HuggingFaceDataset,
    HuggingFaceDatasetRequest,
    HuggingFaceFileRequest,
    HuggingFaceImportRequest,
    HuggingFaceSampleRequest,
)

_HUB = "huggingface.co"
_VIEWER = "datasets-server.huggingface.co"
# Exact provider hosts, never a user-supplied URL, wildcard domain, or new scheme.
_FILE_HOSTS = frozenset({
    _HUB, "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co",
})
_METADATA_LIMIT = 2 * 1024 * 1024
_SAMPLE_LIMIT = 8 * 1024 * 1024
_FILE_LIMIT = 16 * 1024 * 1024
_MAX_LISTED_FILES = 200
_SOCKET_TIMEOUT = 8
_TOTAL_TIMEOUT = 25
_SHA = re.compile(r"[0-9a-f]{40}")
_FORMATS = (".csv", ".tsv", ".json", ".jsonl", ".ndjson")
_DATASET_ID = TypeAdapter(HubDatasetId)
_SLOTS = BoundedSemaphore(3)


def _provider_error(message: str) -> DatasetImportError:
    return DatasetImportError("provider_unavailable", message)


@contextmanager
def _transfer_slot():
    if not _SLOTS.acquire(blocking=False):
        raise DatasetImportError("provider_rate_limited", "Other Hugging Face downloads are running. Try again shortly.")
    try:
        yield
    finally:
        _SLOTS.release()


def _check_url(url: str, hosts: frozenset[str]) -> None:
    try:
        parsed = urlsplit(url)
        allowed = (
            parsed.scheme == "https" and parsed.hostname in hosts and parsed.username is None
            and parsed.password is None and parsed.port in (None, 443) and not parsed.fragment
        )
    except ValueError:
        allowed = False
    if not allowed:
        raise _provider_error("Hugging Face returned an unsupported download location.")


class _NoAutomaticRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib normally drains the redirect body before following it. Do neither automatically.
        return None


def _request(url: str) -> Request:
    return Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "ModelForge-Dataset-Import/1"})


def _open(opener, url: str, hosts: frozenset[str], deadline: float):
    for redirects in range(4):
        _check_url(url, hosts)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _provider_error("Hugging Face took too long to respond. Try again.")
        try:
            # Anonymous fresh GET every time; no credentials or cookies pass to the file CDN.
            return opener.open(_request(url), timeout=min(_SOCKET_TIMEOUT, remaining))
        except HTTPError as error:
            status = error.code
            try:
                location = error.headers.get("Location") if error.headers is not None else None
            finally:
                error.close()
            if status not in (301, 302, 303, 307, 308):
                raise
            if not location or redirects == 3:
                raise _provider_error("Hugging Face returned an unsupported download location.") from None
            try:
                url = urljoin(url, location)
            except ValueError:
                raise _provider_error("Hugging Face returned an unsupported download location.") from None
    raise AssertionError("Redirect limit was not enforced")


def _get(url: str, hosts: frozenset[str], limit: int, deadline: float) -> tuple[bytes, str | None]:
    with BytesIO() as target:
        revision = _copy(url, hosts, limit, deadline, target)
        return target.getvalue(), revision


def _copy(url: str, hosts: frozenset[str], limit: int, deadline: float, target: BinaryIO) -> str | None:
    opener = build_opener(_NoAutomaticRedirect())
    try:
        with _open(opener, url, hosts, deadline) as response:
            if response.status != 200 or response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise _provider_error("Hugging Face returned an unsupported response.")
            declared = response.headers.get("Content-Length")
            if declared is not None and (not re.fullmatch(r"[0-9]{1,20}", declared) or int(declared) > limit):
                raise DatasetImportError("payload_too_large", f"The Hugging Face response exceeds {limit // 1048576} MiB.")
            total = 0
            while True:
                if monotonic() >= deadline:
                    raise _provider_error("Hugging Face took too long to respond. Try again.")
                chunk = response.read1(min(64 * 1024, limit + 1 - total))
                if monotonic() >= deadline:
                    raise _provider_error("Hugging Face took too long to respond. Try again.")
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise DatasetImportError("payload_too_large", f"The Hugging Face response exceeds {limit // 1048576} MiB.")
                target.write(chunk)
            if declared is not None and total != int(declared):
                raise _provider_error("The Hugging Face response was incomplete. Retry the download.")
            return response.headers.get("X-Revision")
    except HTTPError as error:
        status = error.code
        if status in (401, 403):
            raise DatasetImportError("provider_access_denied", "Choose a public, ungated Hugging Face dataset.") from None
        if status == 404:
            raise DatasetImportError("provider_not_found", "Hugging Face could not find that dataset, revision, split or file.") from None
        if status == 429:
            raise DatasetImportError("provider_rate_limited", "Hugging Face is limiting requests. Try again in a moment.") from None
        if status in (400, 422):
            raise DatasetImportError("invalid_request", "Hugging Face could not read this selection. Check the configuration, split and row range.") from None
        raise _provider_error("Hugging Face could not return this data. Retry or choose a supported original file.") from None
    except (TimeoutError, URLError, OSError, http.client.HTTPException, ValueError):
        raise _provider_error("Could not connect to Hugging Face. Check the connection or try again.") from None


def _strict_object(parts: list[tuple]) -> dict:
    result = dict(parts)
    if len(parts) != len(result):
        raise ValueError("Duplicate JSON key")
    return result


def _reject_number(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _object(body: bytes) -> dict:
    try:
        result = json.loads(
            body.decode("utf-8"), object_pairs_hook=_strict_object,
            parse_constant=_reject_number, parse_float=_finite_float,
        )
        if not isinstance(result, dict):
            raise ValueError
        return result
    except (UnicodeError, ValueError, RecursionError):
        raise _provider_error("Hugging Face returned unreadable dataset metadata or rows.") from None


def _file_ok(path: object) -> bool:
    return (
        isinstance(path, str) and 1 <= len(path) <= 512 and path.isprintable() and "\\" not in path
        and all(part not in {"", ".", ".."} for part in path.split("/"))
        and path.lower().endswith(_FORMATS)
    )


def _hub_info(request: HuggingFaceDatasetRequest, deadline: float) -> tuple[str, str, set[str]]:
    url = f"https://{_HUB}/api/datasets/{quote(request.dataset_id, safe='/')}/revision/{quote(request.revision, safe='')}"
    body, _ = _get(url, frozenset({_HUB}), _METADATA_LIMIT, deadline)
    info = _object(body)
    if info.get("private") is not False or info.get("gated") is not False or info.get("disabled", False) is not False:
        raise DatasetImportError("provider_access_denied", "Choose a public, ungated Hugging Face dataset.")
    try:
        dataset_id = _DATASET_ID.validate_python(info.get("id"), strict=True)
    except ValidationError:
        raise _provider_error("Hugging Face did not identify the dataset.") from None
    revision = info.get("sha")
    if not isinstance(revision, str) or not _SHA.fullmatch(revision):
        raise _provider_error("Hugging Face did not return a verifiable commit.")
    if _SHA.fullmatch(request.revision) and request.revision != revision:
        raise DatasetImportError("provider_revision_mismatch", "Hugging Face returned a different dataset commit.")
    siblings = info.get("siblings", [])
    if not isinstance(siblings, list):
        raise _provider_error("Hugging Face did not return a usable file list.")
    files = {
        item["rfilename"] for item in siblings
        if isinstance(item, dict) and _file_ok(item.get("rfilename"))
    }
    return dataset_id, revision, files


def dataset_info(request: HuggingFaceDatasetRequest) -> HuggingFaceDataset:
    with _transfer_slot():
        dataset_id, revision, files = _hub_info(request, monotonic() + _TOTAL_TIMEOUT)
        return HuggingFaceDataset(
            dataset_id=dataset_id, revision=revision,
            files=tuple(sorted(files)[:_MAX_LISTED_FILES]), files_truncated=len(files) > _MAX_LISTED_FILES,
        )


def _sample(
    request: HuggingFaceSampleRequest, dataset_id: str, revision: str, deadline: float,
) -> tuple[str, bytes, RemoteSourceProvenance]:
    query = urlencode({
        "dataset": dataset_id, "config": request.config, "split": request.split,
        "offset": request.offset, "length": request.length,
    })
    body, viewer_revision = _get(f"https://{_VIEWER}/rows?{query}", frozenset({_VIEWER}), _SAMPLE_LIMIT, deadline)
    # The rows API has no arbitrary revision selector. Never attribute mutable viewer rows to an unobserved commit.
    if viewer_revision != revision:
        raise DatasetImportError(
            "provider_revision_mismatch",
            "The Dataset Viewer has not verified this commit. Wait for the viewer to update or choose an original file.",
        )
    content = _object(body)
    # The Viewer schema requires a boolean. Missing or malformed metadata must not be
    # interpreted as a complete split, even if the returned row indexes look right.
    partial = content.get("partial")
    if type(partial) is not bool:
        raise _provider_error("The Dataset Viewer did not confirm whether the split is complete. Import an original file instead.")
    if partial:
        raise DatasetImportError(
            "invalid_request", "The Dataset Viewer could not sample the full split. Import an original file instead.",
        )
    rows = content.get("rows")
    if not isinstance(rows, list) or len(rows) > request.length:
        raise _provider_error("The Dataset Viewer returned an invalid row range.")
    if not rows:
        raise DatasetImportError("invalid_request", "No rows in that range. Try a smaller starting offset or a different split.")
    result = bytearray()
    for index, item in enumerate(rows, request.offset):
        if not isinstance(item, dict) or type(item.get("row_idx")) is not int or item["row_idx"] != index:
            raise _provider_error("The Dataset Viewer returned a different row range.")
        if item.get("truncated_cells") != [] or not isinstance(item.get("row"), dict):
            raise DatasetImportError(
                "invalid_request", "Some sample cells were truncated or incomplete. Import an original file instead.",
            )
        try:
            line = json.dumps(item["row"], ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
        except (ValueError, RecursionError):
            raise _provider_error("The Dataset Viewer returned malformed data.") from None
        if len(result) + len(line) + 1 > _SAMPLE_LIMIT:
            raise DatasetImportError("payload_too_large", "The sample exceeds 8 MiB. Request fewer rows.")
        result.extend(line)
        result.extend(b"\n")
    return "hugging-face-sample.jsonl", bytes(result), RemoteSourceProvenance(
        provider="hugging_face", dataset_id=dataset_id, revision=revision,
        config=request.config, split=request.split, offset=request.offset, length=len(rows),
    )


def download_source(request: HuggingFaceImportRequest) -> tuple[str, bytes, RemoteSourceProvenance]:
    # Reject unsupported selections even before doing a public metadata request.
    if isinstance(request, HuggingFaceFileRequest) and not _file_ok(request.file_path):
        raise DatasetImportError("invalid_request", "Choose a repository CSV, TSV, JSON, JSONL or NDJSON file.")
    with _transfer_slot():
        deadline = monotonic() + _TOTAL_TIMEOUT
        dataset_id, revision, files = _hub_info(request, deadline)
        if isinstance(request, HuggingFaceSampleRequest):
            return _sample(request, dataset_id, revision, deadline)
        if request.file_path not in files:
            raise DatasetImportError("provider_not_found", "That supported file was not found at this Hugging Face commit.")
        path = quote(request.file_path, safe="/")
        url = f"https://{_HUB}/datasets/{quote(dataset_id, safe='/')}/resolve/{revision}/{path}"
        payload, _ = _get(url, _FILE_HOSTS, _FILE_LIMIT, deadline)
        return request.file_path.rsplit("/", 1)[-1], payload, RemoteSourceProvenance(
            provider="hugging_face", dataset_id=dataset_id, revision=revision, file_path=request.file_path,
        )


def download_jsonl(request: HuggingFaceFileRequest, target: BinaryIO) -> tuple[str, RemoteSourceProvenance]:
    from .hosted_jsonl import MAX_BYTES, supported
    if not supported(request.file_path) or not _file_ok(request.file_path):
        raise DatasetImportError("invalid_request", "Choose a supported JSONL file.")
    with _transfer_slot():
        dataset_id, revision, files = _hub_info(request, monotonic() + _TOTAL_TIMEOUT)
        if request.file_path not in files:
            raise DatasetImportError("provider_not_found", "That file was not found at this Hugging Face commit.")
        path = quote(request.file_path, safe="/")
        url = f"https://{_HUB}/datasets/{quote(dataset_id, safe='/')}/resolve/{revision}/{path}"
        _copy(url, _FILE_HOSTS, MAX_BYTES, monotonic() + 600, target)
    return request.file_path.rsplit("/", 1)[-1], RemoteSourceProvenance(
        provider="hugging_face", dataset_id=dataset_id, revision=revision, file_path=request.file_path,
    )
