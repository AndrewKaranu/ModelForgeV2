"""Download one versioned public data file via the Kaggle dataset API."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from io import BytesIO
from pathlib import PurePosixPath
from threading import BoundedSemaphore
from time import monotonic
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets.DatasetApiService/DownloadDataset"
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".ndjson"}
_ARCHIVES = {"application/zip", "application/x-zip-compressed", "application/gzip", "application/x-gzip", "application/x-tar"}
_PREFIX_BYTES = 512  # Include tar's ustar marker at offset 257 before writing any payload.
_REDIRECT = {301, 302, 303, 307, 308}
_CHUNK = 64 * 1024
_FILE_LIMIT = 16 * 1024 * 1024
_SLOTS = BoundedSemaphore(3)


class KaggleSourceError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _invalid(message: str) -> KaggleSourceError:
    return KaggleSourceError("invalid_request", message)


def _unavailable() -> KaggleSourceError:
    return KaggleSourceError(
        "source_unavailable", "Kaggle did not return a usable public dataset file. Try again or download it through Kaggle.",
    )


def _archive_returned() -> KaggleSourceError:
    return KaggleSourceError(
        "source_unavailable",
        "Kaggle returned an archive instead of a plain data file. ModelForge does not extract archives. "
        "Download it from Kaggle and use local import with the uncompressed data file.",
    )


@dataclass(frozen=True)
class KaggleSource:
    dataset_id: str
    version: int
    file_path: str

    def __post_init__(self) -> None:
        value = self.dataset_id.strip()
        if value[:8].lower() == "https://":
            try:
                url = urlsplit(value)
            except ValueError:
                raise _invalid("Choose a Kaggle dataset URL or owner/dataset ID.") from None
            prefix = "/datasets/"
            if (url.netloc.lower() not in ("kaggle.com", "www.kaggle.com")
                    or not url.path.startswith(prefix) or url.query or url.fragment):
                raise _invalid("Choose a Kaggle dataset URL or owner/dataset ID.")
            value = url.path.removeprefix(prefix).removesuffix("/")
        slugs = value.split("/")
        if len(slugs) != 2 or any(not _SLUG.fullmatch(slug) for slug in slugs):
            raise _invalid("Choose a Kaggle dataset URL or owner/dataset ID.")
        object.__setattr__(self, "dataset_id", value.lower())
        if type(self.version) is not int or not 1 <= self.version <= 2_147_483_647:
            raise _invalid("Enter a specific positive Kaggle dataset version.")
        path = self.file_path
        pieces = path.split("/")
        if (not 1 <= len(path) <= 512 or len(pieces) > 12 or not path.isprintable() or chr(92) in path
                or any(part in ("", ".", "..") or part.strip() != part for part in pieces)
                or PurePosixPath(path).suffix.lower() not in _EXTENSIONS):
            raise _invalid("Enter an exact relative CSV, TSV, JSON, JSONL or NDJSON filename from that version.")

    @property
    def filename(self) -> str:
        return PurePosixPath(self.file_path).name


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _signed_storage_url(location: str) -> bool:
    try:
        url = urlsplit(location)
        return (url.scheme == "https" and url.netloc.lower() in ("storage.googleapis.com", "storage.googleapis.com:443")
                and url.path.startswith("/kagglesdsdata/datasets/") and bool(url.query) and not url.fragment)
    except ValueError:
        return False


def _check_status(error: HTTPError) -> KaggleSourceError:
    if error.code in (401, 403):
        return KaggleSourceError("provider_access_denied", "Kaggle denied public access. Download the file on Kaggle and import it locally.")
    if error.code == 404:
        return KaggleSourceError("provider_not_found", "Kaggle could not find that dataset, version, or file.")
    if error.code == 429:
        return KaggleSourceError("provider_rate_limited", "Kaggle is rate limiting requests. Try again later.")
    return _unavailable()


def download_kaggle_file(
    source: KaggleSource, target: BinaryIO, *, max_bytes: int, open_request: Callable | None = None,
) -> None:
    """Copy exact file bytes into private staging, without extracting archives."""
    open_url = open_request or build_opener(_NoRedirect()).open
    owner, slug = source.dataset_id.split("/")
    request = Request(_DOWNLOAD, data=json.dumps({
        "ownerSlug": owner, "datasetSlug": slug, "datasetVersionNumber": source.version, "fileName": source.file_path,
    }).encode(), headers={"Content-Type": "application/json", "User-Agent": "ModelForge/0.1", "Accept-Encoding": "identity"})
    deadline = monotonic() + (600 if max_bytes > _FILE_LIMIT else 30)
    try:
        try:
            response = open_url(request, timeout=8)
        except HTTPError as error:
            with error:
                location = error.headers.get("Location", "")
                if error.code not in _REDIRECT:
                    raise _check_status(error) from None
                if not _signed_storage_url(location):
                    raise _unavailable() from None
            # Do not forward the Kaggle request headers or body to signed storage.
            request = Request(location, headers={"User-Agent": "ModelForge/0.1", "Accept-Encoding": "identity"})
            response = open_url(request, timeout=8)
        with response:
            if response.status != 200:
                raise _unavailable()
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type in _ARCHIVES:
                raise _archive_returned()
            if (content_type in ("text/html", "application/xhtml+xml")
                    or response.headers.get("Content-Encoding", "").lower() not in ("", "identity")):
                raise _unavailable()
            declared = response.headers.get("Content-Length")
            if declared is not None and (not declared.isascii() or not declared.isdecimal() or len(declared) > 20):
                raise _unavailable()
            if declared is not None and int(declared) > max_bytes:
                raise KaggleSourceError("payload_too_large", f"Choose a Kaggle file no larger than {max_bytes} bytes.")
            read = getattr(response, "read1", response.read)
            prefix = bytearray()
            total = 0
            while True:
                if monotonic() >= deadline:
                    raise _unavailable()
                chunk = read(min(_CHUNK, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise KaggleSourceError("payload_too_large", f"Choose a Kaggle file no larger than {max_bytes} bytes.")
                if prefix is not None:
                    prefix.extend(chunk)
                    if len(prefix) < _PREFIX_BYTES:
                        continue
                    _check_prefix(prefix)
                    target.write(prefix)
                    prefix = None
                else:
                    target.write(chunk)
            if not total or declared is not None and int(declared) != total:
                raise _unavailable()
            if prefix is not None:
                _check_prefix(prefix)
                target.write(prefix)
    except HTTPError as error:
        with error:
            raise _check_status(error) from None
    except (URLError, HTTPException, OSError, ValueError):
        raise _unavailable() from None


def _check_prefix(prefix: bytes | bytearray) -> None:
    stripped = bytes(prefix).removeprefix(bytes.fromhex("efbbbf")).lstrip()
    if (stripped.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08", b"\x1f\x8b"))
            or prefix[257:263] in (b"ustar\x00", b"ustar ")):
        raise _archive_returned()
    if stripped.lower().startswith((b"<html", b"<!doctype html", b"<?xml")):
        raise _unavailable()


def download_source(dataset_id: str, version: int, file_path: str):
    """Return a public file and server-verified Kaggle source identity."""
    from .dataset_contracts import RemoteSourceProvenance
    from .dataset_import_api import DatasetImportError

    try:
        source = KaggleSource(dataset_id, version, file_path)
        if not _SLOTS.acquire(blocking=False):
            raise DatasetImportError("provider_rate_limited", "Other Kaggle downloads are running. Try again shortly.")
        try:
            with BytesIO() as target:
                download_kaggle_file(source, target, max_bytes=_FILE_LIMIT)
                payload = target.getvalue()
        finally:
            _SLOTS.release()
    except KaggleSourceError as error:
        code = "provider_unavailable" if error.code == "source_unavailable" else error.code
        raise DatasetImportError(code, str(error)) from None
    return source.filename, payload, RemoteSourceProvenance(
        provider="kaggle", dataset_id=source.dataset_id, revision=str(source.version), file_path=source.file_path,
    )


def download_jsonl(dataset_id: str, version: int, file_path: str, target: BinaryIO):
    from .dataset_contracts import RemoteSourceProvenance
    from .dataset_import_api import DatasetImportError
    from .hosted_jsonl import MAX_BYTES, supported

    try:
        source = KaggleSource(dataset_id, version, file_path)
        if not supported(source.filename):
            raise DatasetImportError("invalid_request", "Choose a supported JSONL file.")
        if not _SLOTS.acquire(blocking=False):
            raise DatasetImportError("provider_rate_limited", "Other Kaggle downloads are running. Try again shortly.")
        try:
            download_kaggle_file(source, target, max_bytes=MAX_BYTES)
        finally:
            _SLOTS.release()
    except KaggleSourceError as error:
        code = "provider_unavailable" if error.code == "source_unavailable" else error.code
        raise DatasetImportError(code, str(error)) from None
    return source.filename, RemoteSourceProvenance(
        provider="kaggle", dataset_id=source.dataset_id, revision=str(source.version), file_path=source.file_path,
    )
