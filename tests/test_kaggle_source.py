import io
import json
from email.message import Message
from unittest import TestCase
from urllib.error import HTTPError

from modelforge.kaggle_source import KaggleSource, KaggleSourceError, download_kaggle_file

_SOURCE = KaggleSource("https://www.kaggle.com/datasets/bricevergnou/spotify-recommendation/", 1, "data.csv")
_CSV = b"question,answer\nWhere,Here\n"
_SIGNED = "https://storage.googleapis.com:443/kagglesdsdata/datasets/1/2/data.csv?signature=fixture"


class _Response(io.BytesIO):
    def __init__(self, body, *, status=200, **headers):
        super().__init__(body)
        self.headers = Message()
        self.status = status
        for name, value in headers.items():
            self.headers[name.replace("_", "-")] = str(value)


def _http(code, location=None):
    headers = Message()
    if location is not None:
        headers["Location"] = location
    return HTTPError("https://www.kaggle.com/", code, "fixture", headers, io.BytesIO())


class KaggleSourceTests(TestCase):
    def test_validates_dataset_version_and_file(self):
        self.assertEqual(_SOURCE.dataset_id, "bricevergnou/spotify-recommendation")
        for dataset, version, file in [
            ("https://other.example/datasets/owner/data", 1, "a.csv"),
            ("https://www.kaggle.com@other.example/datasets/owner/data", 1, "a.csv"),
            ("https://www.kaggle.com/datasets/owner/data?x=1", 1, "a.csv"),
            ("https://[", 1, "a.csv"), ("owner/data", 0, "a.csv"), ("owner/data", True, "a.csv"),
            ("owner/data", 1, "x/../a.csv"), ("owner/data", 1, "/a.csv"),
            ("owner/data", 1, "x" + chr(92) + "a.csv"), ("owner/data", 1, "installer.py"),
        ]:
            with self.subTest(dataset=dataset, version=version, file=file):
                with self.assertRaises(KaggleSourceError):
                    KaggleSource(dataset, version, file)

    def test_https_scheme_is_case_insensitive_without_relaxing_host_or_path(self):
        source = KaggleSource("HTTPS://WWW.KAGGLE.COM/datasets/Owner/Data/", 1, "a.csv")
        self.assertEqual(source.dataset_id, "owner/data")
        for address in ("HTTP://www.kaggle.com/datasets/owner/data", "hTtPs://www.kaggle.com.example/datasets/owner/data",
                        "hTtPs://www.kaggle.com/datasets/owner/data#fragment"):
            with self.subTest(address=address), self.assertRaises(KaggleSourceError):
                KaggleSource(address, 1, "a.csv")

    def test_downloads_pinned_single_file_without_forwarding_body(self):
        calls = []

        def open_request(request, *, timeout):
            calls.append(request)
            self.assertLessEqual(timeout, 8)
            if len(calls) == 1:
                raise _http(302, _SIGNED)
            return _Response(_CSV, Content_Type="text/csv", Content_Length=len(_CSV))

        target = io.BytesIO()
        download_kaggle_file(_SOURCE, target, max_bytes=128, open_request=open_request)
        self.assertEqual(target.getvalue(), _CSV)
        self.assertEqual(calls[0].get_method(), "POST")
        self.assertEqual(json.loads(calls[0].data), {
            "ownerSlug": "bricevergnou", "datasetSlug": "spotify-recommendation",
            "datasetVersionNumber": 1, "fileName": "data.csv",
        })
        self.assertTrue(calls[0].full_url.startswith("https://www.kaggle.com/api/v1/"))
        self.assertEqual(calls[1].full_url, _SIGNED)
        self.assertEqual(calls[1].get_method(), "GET")
        self.assertIsNone(calls[1].data)
        self.assertFalse(calls[1].has_header("Authorization"))

    def test_refuses_unexpected_redirects(self):
        for url in ("https://other.example/download", "http://storage.googleapis.com/kagglesdsdata/datasets/a?x=1",
                    "https://storage.googleapis.com/different-bucket/datasets/a?x=1"):
            calls = []

            def open_request(request, *, timeout):
                calls.append(request)
                raise _http(302, url)

            with self.assertRaises(KaggleSourceError) as error:
                download_kaggle_file(_SOURCE, io.BytesIO(), max_bytes=128, open_request=open_request)
            self.assertEqual(len(calls), 1)
            self.assertEqual(error.exception.code, "source_unavailable")
            self.assertNotIn(url, str(error.exception))

    def test_caps_declared_and_streamed_bytes(self):
        for headers in ({"Content_Length": len(_CSV)}, {}):
            with self.assertRaises(KaggleSourceError) as error:
                download_kaggle_file(_SOURCE, io.BytesIO(), max_bytes=8,
                                     open_request=lambda request, timeout: _Response(_CSV, **headers))
            self.assertEqual(error.exception.code, "payload_too_large")

    def test_archive_error_is_actionable_and_never_writes_archive_bytes(self):
        tar = bytes(257) + b"ustar\x00" + bytes(249)
        for response in (
            _Response(b"PK\x03\x04" + b"data.csv.zip", Content_Type="application/octet-stream"),
            _Response(b"PK\x05\x06", Content_Type="application/zip; charset=binary"),
            _Response(b"\x1f\x8b" + b"compressed", Content_Type="application/octet-stream"),
            _Response(tar, Content_Type="application/octet-stream"),
        ):
            with self.subTest(content_type=response.headers["Content-Type"]):
                stream = io.BytesIO()
                with self.assertRaisesRegex(KaggleSourceError, "archive.*local import") as error:
                    download_kaggle_file(_SOURCE, stream, max_bytes=2048, open_request=lambda request, timeout: response)
                self.assertEqual(error.exception.code, "source_unavailable")
                self.assertEqual(stream.getvalue(), b"")

    def test_rejects_html_and_partial_content(self):
        for response in (_Response(b"<!DOCTYPE html>"),
                         _Response(_CSV, status=206), _Response(_CSV, Content_Length=len(_CSV) + 1)):
            with self.assertRaises(KaggleSourceError):
                download_kaggle_file(_SOURCE, io.BytesIO(), max_bytes=128,
                                     open_request=lambda request, timeout: response)

    def test_unexpected_pages_and_encoded_responses_keep_generic_error(self):
        for reply in (_Response(b"<!DOCTYPE html>"), _Response(_CSV, Content_Encoding="gzip")):
            with self.subTest(reply=reply), self.assertRaisesRegex(KaggleSourceError, "usable public dataset file") as error:
                download_kaggle_file(_SOURCE, io.BytesIO(), max_bytes=128, open_request=lambda request, timeout: reply)
            self.assertNotIn("archive", str(error.exception))
