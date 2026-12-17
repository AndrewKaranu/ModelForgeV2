"""Browser acceptance fixture. Only the outbound Kaggle call is replaced."""

from email.message import Message
from io import BytesIO
from urllib.error import HTTPError

from modelforge.api import local_app
from modelforge import kaggle_source


_real_download = kaggle_source.download_kaggle_file


def fixture_download(source, target, *, max_bytes):
    assert (source.dataset_id, source.version) == ("example/brief-qa", 3)

    def public_reply(request, *, timeout):
        headers = Message()
        if source.file_path == "files/missing.csv":
            raise HTTPError("https://www.kaggle.com/", 404, "fixture", headers, BytesIO())
        if source.file_path == "files/archived.csv":
            # An archive wrapped by Kaggle may arrive as generic binary rather than as an explicit ZIP.
            body, mime = b"PK\x03\x04fixture archive", "application/octet-stream"
        else:
            assert source.file_path == "files/train.csv"
            body, mime = b"question,answer\nWhere,Here\nMissing,\n", "text/csv"
        response = BytesIO(body)
        headers["Content-Type"] = mime
        headers["Content-Length"] = str(len(body))
        response.headers, response.status = headers, 200
        return response

    _real_download(source, target, max_bytes=max_bytes, open_request=public_reply)


def app():
    kaggle_source.download_kaggle_file = fixture_download
    return local_app()
