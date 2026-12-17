"""Browser acceptance fixture. Only the outbound Kaggle call is replaced."""

from modelforge.api import local_app
from modelforge import kaggle_source


def fixture_download(source, target, *, max_bytes):
    assert (source.dataset_id, source.version, source.file_path) == ("example/brief-qa", 3, "files/train.csv")
    assert max_bytes > 30
    target.write(b"question,answer\nWhere,Here\nMissing,\n")


def app():
    kaggle_source.download_kaggle_file = fixture_download
    return local_app()
