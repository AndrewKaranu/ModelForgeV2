"""Resource bounds for staging immutable hosted single-file JSONL sources."""
import shutil
from threading import BoundedSemaphore

MAX_BYTES = 512 * 1024 * 1024
MAX_LINE = 1024 * 1024
SLOTS = BoundedSemaphore(2)


def supported(filename: str) -> bool:
    return filename.lower().endswith((".jsonl", ".ndjson"))


class DiskBudgetWriter:
    """Leave room for the immutable copy on this same volume and a 64 MiB reserve."""
    def __init__(self, stream, directory):
        self.stream = stream
        self.directory = directory
        self.written = 0
        self.next_check = 0

    def write(self, chunk):
        from .dataset_import_api import DatasetImportError

        end = self.written + len(chunk)
        if end > MAX_BYTES:
            raise DatasetImportError("payload_too_large", "Hosted JSONL exceeds 512 MiB.")
        if end >= self.next_check:
            if shutil.disk_usage(self.directory).free < end + 80 * 1024 * 1024:
                raise DatasetImportError("save_failed", "Not enough free disk space on the ModelForge host to stage this file.")
            self.next_check = end + 8 * 1024 * 1024
        try:
            n = self.stream.write(chunk)
        except OSError:
            raise DatasetImportError("save_failed", "The downloaded file could not be written. Check local storage.") from None
        self.written += n
        return n


def check_lines(stream):
    """Reject oversized records before any text decoder or parser reads a line."""
    from .dataset_import_api import DatasetImportError

    stream.seek(0)
    first = True
    while line := stream.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            raise DatasetImportError("payload_too_large", "Hosted JSONL records must be at most 1 MiB each.")
        if first:
            content = line.removeprefix(b"\xef\xbb\xbf").lstrip()
            if content:
                if not content.startswith(b"{"):
                    raise DatasetImportError("invalid_request", "Choose a JSONL file containing one object per line.")
                first = False
    stream.seek(0)
