"""G0: list every file, folder, and link in a folder, without changing anything.

    python3 -I folder_manifest.py FOLDER > LIST

Each line has the type, path, size or link target, and SHA-256. Keep the list private, because
link targets can include local paths.
"""

import hashlib
import os
import stat
import sys

root, rows = os.path.abspath(sys.argv[1]), []
for base, folders, names in os.walk(root, followlinks=False):
    for name in folders + names:
        path = os.path.join(base, name)
        info, relative = os.lstat(path), os.path.relpath(path, root)
        if stat.S_ISLNK(info.st_mode):
            rows.append((relative, "link", os.readlink(path), ""))
        elif stat.S_ISDIR(info.st_mode):
            rows.append((relative, "folder", "", ""))
        elif stat.S_ISREG(info.st_mode):
            with open(path, "rb") as stream:
                rows.append((relative, "file", str(info.st_size), hashlib.file_digest(stream, "sha256").hexdigest()))
        else:
            rows.append((relative, "other", oct(info.st_mode), ""))
for relative, kind, size, digest in sorted(rows):
    print(kind, relative, size, digest, sep="\t")
