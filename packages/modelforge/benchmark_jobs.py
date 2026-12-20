"""Durable, offline public benchmark jobs. Browser requests never supply paths or code."""
import json
import os
import sqlite3
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .benchmark_canary import CaseEvidence, _publish, load_cases
from .benchmark_canary_errors import CanaryRefused


def save(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


class Stop(Exception):
    pass


class Journal:
    def __init__(self, folder):
        self.folder = folder
        self.db = sqlite3.connect(folder / "progress.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS evidence (leg TEXT, id TEXT, value TEXT, PRIMARY KEY(leg,id))")
        self.db.execute("CREATE TABLE IF NOT EXISTS pin (id INTEGER PRIMARY KEY CHECK(id=1), sha TEXT NOT NULL)")

    def bind(self, sha, leg):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO pin VALUES(1,?)", (sha,))
            if self.db.execute("SELECT sha FROM pin WHERE id=1").fetchone()[0] != sha:
                raise CanaryRefused("Cannot resume: the measured benchmark, model or execution environment changed.")
        def checkpoint(case, evidence):
            if (self.folder / "stop").exists():
                raise Stop()
            if evidence is None:
                row = self.db.execute("SELECT value FROM evidence WHERE leg=? AND id=?", (leg, case.key)).fetchone()
                if not row:
                    return None
                restored = CaseEvidence.model_validate_json(row[0])
                if restored.input_sha256 != case.input_sha256 or restored.key != case.key or restored.state != "scored":
                    raise CanaryRefused("Saved case does not match the pinned input.")
                return restored
            with self.db:
                self.db.execute("INSERT INTO evidence VALUES(?,?,?)", (leg, case.key, evidence.model_dump_json()))
        return checkpoint


def main(folder, arc, ifeval, lock):
    from .benchmark_canary_worker import worker
    job = json.loads((folder / "spec.json").read_text())
    journal = Journal(folder)
    try:
        cases = load_cases(arc, ifeval, tasks=job["tasks"], full=job["scope"] == "full")
        result = worker(cases, folder / "adapter.zip", lock, run=True, journal=journal)
        if (folder / "stop").exists():
            raise Stop()
        _publish(folder / "report.json", result)
    except Stop:
        save(folder / "end.json", {"status":"paused", "message":"Paused; completed cases were saved."})
    except CanaryRefused as e:
        save(folder / "end.json", {"status":"failed","message":str(e)})
    except Exception:
        save(folder / "end.json", {"status":"failed","message":"The worker failed before publishing a report. Check the pinned environment, disk space and inputs."})
    finally:
        journal.db.close()


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
