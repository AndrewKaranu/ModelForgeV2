"""Export MF-004a's runs through the API, without any model output.

    python3 -I collect.py ORIGIN FOLDER

It only reads from the API. Each run gets FOLDER/LABEL.json and FOLDER/LABEL.events.jsonl. In evaluation
reports, every output is replaced by its SHA-256. The run still records the full report's checksum, so a
private copy can be matched to it.
"""

import json
import re
import sys
import urllib.error
import urllib.request
from hashlib import sha256
from pathlib import Path


def main(origin, folder):
    def get(path):
        with urllib.request.urlopen(f"{origin}/api{path}", timeout=60) as response:
            return json.loads(response.read())

    def offsets(path, name):
        found, offset = [], 0
        while offset is not None:
            page = get(f"{path}?offset={offset}&limit=100")
            found += page[name]
            offset = page["next_offset"]
        return found

    def events(run_id):
        found, more = [], True
        while more:
            page = get(f"/runs/{run_id}/events?after={len(found)}&limit=100")
            found += page["events"]
            more = page["has_more"]
        return found

    folder.mkdir(parents=True)
    for run in offsets("/runs", "runs"):
        path, request = f"/runs/{run['run_id']}", run["request"]
        label = request["output_label"] if run["kind"] == "eval" else request["sft"]["output_label"]
        if not re.fullmatch(r"[a-z-]+", label) or (folder / f"{label}.json").exists():
            raise SystemExit("Every run needs its own simple label")
        saved = {"run": run, "attempts": offsets(f"{path}/attempts", "attempts"),
                 "checkpoints": offsets(f"{path}/checkpoints", "checkpoints")}
        for attempt in saved["attempts"]:
            try:
                saved[f"preflight-{attempt['number']}"] = get(f"{path}/attempts/{attempt['attempt_id']}/preflight")
            except urllib.error.HTTPError as error:
                # An attempt that stopped before its checks finished has no report. Nothing else is expected.
                if error.code != 404:
                    raise
        if run["artifact"] is not None:
            artifact = get(f"{path}/artifact")
            for result in artifact.get("results", ()):
                result["output_sha256"] = sha256(result.pop("output").encode()).hexdigest()
            saved["report" if artifact["kind"] == "eval_report" else "model"] = artifact
        (folder / f"{label}.json").write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
        (folder / f"{label}.events.jsonl").write_text(
            "".join(json.dumps(event, sort_keys=True) + "\n" for event in events(run["run_id"])))
        print(label, run["state"], len(saved["attempts"]))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
