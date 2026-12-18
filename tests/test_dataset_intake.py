"""Offline integration coverage: inspect → map → validate → publish → reopen."""

import csv
import io
import json
import os
import time
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from local_client import TestClient

from modelforge.api import local_app
from modelforge.dataset_contracts import ArtifactRef


IMPORTS = "/api/datasets/imports"


class MappedImportTests(TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELFORGE_DATA_DIR": root, "MODELFORGE_WEB_DIST": ""}))

    def inspect(self, client, raw, filename="no-extension"):
        return client.post(f"{IMPORTS}/inspect", files={"file": (filename, raw)})

    def stage(self, client, raw, mapping):
        response = client.post(IMPORTS, files={"file": ("source", raw)}, data={"mapping": json.dumps(mapping)})
        self.assertEqual(response.status_code, 202, response.text)
        return f"{IMPORTS}/{response.json()['import_id']}"

    def finished(self, client, path):
        for _ in range(250):
            data = client.get(path).json()
            if data["state"] != "validating":
                return data
            time.sleep(0.02)
        self.fail("Validation timed out")

    def ready(self, client, path):
        data = self.finished(client, path)
        self.assertEqual(data["state"], "ready", data)
        return data

    def test_dolly_json_array_preserves_source_and_mapping_after_restart(self):
        raw = json.dumps([
            {"instruction": "Q", "context": "C", "response": "A", "category": "metadata"},
            {"instruction": "Q2", "response": "Yes"},
            {"instruction": "Q3", "context": None, "response": ""},
        ]).encode()
        plan = dict(container="json_array", prompt="instruction", context="context", response="response")
        app = local_app()
        with patch.object(app.state.dataset_imports, "_complete_validation"), TestClient(app) as client:
            self.assertEqual(self.inspect(client, raw).json(), {
                "container": "json_array", "columns": ["instruction", "context", "response", "category"],
            })
            path = self.stage(client, raw, plan)
        with TestClient(local_app()) as client:
            ready = self.ready(client, path)
            self.assertEqual(ready["validation"], dict(total_rows=3, accepted_rows=2, rejected_rows=1))
            self.assertEqual(ready["source"]["artifact"], ArtifactRef.from_bytes(raw).model_dump())
            preview = client.get(path + "/rows").json()["rows"]
            self.assertEqual(preview[0]["row"]["messages"][0]["content"], "Q\n\nC")
            self.assertEqual(preview[1]["row"]["messages"][0]["content"], "Q2")
            self.assertIn("response", preview[2]["row"]["issues"][0]["message"])
            payload = {"name": "Mapped"}
            def publish(key):
                return client.post(path + "/publish", headers={"Idempotency-Key": key}, json=payload)
            self.assertEqual(publish("needs-confirmation").status_code, 409)
            payload["allow_excluded_rows"] = True
            response = publish("confirmed")
            self.assertEqual(response.status_code, 201, response.text)
            manifest = response.json()
            url = f"/api/datasets/{manifest['dataset_id']}/versions/{manifest['version_id']}"
        with TestClient(local_app()) as client:
            reopened = client.get(url).json()
            self.assertEqual(reopened, manifest)
            source = reopened["sources"][0]
            self.assertEqual({k: v for k, v in source["mapping"].items() if v}, plan)
            with client.app.state.dataset_imports.store.artifacts.open(ArtifactRef.model_validate(source["artifact"])) as file:
                self.assertEqual(file.read(), raw)
            self.assertEqual(client.get(url + "/rows").json()["rows"], [r["row"] for r in preview[:2]])

    def test_tables_preserve_start_lines_and_reject_missing_or_extra_cells(self):
        with TestClient(local_app()) as client:
            for container, delimiter in (("csv", ","), ("tsv", "\t")):
                with self.subTest(container=container):
                    raw = ('\ufeffask|say|sys\r\n"part 1\npart 2"|answer|brief\r\nblank||\r\nextra|a|b|c\r\n'
                           .replace("|", delimiter).encode())
                    self.assertEqual(self.inspect(client, raw).json()["container"], container)
                    path = self.stage(client, raw, dict(container=container, prompt="ask", response="say", system="sys"))
                    self.assertEqual(self.ready(client, path)["validation"]["rejected_rows"], 2)
                    rows = client.get(path + "/rows").json()["rows"]
                    self.assertEqual([r["row"]["source"]["line_number"] for r in rows], [2, 4, 5])
                    self.assertEqual([m["content"] for m in rows[0]["row"]["messages"]], ["brief", "part 1\npart 2", "answer"])
                    self.assertIn("Expected 3 columns", rows[2]["row"]["issues"][0]["message"])

    def test_sharegpt_and_openai_messages_use_canonical_validation(self):
        rows = [
            {"turns": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]},
            {"turns": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]},
            {"turns": [{"from": "human", "value": "Missing answer"}]},
        ]
        raw = ("\n".join(map(json.dumps, rows)) + '\n{"turns":[],"turns":[]}').encode()
        with TestClient(local_app()) as client:
            self.assertEqual(self.inspect(client, raw).json(), {"container": "jsonl", "columns": ["turns"]})
            path = self.stage(client, raw, dict(container="jsonl", messages="turns"))
            self.assertEqual(self.ready(client, path)["validation"]["accepted_rows"], 2)
            preview = client.get(path + "/rows").json()["rows"]
            self.assertEqual([m["role"] for m in preview[0]["row"]["messages"]], ["user", "assistant"])
            self.assertEqual(preview[2]["row"]["issues"][0]["code"], "missing_assistant_response")
            self.assertIn("unique keys", preview[3]["row"]["issues"][0]["message"])

    def test_bad_structure_or_ambiguous_mapping_is_not_guessed(self):
        with TestClient(local_app()) as client:
            for raw in (b"x,x\na,b", b"a,b\n\"open,b", b'[]', b"\xff", b'[{"x":0,"x":1}]'):
                self.assertEqual(self.inspect(client, raw).status_code, 422)
            for plan in (dict(prompt="x", response="x"), dict(messages="x", prompt="x"), dict(prompt="x")):
                response = client.post(IMPORTS, files={"file": ("x", b"a,b\n1,2")},
                                       data={"mapping": json.dumps(dict(container="csv", **plan))})
                self.assertEqual(response.status_code, 422)
            client.app.state.dataset_imports.max_upload_bytes = 2
            self.assertEqual(self.inspect(client, b"too large").status_code, 413)

    def test_tabular_optional_tools_accept_blank_but_validate_populated_cells(self):
        plain = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        tools = [{"name": "lookup", "parameters": {"type": "object"}}]
        chat = [
            {"role": "user", "content": "Find a record."},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "name": "lookup", "arguments": {"id": 3}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Found"},
            {"role": "assistant", "content": "I found it."},
        ]
        with TestClient(local_app()) as client:
            for container, delimiter in (("csv", ","), ("tsv", "\t")):
                with self.subTest(container=container):
                    stream = io.StringIO(newline="")
                    writer = csv.writer(stream, delimiter=delimiter)
                    writer.writerow(["conversations", "tools"])
                    for empty in (None, "", " \t ", "[]"):
                        writer.writerow([json.dumps(plain), empty])
                    writer.writerow([json.dumps(chat), json.dumps(tools)])
                    writer.writerow([json.dumps(plain), "{not usable}"])
                    writer.writerow([json.dumps(plain)])  # a missing cell is not the same as a blank one
                    raw = stream.getvalue().encode()
                    self.assertEqual(self.inspect(client, raw).json(), {
                        "container": container, "columns": ["conversations", "tools"],
                    })
                    path = self.stage(client, raw, dict(container=container, messages="conversations"))
                    status = self.ready(client, path)
                    self.assertEqual(status["validation"], {"total_rows": 7, "accepted_rows": 5, "rejected_rows": 2})
                    rows = client.get(path + "/rows").json()["rows"]
                    self.assertEqual([r["row"]["tools"] for r in rows[:4]], [[], [], [], []])
                    self.assertEqual(rows[4]["row"]["tools"][0]["name"], "lookup")
                    self.assertEqual(rows[4]["row"]["messages"][1]["tool_calls"][0]["arguments"], {"id": 3})
                    self.assertEqual(rows[4]["row"]["messages"][2]["tool_call_id"], "call_1")
                    self.assertIn("valid JSON arrays", rows[5]["row"]["issues"][0]["message"])
                    self.assertIn("Expected 2 columns, found 1", rows[6]["row"]["issues"][0]["message"])
            raw = json.dumps({"chat": plain, "tools": None}).encode()
            path = self.stage(client, raw, dict(container="jsonl", messages="chat"))
            self.assertEqual(self.ready(client, path)["validation"]["accepted_rows"], 1)

    def test_single_column_and_multiline_header_use_actual_table_fields(self):
        plain = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        with TestClient(local_app()) as client:
            for container, delimiter in (("csv", ","), ("tsv", "\t")):
                with self.subTest(container=container):
                    for header, filename in ((["conversations"], f"single.{container}"),
                                             (["conversation\r\n history", "unused"], "no-extension")):
                        table = io.StringIO(newline="")
                        writer = csv.writer(table, delimiter=delimiter)
                        writer.writerow(header)
                        writer.writerow([json.dumps(plain), *("notes" for _ in header[1:])])
                        raw = table.getvalue().encode()
                        self.assertEqual(self.inspect(client, raw, filename).json(), {
                            "container": container, "columns": header,
                        })
                        path = self.stage(client, raw, dict(container=container, messages=header[0]))
                        self.assertEqual(self.ready(client, path)["validation"]["accepted_rows"], 1)

            no_data = self.inspect(client, b"question,answer\r\n")
            self.assertEqual(no_data.status_code, 422)
            self.assertIn("column headers but no data rows", no_data.json()["message"])
            header_only_with_name = self.inspect(client, b"conversations", "empty.csv")
            self.assertIn("no data rows", header_only_with_name.json()["message"])
            # Delimiters in genuinely ambiguous unquoted headers are not guessed.
            ambiguous = b"a,b\tc\n1,2\t3\n"
            self.assertEqual(self.inspect(client, ambiguous).status_code, 422)
            self.assertEqual(self.inspect(client, ambiguous, "named.tsv").json()["columns"], ["a,b", "c"])

    def test_array_rejection_preserves_original_item_text(self):
        # Embed a literal JSON escape so normalization would change the rejected preview.
        rejected = '{\r\n  "question" : "' + chr(92) + 'u2603 ; [",\r\n  "answer": ""  }'
        raw = ('[ {"question":"Q","answer":"A"},  ' + rejected + '\r\n ]').encode()
        with TestClient(local_app()) as client:
            path = self.stage(client, raw, dict(container="json_array", prompt="question", response="answer"))
            self.assertEqual(self.ready(client, path)["validation"]["rejected_rows"], 1)
            rows = client.get(path + "/rows").json()["rows"]
            self.assertEqual(rows[1]["row"]["raw_text"], rejected)
            self.assertEqual(rows[1]["row"]["source"]["line_number"], 2)

    def test_inspection_limit_and_malformed_tail_do_not_allow_partial_publication(self):
        plan = dict(container="json_array", prompt="question", response="answer")
        hundred = ",".join('{"question":"Q","answer":"A"}' for _ in range(100))
        raw = (f'[{hundred},{{"late_field": "outside preview"}}]').encode()
        with TestClient(local_app()) as client:
            self.assertEqual(self.inspect(client, raw).json()["columns"], ["question", "answer"])
            for bad in ("garbage", '{"question":0,"question":1}', '{"question":1e3000}', "{}] trailing", "]"):
                with self.subTest(bad=bad):
                    malformed = f"[{hundred},{bad}".encode()
                    self.assertEqual(self.inspect(client, malformed).status_code, 200)
                    path = self.stage(client, malformed, plan)
                    self.assertEqual(self.finished(client, path)["state"], "failed")
                    refused = client.post(path + "/publish", headers={"Idempotency-Key": "partial-refused"},
                                          json={"name": "No partial dataset", "allow_excluded_rows": True})
                    self.assertEqual(refused.status_code, 409, refused.text)
            self.assertEqual(client.get("/api/datasets").json()["datasets"], [])

    def test_bounds_cover_large_arrays_and_column_count(self):
        with TestClient(local_app()) as client:
            over_columns = json.dumps({f"x{i}": "" for i in range(129)}).encode()
            self.assertIn("128 columns", self.inspect(client, over_columns).json()["message"])
            wide_table = (",".join(f"x{i}" for i in range(129)) + "\n" + ",".join("a" for _ in range(129))).encode()
            self.assertIn("128 columns", self.inspect(client, wide_table).json()["message"])
            large = b'[{"key":"' + b"x" * (8 * 1024 * 1024) + b'"}]'
            response = self.inspect(client, large)
            self.assertEqual(response.status_code, 422)
            self.assertIn("8 MiB", response.json()["message"])

    def test_split_members_inherit_mapping_and_keep_original_artifact(self):
        with TestClient(local_app()) as client:
            raw = ("ask,reply\n" + "".join(f"q{i},a{i}\n" for i in range(100))).encode()
            path = self.stage(client, raw, dict(container="csv", prompt="ask", response="reply"))
            self.assertEqual(self.ready(client, path)["validation"]["accepted_rows"], 100)
            parent = client.post(path + "/publish", headers={"Idempotency-Key": "mapped"}, json={"name": "CSV"}).json()
            self.assertEqual(parent["schema_version"], 3)
            splits = f"/api/datasets/{parent['dataset_id']}/versions/{parent['version_id']}/splits"
            settings = {"seed": 17, "balance_test_kinds": False}
            preview = client.post(splits + "/preview", json=settings).json()
            committed = client.post(splits, headers={"Idempotency-Key": "split"},
                                    json={**settings, "plan_sha256": preview["plan_sha256"]})
            self.assertEqual(committed.status_code, 201, committed.text)
            for role in ("train", "validation", "test"):
                ref = committed.json()[role]
                member = client.get(f"/api/datasets/{ref['dataset_id']}/versions/{ref['version_id']}").json()
                self.assertEqual(member["schema_version"], 3)
                self.assertEqual(member["sources"], parent["sources"])
                self.assertEqual(member["derivation"]["role"], role)
