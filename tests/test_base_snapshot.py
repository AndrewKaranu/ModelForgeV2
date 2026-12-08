"""Finding the pinned base model, using a stand-in for the Hugging Face download."""

import json
import os
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase, skipIf
from unittest.mock import patch

from modelforge.base_snapshot import BaseModelUnavailableError, download_base_snapshot, find_base_snapshot
from modelforge.chat_rendering import RecipeRefusedError
from modelforge.training_contracts import ModelRecipe, ResolvedSftConfig

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ModelRecipe.model_validate_json(
    (ROOT / "runtimes/unsloth/recipes/llama-3.2-1b-instruct-qlora.json").read_text())
V1_RECIPE = ResolvedSftConfig.model_validate_json(
    (ROOT / "docs/tasks/evidence/mf-003a/resolved-config.json").read_text()).recipe
PINNED = RECIPE.base_model.revision
OTHER = "0" * 40
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")


class BaseSnapshotTests(TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory())).resolve() / "hub"
        self.repository = self.cache / "models--unsloth--Llama-3.2-1B-Instruct-bnb-4bit"
        self.calls = []

    def add(self, revision, files=FILES, repository=None):
        folder = (repository or self.repository) / "snapshots" / revision
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_text("{}")
        return folder

    def returns(self, folder):
        def download(**arguments):
            self.calls.append(arguments)
            return str(folder)

        return download

    def assert_unavailable(self, download, message):
        for find in (download_base_snapshot, find_base_snapshot):
            with self.subTest(find=find.__name__), self.assertRaisesRegex(BaseModelUnavailableError, message) as raised:
                find(RECIPE, download=download)
            error = raised.exception.error
            self.assertEqual((error.code, error.retryable), ("base_model_unavailable", True))
            shown = error.message + "".join(traceback.format_exception_only(raised.exception))
            self.assertNotIn(str(self.cache), shown)

    def test_only_the_pinned_revision_is_requested(self):
        # `main` points to another complete revision, which must never be used.
        self.add(OTHER)
        (self.repository / "refs").mkdir()
        (self.repository / "refs" / "main").write_text(OTHER)
        pinned = self.add(PINNED)
        for find, offline in ((download_base_snapshot, False), (find_base_snapshot, True)):
            self.calls.clear()
            self.assertEqual(find(RECIPE, download=self.returns(pinned)), pinned)
            (call,) = self.calls
            self.assertEqual(
                (call["repo_id"], call["revision"], call["local_files_only"], call["token"]),
                (RECIPE.base_model.repo_id, PINNED, offline, False))
            self.assertFalse({"*.bin", "*.pt", "*.py", "*"} & set(call["allow_patterns"]))

    def test_another_revision_or_repository_is_refused(self):
        other = self.add(OTHER)
        elsewhere = self.add(PINNED, repository=self.cache / "models--someone--else")
        loose = self.cache / PINNED
        loose.mkdir()
        for name, folder in (("revision", other), ("repository", elsewhere), ("folder", loose)):
            with self.subTest(wrong=name):
                self.assert_unavailable(self.returns(folder), "aren't unsloth/")

    @skipIf(os.name == "nt", "Creating links needs extra rights on Windows")
    def test_a_link_to_another_revision_is_refused_but_linked_files_are_allowed(self):
        other = self.add(OTHER)
        link = self.repository / "snapshots" / PINNED
        link.symlink_to(other, target_is_directory=True)
        self.assert_unavailable(self.returns(link), "aren't unsloth/")

        # Hugging Face stores file contents separately and links to them.
        link.unlink()
        pinned = self.add(PINNED, files=FILES[:-1])
        blob = self.repository / "blobs" / "weights"
        (pinned / "model.safetensors").symlink_to(blob)
        self.assert_unavailable(self.returns(pinned), "incomplete")
        blob.parent.mkdir()
        blob.write_text("weights")
        self.assertEqual(find_base_snapshot(RECIPE, download=self.returns(pinned)), pinned)

    def test_incomplete_downloads_are_refused(self):
        # A tokenizer config without tokenizer.json looks complete, but can't be loaded.
        for missing in FILES:
            with self.subTest(missing=missing), TemporaryDirectory() as root:
                folder = self.add(PINNED, files=set(FILES) - {missing},
                                  repository=Path(root).resolve() / self.repository.name)
                self.assert_unavailable(self.returns(folder), "incomplete")

    def test_every_indexed_weight_file_must_exist(self):
        folder = self.add(PINNED, files=(*FILES[:-1], "a.safetensors"))
        index = folder / "model.safetensors.index.json"
        for content in (
            json.dumps({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}),
            json.dumps({"weight_map": {}}), json.dumps({}), json.dumps([]), "not json",
            json.dumps({"weight_map": {"x": 1}}), json.dumps({"weight_map": {"x": "../../outside.safetensors"}}),
        ):
            index.write_text(content)
            with self.subTest(index=content):
                self.assert_unavailable(self.returns(folder), "incomplete")
        index.write_text(json.dumps({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}))
        (folder / "b.safetensors").write_text("weights")
        self.assertEqual(find_base_snapshot(RECIPE, download=self.returns(folder)), folder)

    def test_download_errors_are_typed_and_hide_their_details(self):
        def fail(**arguments):
            raise OSError(f"hf_secret at {self.cache}")

        for download, name in ((fail, "error"), (self.returns(self.cache / "missing"), "missing folder")):
            with self.subTest(name):
                self.assert_unavailable(download, "Couldn't get unsloth/")
        with self.assertRaises(BaseModelUnavailableError) as raised:
            find_base_snapshot(RECIPE, download=fail)
        self.assertNotIn("hf_secret", "".join(traceback.format_exception(raised.exception)))

    def test_unusable_recipes_are_refused_before_any_download(self):
        split = RECIPE.model_copy(update={"tokenizer_revision": OTHER})
        for recipe in (V1_RECIPE, split):
            for find in (download_base_snapshot, find_base_snapshot):
                with self.subTest(version=recipe.recipe_version, find=find.__name__):
                    with self.assertRaises(RecipeRefusedError):
                        find(recipe, download=self.returns(self.cache))
        self.assertEqual(self.calls, [])

    def test_hugging_face_is_imported_only_when_needed(self):
        pinned, hub = self.add(PINNED), ModuleType("huggingface_hub")
        hub.snapshot_download = self.returns(pinned)
        hub.constants = type("Constants", (), {"HF_HUB_OFFLINE": True})
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            self.assertEqual(find_base_snapshot(RECIPE), pinned)
            self.assertEqual(download_base_snapshot(RECIPE), pinned)
            hub.constants.HF_HUB_OFFLINE = False
            self.assertEqual(download_base_snapshot(RECIPE), pinned)
        self.assertEqual([call["local_files_only"] for call in self.calls], [True, True, False])
        self.assertEqual(self.calls[0]["revision"], PINNED)
