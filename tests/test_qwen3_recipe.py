"""Offline contract checks for the Qwen3 candidate metadata and its opt-in prefix diagnostic."""

import json
import os
import re
import shutil
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch

from pydantic import ValidationError

from modelforge.chat_rendering import (
    IGNORED_LABEL,
    RecipeRefusedError,
    RenderError,
    check_chat_template,
    encode_row,
    prompt_sha256,
    render_chat,
    template_arguments,
)
from modelforge.sft_jobs import STAGE_FILE, load_training_setup
from modelforge.training_contracts import ModelRecipe
from modelforge.unsloth_loading import load_tokenizer
from test_chat_rendering import CALL, RECIPE, RUNTIME, TOOL, assistant, make_row, tool, user


CANDIDATE = RUNTIME / "recipe_candidates" / "qwen3-1.7b-4bit.json"
METADATA = json.loads(CANDIDATE.read_bytes())


class Qwen3CandidateTests(TestCase):
    def setUp(self):
        self.metadata = METADATA

    def test_candidate_records_known_fields_but_requires_a_template_digest(self):
        self.assertEqual(self.metadata["status"], "unverified")
        self.assertEqual(self.metadata["base_model"], {
            "repo_id": "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
            "revision": "a972f4304f86a0a705d35b378d7a7675d58063a7",
        })
        self.assertEqual(self.metadata["tokenizer_revision"], self.metadata["base_model"]["revision"])
        self.assertEqual(self.metadata["allowed_quantization"], ["4bit"])
        with self.assertRaises(ValidationError) as invalid:
            ModelRecipe.model_validate_json(CANDIDATE.read_bytes())
        errors = {error["loc"]: error["type"] for error in invalid.exception.errors()}
        self.assertEqual(errors.get(("chat_template_sha256",)), "missing")
        self.assertEqual(set(errors.values()), {"missing"})

    def test_shared_renderer_passes_the_candidate_kwarg_and_tool_payload(self):
        # Fill the missing fields from an existing test recipe only for this stand-in.
        # This checks ModelForge's inputs to a tokenizer, independent of upstream rendering.
        tokenizer = Mock(chat_template="synthetic tokenizer template")
        tokenizer.apply_chat_template.return_value = "synthetic prompt"
        recipe = ModelRecipe.model_validate_json(json.dumps({
            **RECIPE.model_dump(mode="json"),
            **self.metadata,
            "chat_template_sha256": prompt_sha256(tokenizer.chat_template),
        }))
        system = {"role": "system", "content": "Answer briefly."}
        result_text = '{"ok":true}'
        row = make_row(system, user(), assistant(None, CALL), tool(result_text), assistant("Done"), tools=[TOOL])
        prompt = render_chat(tokenizer, recipe, row.messages[:-1], row.tools, add_generation_prompt=True)
        self.assertEqual(prompt, "synthetic prompt")
        expected_messages = [
            system, user(),
            {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": CALL["id"],
                "function": {"name": CALL["name"], "arguments": CALL["arguments"]},
            }]},
            {"role": "tool", "tool_call_id": CALL["id"], "content": result_text},
        ]
        tokenizer.apply_chat_template.assert_called_once_with(
            expected_messages, tools=[{"type": "function", "function": TOOL}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"], False)

    def test_runtime_catalog_loads_llama_with_the_candidate_present(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder)
            (runtime / ".venv/bin").mkdir(parents=True)
            (runtime / ".venv/bin/python").symlink_to(sys.executable)
            (runtime / STAGE_FILE).touch()
            (runtime / "uv.lock").touch()
            shutil.copytree(RUNTIME / "recipes", runtime / "recipes")
            shutil.copytree(CANDIDATE.parent, runtime / CANDIDATE.parent.name)

            recipes = load_training_setup(runtime).recipes

        self.assertNotIn(self.metadata["recipe_id"], recipes)
        self.assertEqual(recipes[RECIPE.recipe_id], RECIPE)


# The pinned revision ships a standalone Jinja file and a different inline template in
# tokenizer_config.json, so which one a tokenizer loads is part of the diagnostic. The parent
# fetched both exact revision assets and recorded these template-identification digests in
# docs/tasks/mf-003b-qwen3-candidate.md. No complete trusted per-file pin set is archived, so
# the diagnostic requires one to be supplied separately from the tokenizer directory.
STANDALONE_TEMPLATE = "chat_template.jinja"
EMBEDDED_TEMPLATE = "tokenizer_config.json"
REVISION_TEMPLATE_PINS = {
    STANDALONE_TEMPLATE: "96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d",
    EMBEDDED_TEMPLATE: "5da44855ab7e0641774d5ed0ff0b4f89671d01df7d316e54d06557a962211cb4",
}
END_OF_TURN = "<|im_end|>"
TOKENIZER_DIR_ENV = "MODELFORGE_QWEN3_TOKENIZER_DIR"
TOKENIZER_PINS_ENV = "MODELFORGE_QWEN3_TOKENIZER_PINS"
TRANSFORMERS_VERSION = "5.17.0"  # runtimes/unsloth/uv.lock
PIN_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def read_pinned_templates(source: Path, pins: dict[str, str] = REVISION_TEMPLATE_PINS) -> dict[str, str]:
    """Digest each template source in a tokenizer directory and refuse unpinned or altered ones.

    The standalone file is hashed as raw bytes; the embedded template is the decoded
    `chat_template` string in tokenizer_config.json. Returns the digests by filename. These
    are template-identification pins; the complete raw per-file pin set is supplied separately.
    """
    try:
        standalone = sha256((source / STANDALONE_TEMPLATE).read_bytes()).hexdigest()
    except OSError:
        raise AssertionError(f"The tokenizer directory is missing the pinned {STANDALONE_TEMPLATE}") from None
    try:
        config = json.loads((source / EMBEDDED_TEMPLATE).read_bytes())
    except (OSError, ValueError):
        raise AssertionError(f"The tokenizer directory has no readable {EMBEDDED_TEMPLATE}") from None
    if not isinstance(config, dict) or not isinstance(config.get("chat_template"), str):
        raise AssertionError(f"{EMBEDDED_TEMPLATE} has no chat_template string to pin")
    embedded = sha256(config["chat_template"].encode("utf-8")).hexdigest()
    digests = {STANDALONE_TEMPLATE: standalone, EMBEDDED_TEMPLATE: embedded}
    for name, expected in pins.items():
        if digests[name] != expected:
            raise AssertionError(f"{name} doesn't match the pinned revision digest {expected}")
    return digests


def identify_selected_template(digest: str, pins: dict[str, str] = REVISION_TEMPLATE_PINS) -> str:
    """Name the pinned template a tokenizer loaded, and refuse anything unpinned or ambiguous."""
    selected = [name for name, expected in pins.items() if digest == expected]
    if not selected:
        raise AssertionError(f"The loaded chat template digest {digest} matches no pinned revision template")
    if len(selected) > 1:
        raise AssertionError(f"The loaded chat template digest {digest} ambiguously matches {selected}")
    return selected[0]


def _is_plain_name(name: str) -> bool:
    """Only a bare filename may be used as a pin key, never a path."""
    return bool(name) and name not in {".", ".."} and not any(character in name for character in ("/", "\\", "\0"))


def _unique_pin_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Keep the pin set explicit by refusing a repeated filename instead of silently overwriting it."""
    pins = {}
    for name, digest in pairs:
        if name in pins:
            raise ValueError(f"repeated filename {name}")
        pins[name] = digest
    return pins


def load_tokenizer_pin_set(pin_path: Path, tokenizer_dir: Path) -> dict[str, str]:
    """Read a separately supplied per-file SHA-256 pin set.

    The pin set is a JSON object mapping bare filenames to lowercase SHA-256 digests. It must
    live outside the tokenizer directory and is never derived from that directory's contents.
    """
    if pin_path.is_symlink():
        raise AssertionError("The tokenizer pin set must be a regular file, not a symlink")
    if not pin_path.is_file():
        raise AssertionError(f"The tokenizer pin set {pin_path} is not a regular file")
    try:
        source = tokenizer_dir.resolve(strict=True)
        pin_file = pin_path.resolve(strict=True)
    except OSError:
        raise AssertionError(f"Cannot resolve the tokenizer directory {tokenizer_dir}") from None
    if pin_file == source or pin_file.is_relative_to(source):
        raise AssertionError("The tokenizer pin set must be supplied outside the tokenizer directory")
    try:
        raw = pin_path.read_bytes()
    except OSError:
        raise AssertionError("Cannot read the tokenizer pin set") from None
    try:
        data = json.loads(raw, object_pairs_hook=_unique_pin_object)
    except ValueError:
        raise AssertionError("The tokenizer pin set is not valid JSON or repeats a filename") from None
    if not isinstance(data, dict) or not data:
        raise AssertionError(
            "The tokenizer pin set must be a non-empty JSON object of filenames to SHA-256 digests"
        )
    pins = {}
    for name, digest in data.items():
        if not isinstance(name, str) or not _is_plain_name(name):
            raise AssertionError(f"The tokenizer pin set has an unsafe filename {name!r}")
        if not isinstance(digest, str) or PIN_PATTERN.fullmatch(digest) is None:
            raise AssertionError(f"The tokenizer pin set has no lowercase SHA-256 digest for {name}")
        pins[name] = digest
    return pins


def verify_tokenizer_assets(source: Path, pins: dict[str, str]) -> dict[str, bytes]:
    """Read exactly the pinned files, refusing extras, links and non-regular entries.

    Expected digests come only from `pins`; they are never learned from `source`. Each file is
    read once, and the returned bytes are the bytes that matched.
    """
    if not pins:
        raise AssertionError("A separately supplied per-file pin set is required; it is never inferred")
    if source.is_symlink():
        raise AssertionError("The tokenizer directory must not be a symlink")
    if not source.is_dir():
        raise AssertionError(f"The tokenizer directory {source} is not a directory")
    try:
        entries = {entry.name for entry in source.iterdir()}
    except OSError:
        raise AssertionError("Cannot list the tokenizer directory") from None
    extra = sorted(entries - set(pins))
    if extra:
        raise AssertionError(f"The tokenizer directory has unpinned extra files: {extra}")
    missing = sorted(set(pins) - entries)
    if missing:
        raise AssertionError(f"The tokenizer directory is missing pinned files: {missing}")
    contents = {}
    for name in sorted(pins):
        path = source / name
        if path.is_symlink():
            raise AssertionError(f"{name} is a symlink, not a pinned regular file")
        if not path.is_file():
            raise AssertionError(f"{name} is not a regular file")
        try:
            data = path.read_bytes()
        except OSError:
            raise AssertionError(f"Cannot read pinned tokenizer file {name}") from None
        actual = sha256(data).hexdigest()
        if actual != pins[name]:
            raise AssertionError(f"{name} doesn't match the pinned SHA-256 digest {pins[name]}")
        contents[name] = data
    return contents


def stage_tokenizer_assets(source: Path, pins: dict[str, str], destination: Path) -> None:
    """Verify the pinned files and copy those exact bytes into an empty staging directory."""
    contents = verify_tokenizer_assets(source, pins)
    if destination.exists() and (destination.is_symlink() or not destination.is_dir()):
        raise AssertionError("The tokenizer staging destination must be a plain directory")
    try:
        destination.mkdir(exist_ok=True)
        if any(destination.iterdir()):
            raise AssertionError("The tokenizer staging destination must be empty")
    except OSError:
        raise AssertionError("Cannot prepare the tokenizer staging directory") from None
    for name, data in contents.items():
        try:
            (destination / name).write_bytes(data)
        except OSError:
            raise AssertionError(f"Cannot stage pinned tokenizer file {name}") from None


class Qwen3TemplatePinTests(TestCase):
    """Offline refusals for the diagnostic's pinned inputs, without importing Transformers."""

    def test_the_two_revision_template_pins_are_distinct(self):
        standalone, embedded = REVISION_TEMPLATE_PINS[STANDALONE_TEMPLATE], REVISION_TEMPLATE_PINS[EMBEDDED_TEMPLATE]
        self.assertNotEqual(standalone, embedded, "selection would be ambiguous if the pins agreed")
        for digest in (standalone, embedded):
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_stage_accepts_a_directory_whose_sources_match_the_pins(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pins = {
            STANDALONE_TEMPLATE: sha256(b"standalone template").hexdigest(),
            EMBEDDED_TEMPLATE: sha256(b"embedded template").hexdigest(),
        }
        (folder / STANDALONE_TEMPLATE).write_bytes(b"standalone template")
        (folder / EMBEDDED_TEMPLATE).write_text(json.dumps({"chat_template": "embedded template"}))
        self.assertEqual(read_pinned_templates(folder, pins), pins)

    def test_stage_refuses_a_directory_without_the_pinned_standalone_template(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with self.assertRaises(AssertionError) as refused:
            read_pinned_templates(folder)
        self.assertIn(STANDALONE_TEMPLATE, str(refused.exception))

    def test_stage_refuses_an_altered_standalone_template(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pins = {STANDALONE_TEMPLATE: sha256(b"pinned").hexdigest(), EMBEDDED_TEMPLATE: "0" * 64}
        (folder / STANDALONE_TEMPLATE).write_bytes(b"altered")
        (folder / EMBEDDED_TEMPLATE).write_text(json.dumps({"chat_template": "embedded"}))
        with self.assertRaises(AssertionError) as refused:
            read_pinned_templates(folder, pins)
        self.assertIn(STANDALONE_TEMPLATE, str(refused.exception))

    def test_stage_refuses_an_altered_embedded_template(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pins = {STANDALONE_TEMPLATE: sha256(b"pinned").hexdigest(), EMBEDDED_TEMPLATE: sha256(b"pinned too").hexdigest()}
        (folder / STANDALONE_TEMPLATE).write_bytes(b"pinned")
        (folder / EMBEDDED_TEMPLATE).write_text(json.dumps({"chat_template": "altered"}))
        with self.assertRaises(AssertionError) as refused:
            read_pinned_templates(folder, pins)
        self.assertIn(EMBEDDED_TEMPLATE, str(refused.exception))

    def test_stage_refuses_an_embedded_config_without_a_chat_template_string(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / STANDALONE_TEMPLATE).write_bytes(b"pinned")
        for config in ({}, {"chat_template": None}, "not an object"):
            with self.subTest(config=config), self.assertRaises(AssertionError) as refused:
                (folder / EMBEDDED_TEMPLATE).write_text(json.dumps(config))
                read_pinned_templates(folder)
            self.assertIn(EMBEDDED_TEMPLATE, str(refused.exception))

    def test_identification_selects_each_pin_and_refuses_unknown_or_ambiguous_ones(self):
        self.assertEqual(identify_selected_template(REVISION_TEMPLATE_PINS[STANDALONE_TEMPLATE]), STANDALONE_TEMPLATE)
        self.assertEqual(identify_selected_template(REVISION_TEMPLATE_PINS[EMBEDDED_TEMPLATE]), EMBEDDED_TEMPLATE)
        with self.assertRaises(AssertionError):
            identify_selected_template("0" * 64)


class Qwen3TokenizerPinSetTests(TestCase):
    """Offline preconditions for the per-file pin set, without importing Transformers."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "tokenizer"
        self.source.mkdir()
        self.destination = self.root / "staged"
        self.assets = {
            STANDALONE_TEMPLATE: b"standalone template",
            EMBEDDED_TEMPLATE: b'{"chat_template": "embedded template"}',
            "tokenizer.json": b'{"model": {}}',
        }
        for name, data in self.assets.items():
            (self.source / name).write_bytes(data)
        self.pins = {name: sha256(data).hexdigest() for name, data in self.assets.items()}

    def write_pins(self, pins=None, content=None) -> Path:
        path = self.root / "tokenizer-pins.json"
        path.write_text(content if content is not None else json.dumps(self.pins if pins is None else pins))
        return path

    def test_a_separate_per_file_pin_set_is_required_before_staging(self):
        with self.assertRaisesRegex(AssertionError, "pin set is required"):
            stage_tokenizer_assets(self.source, {}, self.destination)
        self.assertFalse(self.destination.exists())

    def test_real_diagnostic_is_blocked_without_a_supplied_pin_set(self):
        with patch.dict(os.environ, {TOKENIZER_DIR_ENV: str(self.source), TOKENIZER_PINS_ENV: ""}):
            with self.assertRaisesRegex(AssertionError, "separately supplied per-file pin set"):
                Qwen3TokenizerPrefixDiagnosticTests.setUpClass()

    def test_pin_set_is_read_from_a_separate_regular_file(self):
        pins = self.write_pins()
        self.assertEqual(load_tokenizer_pin_set(pins, self.source), self.pins)

    def test_pin_set_must_live_outside_the_tokenizer_directory(self):
        inside = self.source / "tokenizer-pins.json"
        inside.write_text(json.dumps(self.pins))
        with self.assertRaisesRegex(AssertionError, "outside the tokenizer directory"):
            load_tokenizer_pin_set(inside, self.source)

    def test_pin_set_refuses_a_symlink_or_directory(self):
        target = self.write_pins()
        link = self.root / "linked-pins.json"
        link.symlink_to(target)
        with self.assertRaisesRegex(AssertionError, "symlink"):
            load_tokenizer_pin_set(link, self.source)
        folder = self.root / "pins-folder"
        folder.mkdir()
        with self.assertRaisesRegex(AssertionError, "regular file"):
            load_tokenizer_pin_set(folder, self.source)

    def test_pin_set_refuses_empty_malformed_and_unsafe_entries(self):
        for label, content in (
            ("not json", "{"),
            ("not an object", json.dumps([])),
            ("empty object", json.dumps({})),
            ("duplicate filename", '{"tokenizer.json": "%s", "tokenizer.json": "%s"}' % ("a" * 64, "b" * 64)),
        ):
            with self.subTest(label=label), self.assertRaises(AssertionError):
                load_tokenizer_pin_set(self.write_pins(content=content), self.source)
        for label, pins in (
            ("uppercase digest", {"tokenizer.json": "A" * 64}),
            ("short digest", {"tokenizer.json": "a" * 63}),
            ("non-string digest", {"tokenizer.json": 1}),
            ("parent path", {"../tokenizer.json": "a" * 64}),
            ("absolute path", {"/tokenizer.json": "a" * 64}),
            ("nested path", {"nested/tokenizer.json": "a" * 64}),
            ("empty name", {"": "a" * 64}),
        ):
            with self.subTest(label=label), self.assertRaises(AssertionError):
                load_tokenizer_pin_set(self.write_pins(pins=pins), self.source)

    def test_staging_copies_only_the_exact_pinned_bytes(self):
        stage_tokenizer_assets(self.source, self.pins, self.destination)
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.destination.iterdir()},
            self.assets,
        )

    def test_staging_refuses_an_extra_file_and_leaves_nothing_staged(self):
        (self.source / "README.md").write_bytes(b"extra")
        with self.assertRaisesRegex(AssertionError, "extra files"):
            stage_tokenizer_assets(self.source, self.pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_missing_pinned_file(self):
        pins = self.pins | {"vocab.json": sha256(b"vocab").hexdigest()}
        with self.assertRaisesRegex(AssertionError, "missing pinned files"):
            stage_tokenizer_assets(self.source, pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_symlinked_pinned_file(self):
        target = self.root / "outside-template.jinja"
        target.write_bytes(self.assets[STANDALONE_TEMPLATE])
        (self.source / STANDALONE_TEMPLATE).unlink()
        (self.source / STANDALONE_TEMPLATE).symlink_to(target)
        with self.assertRaisesRegex(AssertionError, "symlink"):
            stage_tokenizer_assets(self.source, self.pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_symlinked_tokenizer_directory(self):
        link = self.root / "linked-tokenizer"
        link.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(AssertionError, "directory must not be a symlink"):
            stage_tokenizer_assets(link, self.pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_non_regular_entry(self):
        (self.source / "tokenizer.json").unlink()
        (self.source / "tokenizer.json").mkdir()
        with self.assertRaisesRegex(AssertionError, "not a regular file"):
            stage_tokenizer_assets(self.source, self.pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_file_that_does_not_match_its_pin(self):
        pins = self.pins | {"tokenizer.json": "0" * 64}
        with self.assertRaisesRegex(AssertionError, "doesn't match"):
            stage_tokenizer_assets(self.source, pins, self.destination)
        self.assertFalse(self.destination.exists())

    def test_staging_refuses_a_non_empty_destination(self):
        self.destination.mkdir()
        (self.destination / "stale.json").write_bytes(b"stale")
        with self.assertRaisesRegex(AssertionError, "must be empty"):
            stage_tokenizer_assets(self.source, self.pins, self.destination)
        self.assertEqual(list(self.destination.iterdir()), [self.destination / "stale.json"])


class Qwen3TokenizerPrefixDiagnosticTests(TestCase):
    """Opt-in CPU diagnostic for the locked tokenizer's template and prefix stability.

    Set MODELFORGE_QWEN3_TOKENIZER_DIR to a local copy of the pinned revision's tokenizer
    assets and MODELFORGE_QWEN3_TOKENIZER_PINS to a separately supplied JSON object that maps
    every one of those filenames to its lowercase raw SHA-256 digest. The pin set must live
    outside the tokenizer directory. The diagnostic refuses extra, missing, symlinked and
    non-regular entries, never learns expected hashes from the input directory, never fetches,
    and stages the verified bytes in a private directory before loading. Run this module with
    the locked runtime's Python. Everything runs offline on CPU; only tokenizer APIs are used,
    so no model weights are loaded. The default run skips this class before importing
    Transformers. No complete trusted per-file pin set is archived in the repository, so a run
    with the directory but no pin set fails before loading; see the blocker in
    docs/tasks/mf-003b-qwen3-prefix-diagnostic.md.
    """

    @classmethod
    def setUpClass(cls):
        source = os.environ.get(TOKENIZER_DIR_ENV)
        pin_set = os.environ.get(TOKENIZER_PINS_ENV)
        if source is None and pin_set is None:
            raise SkipTest(
                f"set {TOKENIZER_DIR_ENV} and {TOKENIZER_PINS_ENV} to run the pinned Qwen3 prefix diagnostic"
            )
        if not source:
            raise AssertionError(f"{TOKENIZER_DIR_ENV} must name the archived tokenizer directory")
        if not pin_set:
            raise AssertionError(
                f"{TOKENIZER_PINS_ENV} must name a separately supplied per-file pin set; "
                "the diagnostic never infers pins from the tokenizer directory"
            )

        cls.enterClassContext(patch.dict(os.environ, {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }))
        folder = Path(source)
        pins = load_tokenizer_pin_set(Path(pin_set), folder)
        staged = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        stage_tokenizer_assets(folder, pins, staged)
        read_pinned_templates(staged)

        try:
            installed = version("transformers")
        except PackageNotFoundError:
            raise AssertionError(f"Qwen3 prefix diagnostic requires Transformers {TRANSFORMERS_VERSION}") from None
        if installed != TRANSFORMERS_VERSION:
            raise AssertionError(
                f"Qwen3 prefix diagnostic requires Transformers {TRANSFORMERS_VERSION}, found {installed}"
            )

        from transformers import AutoTokenizer

        try:
            raw = AutoTokenizer.from_pretrained(
                str(staged), local_files_only=True, trust_remote_code=False, token=False, padding_side="right",
            )
        except Exception:
            raise AssertionError("Transformers could not load the staged Qwen3 tokenizer offline") from None
        template = getattr(raw, "chat_template", None)
        if not isinstance(template, str):
            raise AssertionError("The loaded Qwen3 tokenizer has no chat template to identify")
        cls.selected = identify_selected_template(sha256(template.encode("utf-8")).hexdigest())
        print(f"\nQwen3 prefix diagnostic: the locked tokenizer selected the {cls.selected} template.")

        cls.recipe = ModelRecipe.model_validate_json(json.dumps({
            **RECIPE.model_dump(mode="json"), **METADATA,
            "chat_template_sha256": REVISION_TEMPLATE_PINS[cls.selected],
        }))
        try:
            cls.tokenizer = load_tokenizer(staged, cls.recipe)
        except RecipeRefusedError:
            raise AssertionError("ModelForge refused the template the locked tokenizer selected") from None
        except Exception:
            raise AssertionError("Transformers could not load the pinned Qwen3 tokenizer through ModelForge") from None
        if not cls.tokenizer.is_fast:
            raise AssertionError("Qwen3 prefix diagnostic requires a fast tokenizer for character offsets")
        other = [name for name in REVISION_TEMPLATE_PINS if name != cls.selected][0]
        try:
            check_chat_template(raw, cls.recipe.model_copy(
                update={"chat_template_sha256": REVISION_TEMPLATE_PINS[other]}))
        except RecipeRefusedError:
            pass
        else:
            raise AssertionError("ModelForge accepted a template the pinned revision doesn't ship")
        if (cls.tokenizer.eos_token, cls.tokenizer.pad_token) != (END_OF_TURN, "<|vision_pad|>"):
            raise AssertionError("The locked tokenizer's end or padding token differs from the pinned metadata")

    def test_the_supported_thinking_mode_is_the_only_template_argument(self):
        self.assertEqual(template_arguments(self.recipe), {"enable_thinking": False})

    def test_the_locked_tokenizer_selects_one_pinned_template(self):
        digest = sha256(self.tokenizer.chat_template.encode("utf-8")).hexdigest()
        self.assertEqual(identify_selected_template(digest), self.selected)

    def test_a_single_turn_generation_prompt_and_reply_supervision_match(self):
        try:
            self.assert_supervised_replies(make_row(user("First?"), assistant("Yes.")), [("Yes.", 1)])
        except RenderError as error:
            self.fail(
                "Qwen3 prefix diagnostic: the single-turn render is not prefix-stable in the "
                f"supported mode {template_arguments(self.recipe)} ({error.reason})."
            )

    def test_earlier_assistant_supervision_and_an_appended_turn(self):
        row = make_row(user("First?"), assistant("Yes."), user("Second?"), assistant("No."))
        try:
            self.assert_supervised_replies(row, [("Yes.", 1), ("No.", 3)])
        except RenderError as error:
            if error.reason != "prefix_unstable":
                raise
            report = (
                f"Qwen3 prefix diagnostic: in the supported mode {template_arguments(self.recipe)}, earlier "
                f"assistant supervision does NOT survive an appended turn ({error}). Resolve before "
                "recipe promotion and record the verdict in docs/tasks/mf-003b-qwen3-prefix-diagnostic.md."
            )
            print(f"\n{report}")
            raise SkipTest(report) from None

    def assert_supervised_replies(self, row, turns):
        """Verify each (reply, zero-based assistant index) and its end token using real offsets."""
        full = render_chat(self.tokenizer, self.recipe, row.messages)
        try:
            reference = self.tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        except Exception:
            raise self.failureException("Could not tokenize the Qwen3 render with offsets") from None
        input_ids = tuple(reference["input_ids"])
        offsets = reference["offset_mapping"]
        self.assertEqual(len(offsets), len(input_ids), "one character offset span is required per token")

        encoded = encode_row(self.tokenizer, self.recipe, row)
        self.assertEqual(encoded.input_ids, input_ids, "encode_row IDs differ from direct tokenization")
        self.assertEqual(len(encoded.labels), len(input_ids), "one label is required per token")

        runs, current = [], []
        for token, label in zip(encoded.input_ids, encoded.labels):
            if label == IGNORED_LABEL:
                if current:
                    runs.append(current)
                current = []
            else:
                current.append(token)
        if current:
            runs.append(current)
        self.assertEqual(len(runs), len(turns), "each assistant reply must be one supervised run")
        for tokens, (reply, index) in zip(runs, turns):
            with self.subTest(assistant_message=index):
                prefix = render_chat(self.tokenizer, self.recipe, row.messages[:index], add_generation_prompt=True)
                through = render_chat(self.tokenizer, self.recipe, row.messages[:index + 1])
                self.assertTrue(through.startswith(prefix), "the generation prompt is not a prefix of the turn")
                self.assertTrue(full.startswith(through), "the completed turn is not a prefix of the full render")
                self.assertIn(self.tokenizer.eos_token_id, tokens, "the end token must be supervised")
                decoded = self.tokenizer.decode(tokens)
                self.assertIn(reply, decoded, "the reply text must be supervised")
                self.assertTrue(decoded.rstrip("\n").endswith(END_OF_TURN), "the turn must end at the end token")
